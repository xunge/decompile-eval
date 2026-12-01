#!/usr/bin/env python3
"""Validate reference source and original tests from raw decompile benchmarks.
Run untrusted native code only in an isolated disposable environment.
"""
import argparse
import collections
import concurrent.futures as cf
import io
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tarfile
import tempfile
import time

VERSION = '2.0-c-split'
OPTS = ('O0', 'O1', 'O2', 'O3')
DATASETS = ('humaneval', 'mbpp', 'exebench')


def write_jsonl(f, value):
    f.write(json.dumps(value, ensure_ascii=False) + '\n')
    f.flush()


def run(cmd, cwd, timeout):
    """Separate process group, bounded recorded output, wall-clock timeout."""
    started = time.monotonic()
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        p = subprocess.Popen([str(x) for x in cmd], cwd=cwd, stdin=subprocess.DEVNULL,
                             stdout=out, stderr=err, start_new_session=True)
        timed_out = False
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
        finally:
            # Remove any remaining children in this process group.
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        def tail(f):
            f.seek(0, os.SEEK_END)
            n = f.tell()
            f.seek(max(0, n - 16000))
            return f.read().decode('utf-8', errors='replace')
        return {'ok': not timed_out and p.returncode == 0, 'timeout': timed_out,
                'returncode': p.returncode, 'stdout': tail(out), 'stderr': tail(err),
                'seconds': round(time.monotonic() - started, 3), 'command': [str(x) for x in cmd]}


def raw_exebench(path):
    import zstandard as zstd
    with tarfile.open(path, 'r:gz') as tar:
        members = sorted((m for m in tar if m.isfile() and m.name.endswith('.jsonl.zst')),
                         key=lambda m: m.name)
        if not members:
            raise ValueError(f'No JSONL.ZST members in {path}')
        for member in members:
            with tar.extractfile(member) as f:
                with zstd.ZstdDecompressor().stream_reader(f) as stream:
                    with io.TextIOWrapper(stream, encoding='utf-8') as lines:
                        for lineno, line in enumerate(lines, 1):
                            if line.strip():
                                rec = json.loads(line)
                                yield rec.get('text', rec), member.name, lineno


def load_rows(dataset, args):
    if dataset == 'exebench':
        for pos, (row, member, line) in enumerate(raw_exebench(args.archive)):
            yield {'dataset': dataset, 'sample_id': f'exebench_test_real_{pos:06d}',
                   'problem_id': f'exebench_test_real_{pos:06d}', 'language': 'c',
                   'source': row.get('func_def') or '', 'deps': row.get('real_deps') or '',
                   'wrapper': row.get('real_exe_wrapper') or '', 'pairs': row.get('real_io_pairs') or [],
                   'function_name': row.get('fname') or '', 'origin': {'member': member, 'line': line}}
    else:
        from datasets import Dataset
        path = args.raw / 'llm4binary-decompile-eval' / dataset / 'data-00000-of-00001.arrow'
        for pos, row in enumerate(Dataset.from_file(str(path))):
            lang = str(row.get('language') or 'c').strip().lower()
            if lang in ('c++', 'cc', 'cxx'):
                lang = 'cpp'
            opt = str(row.get('opt') or '').strip().lstrip('-').upper()
            idx = row.get('index', pos)
            yield {'dataset': dataset, 'sample_id': f'{dataset}_{idx}_{opt}',
                   'problem_id': f'{dataset}_{idx}', 'language': lang, 'original_opt': opt,
                   'source': row.get('func') or '', 'deps': row.get('func_dep') or '',
                   'test': row.get('test') or '', 'function_name': row.get('func_name') or '',
                   'origin': {'row': pos, 'file': str(path)}}


def equal_io(actual, expected, rel_tol, abs_tol, numeric_coerce=False):
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        if type(actual) is not type(expected) and not numeric_coerce:
            return False
        if isinstance(actual, int) and isinstance(expected, int):
            return actual == expected
        # Mixed integer/float equality is exact for integers, no lossy coercion.
        if type(actual) is not type(expected):
            return actual == expected
        return math.isfinite(actual) and math.isfinite(expected) and math.isclose(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol)
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(equal_io(actual[k], v, rel_tol, abs_tol, numeric_coerce) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(equal_io(a, b, rel_tol, abs_tol, numeric_coerce) for a, b in zip(actual, expected))
    return actual == expected


def first_difference(a, b, args, path='$'):
    if equal_io(a, b, args.rel_tol, args.abs_tol, args.numeric_coerce):
        return None
    if type(a) is not type(b):
        return {'path': path, 'kind': 'type_mismatch', 'actual_type': type(a).__name__, 'expected_type': type(b).__name__, 'actual': a, 'expected': b, 'numeric_equal': type(a) in (int,float) and type(b) in (int,float) and a == b}
    if isinstance(b, dict):
        if a.keys() != b.keys():
            return {'path': path, 'kind': 'keys_mismatch', 'missing': sorted(b.keys()-a.keys()), 'extra': sorted(a.keys()-b.keys())}
        for k in b:
            d = first_difference(a[k], b[k], args, path+'['+repr(k)+']')
            if d: return d
    if isinstance(b, list):
        if len(a) != len(b):
            return {'path': path, 'kind': 'length_mismatch', 'actual': len(a), 'expected': len(b)}
        for i,(x,y) in enumerate(zip(a,b)):
            d = first_difference(x,y,args,f'{path}[{i}]')
            if d: return d
    if isinstance(b, float):
        return {'path': path, 'kind': 'float_mismatch', 'actual': a, 'expected': b, 'absolute_error': abs(a-b), 'relative_error': abs(a-b)/abs(b) if b else None}
    return {'path': path, 'kind': 'value_mismatch', 'actual': a, 'expected': b}


# Upstream wrappers have a C-linkage block containing a temporary source include.
# Replace that one include, preserving the rest of the wrapper unchanged.
EXTERN_INCLUDE = re.compile(r'(extern\s*"C"\s*\{\s*#\s*include\s*)["<][^"<>\n]+[">](\s*\})')


def patch_wrapper(wrapper, filename="reference.c"):
    patched, n = EXTERN_INCLUDE.subn(lambda m: m.group(1) + '"' + filename + '"' + m.group(2), wrapper)
    if n != 1:
        raise ValueError(f'Expected exactly one extern C source include, found {n}; inspect original wrapper')
    return patched


def toolchain(family, lang, args):
    if family == 'gcc':
        return args.gxx if lang == 'cpp' else args.gcc
    return args.clangxx if lang == 'cpp' else args.clang


def flags(opt, args):
    return [f'-{opt}', '-UNDEBUG', *args.extra_flag]


def native_compile(source, lang, family, opt, work, args):
    path = work / ('reference_native.cpp' if lang == 'cpp' else 'reference_native.c')
    path.write_text(source, encoding='utf-8')
    return run([toolchain(family, lang, args), *flags(opt, args), '-c', path.name, '-o', 'reference.o'],
               work, args.compile_timeout)


def case_result(index, status, **kw):
    return {'case_id': index, 'status': status, 'passed': status == 'pass', **kw}


def validate_harness(row, family, opt, work, args, result):
    source = row['deps'] + '\n' + row['source'] + '\n'
    native = native_compile(source, row['language'], family, opt, work, args)
    result['native_compiles'] = [native]
    if not row['test'].strip():
        result['no_oracle'] = 'missing_test_program'
        return
    path = work / ('test.cpp' if row['language'] == 'cpp' else 'test.c')
    path.write_text(source + '\n' + row['test'] + '\n', encoding='utf-8')
    build = run([toolchain(family, row['language'], args), *flags(opt, args), path.name,
                 '-o', 'test.bin', '-lm', *args.link_flag], work, args.compile_timeout)
    result['harness_compiles'] = [build]
    if not build['ok']:
        result['cases'] = [case_result(0, 'compile_timeout' if build['timeout'] else 'compile_failed')]
        return
    execution = run(['./test.bin'], work, args.run_timeout)
    status = 'pass' if execution['ok'] else ('run_timeout' if execution['timeout'] else 'run_failed')
    result['cases'] = [case_result(0, status, execution=execution)]


def plain_offset(loc, size, end=False):
    # Macro expansion locations are not safe edit boundaries.
    if 'offset' not in loc or 'includedFrom' in loc or 'spellingLoc' in loc or 'expansionLoc' in loc:
        raise ValueError('unsupported AST source location (macro or included header)')
    value = loc['offset'] + (loc.get('tokLen', 0) if end else 0)
    if not 0 <= value <= size:
        raise ValueError('AST offset outside source')
    return value


def interface_header(code, ast, source_path):
    """Keep types/macros/includes; replace file-scope definitions with declarations.

    Never put C function bodies or initialized global definitions in the C++ TU.
    Unsupported constructs fail explicitly instead of falling back to C++ compilation.
    """
    raw = code.encode('utf-8')
    edits, static_symbols, var_starts = [], set(), set()
    for node in ast.get('inner', []):
        kind = node.get('kind')
        if kind not in ('FunctionDecl', 'VarDecl') or node.get('isImplicit'):
            continue
        loc = node.get('loc', {})
        origin = loc.get('expansionLoc', loc)
        if 'includedFrom' in origin or (origin.get('file') and Path(origin['file']).name != source_path.name):
            continue
        if 'offset' not in origin:
            continue
        rng = node.get('range', {})
        begin = plain_offset(rng.get('begin', {}), len(raw))
        end = plain_offset(rng.get('end', {}), len(raw), True)
        name = node.get('name', '')
        storage = node.get('storageClass')
        if storage == 'static' and name:
            static_symbols.add(name)
        if kind == 'FunctionDecl':
            body = next((x for x in node.get('inner', []) if x.get('kind') == 'CompoundStmt'), None)
            if body:
                body_start = plain_offset(body['range']['begin'], len(raw))
                prefix = raw[begin:body_start]
            else:
                prefix = raw[begin:end]
            # Inline-only declarations may not produce an external symbol.
            # Leave link errors visible; do not silently change native code.
            if storage == 'static':
                prefix, n = re.subn(rb'\bstatic\b', b'extern', prefix, count=1)
                if not n: raise ValueError('macro-generated static function declaration')
            if node.get('inline'):
                prefix = re.sub(rb'\b(?:inline|__inline__|__inline)\b', b'', prefix)
            if body:
                edits.append((begin,end,prefix.rstrip()+b';'))
            elif storage == 'static' or node.get('inline'):
                edits.append((begin,end,prefix))
        else:
            if begin in var_starts:
                raise ValueError('multi-declarator global requires explicit interface support')
            var_starts.add(begin)
            if storage == 'extern' and not node.get('init'):
                continue
            # Convert one global definition into a declaration, preserving its declarator.
            prefix = raw[begin:end]
            if node.get('init'):
                exprs = [x for x in node.get('inner', []) if 'range' in x and not x.get('kind','').endswith('Attr')]
                if not exprs: raise ValueError('missing global initializer AST')
                init_start = plain_offset(exprs[-1]['range']['begin'],len(raw))
                before = raw[begin:init_start]
                eq = before.rfind(b'=')
                if eq < 0: raise ValueError('cannot locate global initializer')
                prefix = before[:eq].rstrip()
                # Infer array size from AST for a definition such as int a[]={1,2}.
                if re.search(rb'\[\s*\]',prefix):
                    dims = re.findall(r'\[(\d+)\]',node.get('type',{}).get('qualType',''))
                    if not dims: raise ValueError('unsized global array')
                    prefix = re.sub(rb'\[\s*\]',b'['+dims[0].encode()+b']',prefix,count=1)
            # Inline struct definitions cannot be stripped without changing type identity.
            # Retaining the tag definition once here is valid; anonymous globals are not.
            if re.search(rb'\b(?:struct|union|enum)\s*\{',prefix):
                raise ValueError('anonymous global type requires explicit interface')
            if storage == 'static':
                prefix,n = re.subn(rb'\bstatic\b',b'extern',prefix,count=1)
                if not n: raise ValueError('macro-generated static variable declaration')
            elif storage != 'extern':
                prefix = b'extern '+prefix
            edits.append((begin,end,prefix))
    # Do not permit overlapping AST rewrites (e.g. complex macro declarations).
    edits.sort()
    for a,b in zip(edits,edits[1:]):
        if a[1] > b[0]: raise ValueError('overlapping interface edits')
    for begin,end,replacement in reversed(edits):
        raw = raw[:begin]+replacement+raw[end:]
    return raw.decode('utf-8'), sorted(static_symbols)


def split_build(code, native, wrapper, family, opt, folder, args, result, group):
    def log(stage, run_result):
        entry = {'group':group,'stage':stage,**run_result}
        result['build_stages'].append(entry)
        return entry
    if not native['ok']:
        return log('native_dependency',dict(native))
    source_path = folder / 'reference_native.c'
    ast_path = folder / 'ast.json'
    cmd = [args.ast_clang, *flags(opt,args), '-Wno-error=implicit-function-declaration', '-Xclang','-ast-dump=json','-fsyntax-only',source_path.name]
    # AST stdout can be large; write it directly instead of truncating it.
    with ast_path.open('wb') as out:
        try:
            p = subprocess.run(cmd,cwd=folder,stdout=out,stderr=subprocess.PIPE,timeout=args.compile_timeout)
            ast_run = {'ok':p.returncode==0,'timeout':False,'returncode':p.returncode,'stderr':p.stderr.decode(errors='replace')[-16000:],'command':cmd}
        except subprocess.TimeoutExpired:
            ast_run = {'ok':False,'timeout':True,'stderr':'AST extraction timed out','command':cmd}
    log('interface_ast',ast_run)
    if not ast_run['ok']: return {'stage':'interface_ast',**ast_run}
    try:
        header, static_symbols = interface_header(code,json.loads(ast_path.read_text()),source_path)
        (folder/'reference.h').write_text(header,encoding='utf-8')
        (folder/'wrapper.cpp').write_text(wrapper,encoding='utf-8')
    except (ValueError,KeyError,TypeError) as e:
        return log('interface_generation',{'ok':False,'timeout':False,'stderr':str(e)})
    # Use the already-compiled C object. Expose existing local symbols only;
    # objcopy does not recreate symbols removed by optimization.
    if static_symbols:
        cmd=[args.objcopy,*['--globalize-symbol='+x for x in static_symbols], 'reference.o','reference_link.o']
        obj=log('symbol_export',run(cmd,folder,args.compile_timeout))
        if not obj['ok']: return obj
    else:
        shutil.copyfile(folder/'reference.o',folder/'reference_link.o')
    build=log('wrapper_compile',run([args.gxx,'-O0','-UNDEBUG','-fpermissive','-I',str(args.exebench_include),'-c','wrapper.cpp','-o','wrapper.o'],folder,args.compile_timeout))
    if not build['ok']: return build
    return log('link',run([args.gxx,'reference_link.o','wrapper.o','-o','test.bin','-lm',*args.link_flag],folder,args.compile_timeout))


def validate_exebench(row, family, opt, work, args, result):
    pairs = row['pairs']
    if not isinstance(pairs, list):
        result['no_oracle'] = 'unexpected_io_pair_format'
        pairs = []
    groups = collections.defaultdict(list)
    for index, pair in enumerate(pairs):
        if isinstance(pair, dict):
            groups[pair.get('dummy_funcs') or ''].append((index, pair))
        else:
            result['cases'].append(case_result(index, 'invalid_io_pair'))
    if not groups:
        groups[''] = []
    wrapper = None
    if row['wrapper'].strip():
        try:
            wrapper = patch_wrapper(row['wrapper'], 'reference.h' if args.exebench_mode == 'split' else 'reference.c')
        except ValueError as e:
            result['no_oracle'] = str(e)
    else:
        result['no_oracle'] = 'missing_real_exe_wrapper'
    if not pairs:
        result['no_oracle'] = result['no_oracle'] or 'missing_real_io_pairs'
    for g, (dummy, cases) in enumerate(groups.items()):
        folder = work / f'group_{g}'
        folder.mkdir()
        code = row['deps'] + '\n' + dummy + '\n' + row['source'] + '\n'
        native = native_compile(code, 'c', family, opt, folder, args)
        result['native_compiles'].append({'group': g, **native})
        if not cases:
            continue
        if wrapper is None:
            result['cases'].extend(case_result(i, 'wrapper_unavailable') for i, _ in cases)
            continue
        if args.exebench_mode == 'split':
            build = split_build(code,native,wrapper,family,opt,folder,args,result,g)
        else:
            # Explicit legacy comparison only. Fixed mode is diagnostic; it does not test native Clang code.
            (folder / 'reference.c').write_text(code, encoding='utf-8')
            (folder / 'wrapper.cpp').write_text(wrapper, encoding='utf-8')
            compiler = args.gxx if args.exebench_mode == 'fixed-mixed' else toolchain(family,'cpp',args)
            build = run([compiler, *flags(opt,args), '-fpermissive','-I',str(args.exebench_include),'wrapper.cpp','-o','test.bin','-lm',*args.link_flag],folder,args.compile_timeout)
            build['stage']='mixed_compile'
        result['harness_compiles'].append({'group': g, **build})
        for i, pair in cases:
            if 'input' not in pair or 'output' not in pair or pair['output'] is None:
                result['cases'].append(case_result(i, 'invalid_io_pair'))
                continue
            expected = pair['output']
            inp = pair['input']
            if not build['ok']:
                result['cases'].append(case_result(i, 'compile_timeout' if build['timeout'] else 'compile_failed', input=inp, expected_output=expected))
                continue
            input_path, output_path = folder / 'input.json', folder / 'output.json'
            output_path.unlink(missing_ok=True)
            input_path.write_text(json.dumps(inp), encoding='utf-8')
            execution = run(['./test.bin', 'input.json', 'output.json'], folder, args.run_timeout)
            actual = None
            if not execution['ok']:
                status = 'run_timeout' if execution['timeout'] else 'run_failed'
            else:
                try:
                    with output_path.open(encoding='utf-8') as f:
                        actual = json.load(f)
                    status = 'pass' if equal_io(actual, expected, args.rel_tol, args.abs_tol, args.numeric_coerce) else 'output_mismatch'
                except (OSError, ValueError) as e:
                    status = 'invalid_output'
                    execution['output_error'] = str(e)
            result['cases'].append(case_result(i, status, input=inp, expected_output=expected,
                                               actual_output=actual, execution=execution,
                                               difference=first_difference(actual,expected,args) if status == "output_mismatch" else None))


def validate(task, args):
    row, family, opt = task
    result = {k: row[k] for k in ('dataset', 'sample_id', 'problem_id', 'language', 'function_name', 'origin')}
    result['source_fingerprint'] = hashlib.sha256(json.dumps([row['source'],row['deps']],ensure_ascii=False).encode()).hexdigest()
    result.update(compiler=family, optimization=opt, native_compiles=[], harness_compiles=[], build_stages=[], cases=[], no_oracle=None)
    try:
        if not row['source'].strip():
            result['no_oracle'] = 'missing_reference_source'
        elif row['language'] not in ('c', 'cpp'):
            result['no_oracle'] = 'unsupported_language'
        else:
            with tempfile.TemporaryDirectory(prefix='reference-check-') as tmp:
                work = Path(tmp)
                if row['dataset'] == 'exebench':
                    validate_exebench(row, family, opt, work, args, result)
                else:
                    validate_harness(row, family, opt, work, args, result)
    except Exception as e:
        result['internal_error'] = f'{type(e).__name__}: {e}'
    result['cases'].sort(key=lambda x: x['case_id'])
    result['native_compile_pass'] = bool(result['native_compiles']) and all(x['ok'] for x in result['native_compiles']) and 'internal_error' not in result
    result['test_compile_pass'] = bool(result['harness_compiles']) and all(x['ok'] for x in result['harness_compiles']) and not result['no_oracle'] and 'internal_error' not in result
    result['testcase_count'] = (len(row['pairs']) if isinstance(row['pairs'], list) else 0) if row['dataset'] == 'exebench' else int(bool(row['test'].strip()))
    result['testcase_passed'] = sum(c['passed'] for c in result['cases'])
    result['execution_pass'] = bool(result['test_compile_pass'] and result['testcase_count'] and result['testcase_passed'] == result['testcase_count'])
    result['exebench_mode'] = args.exebench_mode if row['dataset'] == 'exebench' else None
    result['oracle_validated'] = result['native_compile_pass'] and result['execution_pass']
    return result


def make_tasks(rows, args):
    count = 0
    for row in rows:
        if args.language != 'all' and row['language'] != args.language:
            continue
        if row['dataset'] == 'exebench':
            opts = OPTS if args.opt == 'all' else (args.opt,)
        else:
            if args.opt != 'all' and row['original_opt'] != args.opt:
                continue
            if row['original_opt'] not in OPTS:
                raise ValueError(f'Unknown original optimization: {row["original_opt"]}')
            opts = (row['original_opt'],)
        if args.limit and count >= args.limit:
            break
        count += 1
        for family in (('gcc', 'clang') if args.compiler == 'all' else (args.compiler,)):
            for opt in opts:
                yield row, family, opt


def summarize(results):
    counts = collections.defaultdict(collections.Counter)
    for r in results:
        keys = [(r['dataset'], 'all', 'all', 'all'),
                (r['dataset'], r['compiler'], 'all', 'all'),
                (r['dataset'], r['compiler'], r['optimization'], 'all'),
                (r['dataset'], r['compiler'], r['optimization'], r['language'])]
        for key in keys:
            c = counts[key]
            c['total'] += 1
            for k in ('native_compile_pass', 'test_compile_pass', 'execution_pass', 'oracle_validated'):
                c[k] += int(r[k])
            c['testcase_count'] += r['testcase_count']
            c['testcase_passed'] += r['testcase_passed']
            c['no_oracle'] += int(bool(r['no_oracle']))
            c['internal_error'] += int('internal_error' in r)
    report = []
    for key, c in sorted(counts.items()):
        n = c['total']
        record = dict(zip(('dataset', 'compiler', 'optimization', 'language'), key))
        record.update(c)
        for k in ('native_compile_pass', 'test_compile_pass', 'execution_pass', 'oracle_validated'):
            record[k + '_pct'] = round(100 * c[k] / n, 4)
        record['tcp_micro_pct'] = round(100 * c['testcase_passed'] / c['testcase_count'], 4) if c['testcase_count'] else None
        report.append(record)
    return report


def write_common(results, out):
    groups=collections.defaultdict(lambda:collections.defaultdict(set))
    fingerprints=collections.defaultdict(set)
    required={(c,o) for c in ('gcc','clang') for o in OPTS}
    for r in results:
        key=(r['problem_id'],r['language'])
        configs=groups[r['dataset']][key]
        fingerprints[(r['dataset'],key)].add(r['source_fingerprint'])
        if r['oracle_validated'] and (r['dataset']!='exebench' or r.get('exebench_mode')=='split'):
            configs.add((r['compiler'],r['optimization']))
    for dataset, records in groups.items():
        with (out/f'{dataset}_common_valid.jsonl').open('w') as f:
            for (pid,lang),configs in sorted(records.items()):
                if required <= configs and len(fingerprints[(dataset,(pid,lang))]) == 1:
                    write_jsonl(f,{'dataset':dataset,'problem_id':pid,'language':lang})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--subset', choices=('all', *DATASETS), default='all')
    p.add_argument('--raw', type=Path, default=Path('data/raw'))
    p.add_argument('--archive', type=Path)
    p.add_argument('--out-dir', type=Path, default=Path('data/validation/reference'))
    p.add_argument('--compiler', choices=('all', 'gcc', 'clang'), default='gcc')
    p.add_argument('--gcc', default='gcc-11')
    p.add_argument('--gxx', default='g++-11')
    p.add_argument('--clang', default='clang-14')
    p.add_argument('--clangxx', default='clang++-14')
    p.add_argument('--opt', choices=('all', *OPTS), default='all')
    p.add_argument('--language', choices=('c',), default='c')
    p.add_argument('--exebench-mode', choices=('split','legacy','fixed-mixed'), default='split')
    p.add_argument('--ast-clang', default='clang-14')
    p.add_argument('--objcopy', default='objcopy')
    p.add_argument('--numeric-coerce', action='store_true', help='Opt-in exact int/float JSON equality; strict by default')
    p.add_argument('--retry-from', type=Path, help='Only rerun keys in a previous failures.jsonl; diagnostic subset, not full benchmark')
    p.add_argument('--jobs', type=int, default=16)
    p.add_argument('--limit', type=int, default=0, help='Max raw rows per dataset after filtering; 0 = all')
    p.add_argument('--compile-timeout', type=float, default=120)
    p.add_argument('--run-timeout', type=float, default=5)
    p.add_argument('--exebench-include', type=Path, default=Path('third_party/exebench/exebench'))
    p.add_argument('--extra-flag', action='append', default=[])
    p.add_argument('--link-flag', action='append', default=[])
    p.add_argument('--rel-tol', type=float, default=1e-9)
    p.add_argument('--abs-tol', type=float, default=0.0)
    p.add_argument('--allow-native-execution', action='store_true', help='Acknowledge execution of dataset code in your isolated environment')
    args = p.parse_args()
    if not args.allow_native_execution:
        p.error('Use an isolated environment for untrusted C/C++ code; then specify --allow-native-execution')
    if args.jobs < 1 or args.limit < 0 or min(args.compile_timeout, args.run_timeout) <= 0 or min(args.rel_tol, args.abs_tol) < 0:
        p.error('Invalid jobs, limit, timeout or tolerance')
    args.raw = args.raw.resolve()
    args.archive = (args.archive or args.raw / 'jordiae-exebench-v1.01' / 'test_real.tar.gz').resolve()
    args.exebench_include = args.exebench_include.resolve()
    selected = DATASETS if args.subset == 'all' else (args.subset,)
    if 'exebench' in selected:
        if not args.archive.is_file():
            p.error(f'Missing {args.archive}')
        if not (args.exebench_include / 'nlohmann' / 'json.hpp').is_file():
            p.error(f'Missing {args.exebench_include}/nlohmann/json.hpp; clone official jordiae/exebench repository')
    for subset in selected:
        if subset != 'exebench':
            path = args.raw / 'llm4binary-decompile-eval' / subset / 'data-00000-of-00001.arrow'
            if not path.is_file():
                p.error(f'Missing {path}')
    versions = {}
    if 'exebench' in selected and args.exebench_mode == 'split':
        for name in (args.gxx,args.ast_clang,args.objcopy):
            if not shutil.which(name): p.error(f'Tool not found: {name}')
            versions[name] = subprocess.check_output([name,'--version'],text=True).splitlines()[0]
    if 'exebench' in selected and args.exebench_mode == 'fixed-mixed' and not shutil.which(args.gxx):
        p.error(f'Compiler not found: {args.gxx}')
    for family in (('gcc', 'clang') if args.compiler == 'all' else (args.compiler,)):
        for lang in (('c','cpp') if 'exebench' in selected and args.exebench_mode == 'legacy' else ('c',)):
            name = toolchain(family, lang, args)
            path = shutil.which(name)
            if not path:
                p.error(f'Compiler not found: {name}')
            versions[f'{family}_{lang}'] = {'path': path, 'version': subprocess.check_output([path, '--version'], text=True).splitlines()[0]}
    retry_keys = None
    if args.retry_from:
        if args.retry_from.resolve() == (args.out_dir/'failures.jsonl').resolve(): p.error('Use a separate output directory for retries')
        with args.retry_from.open() as f:
            retry_keys = {(r['dataset'],r['sample_id'],r['language'],r['compiler'],r['optimization']) for r in map(json.loads,f) if r.get('language') == 'c'}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config['compiler_versions'] = versions
    config['validator_version'] = VERSION
    config['partial_retry'] = retry_keys is not None
    (args.out_dir / 'config.json').write_text(json.dumps(config, indent=2, ensure_ascii=False), encoding='utf-8')
    from tqdm import tqdm
    all_results = []
    with (args.out_dir / 'results.jsonl').open('w', encoding='utf-8') as full, \
         (args.out_dir / 'failures.jsonl').open('w', encoding='utf-8') as bad, \
         (args.out_dir / 'valid_samples.jsonl').open('w', encoding='utf-8') as good, \
         cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for subset in selected:
            rows = list(load_rows(subset, args))
            tasks = list(make_tasks(rows, args))
            if retry_keys is not None:
                tasks = [t for t in tasks if (t[0]['dataset'],t[0]['sample_id'],t[0]['language'],t[1],t[2]) in retry_keys]
            if not tasks:
                print(f'WARNING: no selected tasks for {subset}')
            futures = {pool.submit(validate, task, args) for task in tasks}
            with tqdm(total=len(futures), desc=subset, unit='sample') as bar:
                passed = 0
                for future in cf.as_completed(futures):
                    futures.remove(future)
                    r = future.result()
                    write_jsonl(full, r)
                    if r['oracle_validated']:
                        write_jsonl(good, {k: r[k] for k in ('dataset', 'sample_id', 'problem_id', 'language', 'compiler', 'optimization', 'origin')})
                        passed += 1
                    else:
                        write_jsonl(bad, r)
                    # Keep only summary fields in memory.
                    all_results.append({k: v for k, v in r.items() if k not in ('cases', 'native_compiles', 'harness_compiles', 'build_stages')})
                    bar.update()
                    bar.set_postfix(valid=passed)
            del futures, tasks, rows
    report = summarize(all_results)
    if retry_keys is None:
        write_common(all_results,args.out_dir)
    else:
        print('WARNING: retry-only results; do not use as full benchmark or common set.')
    (args.out_dir / 'summary.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    import csv
    if report:
        with (args.out_dir / 'summary.csv').open('w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(report[0]))
            writer.writeheader()
            writer.writerows(report)
    print('\nDataset / compiler / opt | total | native compile | harness compile | all tests pass | validated')
    for r in report:
        if r['language'] == 'all' and r['compiler'] != 'all':
            print(f"{r['dataset']:10} {r['compiler']:5} {r['optimization']:3} | {r['total']:5} | "
                  f"{r['native_compile_pass_pct']:7.2f}% | {r['test_compile_pass_pct']:7.2f}% | "
                  f"{r['execution_pass_pct']:7.2f}% | {r['oracle_validated_pct']:7.2f}%")
    print(f'Results: {args.out_dir.resolve()}')


if __name__ == '__main__':
    main()
