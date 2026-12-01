#!/usr/bin/env python3
"""Build a strict C-only, Clang-validated, assembly-backed benchmark.

Every exported problem has passed every test at every requested optimization.
ExeBench adaptation is deliberately conservative: scalar and flat numeric arrays,
explicit direct wrapper mappings (or opt-in named-key heuristic). It is NOT
an implementation of the entire official C++ wrapper protocol.
Run exclusively inside an isolated disposable environment (untrusted code).
"""
import argparse
import collections
import concurrent.futures as cf
import hashlib
import io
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

OPTS = ('O0', 'O1', 'O2', 'O3')
DATASETS = ('humaneval', 'mbpp', 'exebench')
IDENT = re.compile(r'^[A-Za-z_][A-Za-z0-9_]*$')
RET_KEYS = {'return', 'ret', 'retval', 'return_value', 'return_val', 'ret_val', '__return__', '__ret__', 'result', 'rv'}
INT_TYPES = {'char','signed char','unsigned char','short','short int','signed short','signed short int','unsigned short','unsigned short int','int','signed','signed int','unsigned','unsigned int','long','long int','signed long','signed long int','unsigned long','unsigned long int','long long','long long int','signed long long','signed long long int','unsigned long long','unsigned long long int','_Bool'}
FLOAT_TYPES = {'float','double','long double'}

class Reject(Exception):
    def __init__(self, stage, detail):
        super().__init__(detail)
        self.stage = stage


def dump(x):
    return json.dumps(x, ensure_ascii=True, allow_nan=False, sort_keys=True)


def sha(x):
    return hashlib.sha256(dump(x).encode()).hexdigest()


def run(cmd, cwd, timeout, full_stdout=False):
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        p = subprocess.Popen([str(x) for x in cmd], cwd=cwd, stdin=subprocess.DEVNULL,
                             stdout=out, stderr=err, start_new_session=True)
        timeout_hit = False
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timeout_hit = True
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
        def read(f, full=False):
            f.seek(0, 2)
            n = f.tell()
            if full and n > 128 * 1024 * 1024:
                raise Reject('tool_output_limit', 'tool output exceeds 128 MiB')
            f.seek(0 if full else max(0, n-12000))
            return f.read().decode('utf-8', 'replace')
        return dict(ok=not timeout_hit and p.returncode == 0, timeout=timeout_hit,
                    returncode=p.returncode, stdout=read(out, full_stdout), stderr=read(err))


def checked(cmd, cwd, timeout, stage, full_stdout=False):
    r = run(cmd, cwd, timeout, full_stdout)
    if not r['ok']:
        raise Reject(stage, dump({'command': list(map(str, cmd)), **r}))
    return r['stdout']


def iter_raw_exebench(archive):
    import zstandard as zstd
    with tarfile.open(archive, 'r:gz') as tar:
        members = sorted((m for m in tar if m.isfile() and m.name.endswith('.jsonl.zst')), key=lambda m: m.name)
        if not members:
            raise ValueError('No .jsonl.zst members in archive')
        for member in members:
            with tar.extractfile(member) as raw, zstd.ZstdDecompressor().stream_reader(raw) as stream:
                with io.TextIOWrapper(stream, encoding='utf-8') as text:
                    for line_no, line in enumerate(text, 1):
                        if line.strip():
                            rec = json.loads(line)
                            yield rec.get('text', rec), member.name, line_no


def load_rows(dataset, args):
    if dataset == 'exebench':
        for i, (r, member, line) in enumerate(iter_raw_exebench(args.archive)):
            yield dict(dataset=dataset, problem_id=f'exebench_test_real_{i:06d}', source=r.get('func_def') or '',
                       deps=r.get('real_deps') or '', name=r.get('fname') or '', pairs=r.get('real_io_pairs'),
                       wrapper=r.get('real_exe_wrapper') or '', origin={'member':member,'line':line},
                       iospec=r.get('real_iospec'))
    else:
        from datasets import Dataset
        path = args.raw / 'llm4binary-decompile-eval' / dataset / 'data-00000-of-00001.arrow'
        ds = Dataset.from_file(str(path))
        # O0 rows define canonical problem IDs; recompile each at all requested levels.
        # This avoids relying on identical Arrow IDs across optimization variants.
        seen = set()
        for i, r in enumerate(ds):
            if str(r.get('language') or '').strip().lower() != 'c':
                continue
            if str(r.get('opt') or '').strip().lstrip('-').upper() != 'O0':
                continue
            pid = f"{dataset}_{r.get('index', i)}"
            if pid in seen:
                raise ValueError(f'Duplicate canonical O0 problem ID: {pid}')
            seen.add(pid)
            yield dict(dataset=dataset, problem_id=pid, source=r.get('func') or '', deps=r.get('func_dep') or '',
                       name=r.get('func_name') or '', test=r.get('test') or '', asm_hint=r.get('asm') or '', origin={'row':i,'file':str(path)})


def symbol_hint(name):
    # Upstream func_name can be a signature, not a C identifier.
    name = str(name or '').strip()
    if IDENT.fullmatch(name):
        return name
    m = re.search(r'\b([A-Za-z_]\w*)\s*\(', name)
    return m.group(1) if m else ''


def ast_documents(raw):
    # Clang -ast-dump-filter may emit multiple adjacent JSON objects.
    decoder = json.JSONDecoder()
    i = 0
    while i < len(raw):
        while i < len(raw) and raw[i].isspace(): i += 1
        if i == len(raw): break
        node, i = decoder.raw_decode(raw, i)
        yield node


def location_offsets(loc, path):
    # Prefer macro expansion locations in the actual translation unit;
    # never treat offsets into included headers as offsets into this file.
    for point in (loc.get('expansionLoc'), loc, loc.get('spellingLoc')):
        if not isinstance(point, dict) or 'offset' not in point or point.get('includedFrom'):
            continue
        f = point.get('file')
        if f and Path(f).name != path.name:
            continue
        yield point['offset']


def ast_for(code, source_start, source_end, name, work, args, *, asm_hint='', test='', fallback=False):
    path = work / 'ast_input.c'
    path.write_text(code, encoding='utf-8')
    hint = symbol_hint(name)
    asm_names = set(re.findall(r'^\s*(?:[0-9a-fA-F]+\s+)?<([A-Za-z_]\w*)>:\s*$', asm_hint, re.M))
    base = [args.clang, '-x', 'c', '-std=gnu11', *args.cflag, '-Xclang', '-ast-dump=json']
    def collect(filter_name=None):
        cmd = base + (['-Xclang', '-ast-dump-filter='+filter_name] if filter_name else [])
        raw = checked(cmd+['-fsyntax-only',path.name],work,args.compile_timeout,'ast',True)
        found = {}
        for tree in ast_documents(raw):
            nodes = tree.get('inner',[]) if tree.get('kind')=='TranslationUnitDecl' else [tree]
            for n in nodes:
                if n.get('kind')!='FunctionDecl' or not any(k.get('kind')=='CompoundStmt' for k in n.get('inner',[])):
                    continue
                nm = n.get('name','')
                if not IDENT.fullmatch(nm): continue
                locs = list(location_offsets(n.get('loc',{}),path))
                body = next(k for k in n['inner'] if k.get('kind')=='CompoundStmt')
                ends = list(location_offsets(body.get('range',{}).get('end',{}),path))
                # The declaration prefix may start outside func (e.g. an attribute
                # or a macro in deps), but the name and body must belong to func.
                if not any(source_start <= x < source_end for x in locs): continue
                if not any(source_start <= x < source_end for x in ends): continue
                found[nm] = n
        return found
    found={}
    for h in dict.fromkeys([hint,*sorted(asm_names)]):
        if h: found.update(collect(h))
    if hint in found:
        return found[hint], None
    matches=asm_names & found.keys()
    if len(matches)==1:
        return found[next(iter(matches))], None
    if fallback or not hint:
        found.update(collect())
        if hint in found: return found[hint],None
        matches=asm_names & found.keys()
        if len(matches)==1: return found[next(iter(matches))],None
        called=[n for n in found if re.search(r'\b'+re.escape(n)+r'\s*\(',test)]
        if len(called)==1: return found[called[0]],None
        # Do not silently replace a named target with an unrelated helper.
        if len(found)==1 and not hint and not asm_names:
            return next(iter(found.values())),None
    raise Reject('target_definition',f'upstream={name!r}, normalized={hint!r}, assembly_labels={sorted(asm_names)}, candidates={sorted(found)}')


def io_map(v):
    if isinstance(v, dict):
        return v
    if isinstance(v, list) and all(isinstance(x,dict) and set(x) >= {'var','value'} for x in v):
        d = {}
        for x in v:
            k = x['var']
            if k in d:
                raise Reject('unsupported_io', f'duplicate IO key {k}')
            d[k] = json.loads(x['value']) if isinstance(x['value'],str) else x['value']
        return d
    raise Reject('unsupported_io', 'IO must be an object or flattened var/value records')


def base_type(t):
    t = re.sub(r'\b(const|volatile|restrict|__restrict|__restrict__)\b','', t)
    return ' '.join(t.split())


def scalar_type(t):
    t = base_type(t)
    if t not in INT_TYPES | FLOAT_TYPES:
        raise Reject('unsupported_type', t)
    return t


def literal(v, t):
    if t in FLOAT_TYPES:
        if type(v) not in (int,float) or not math.isfinite(float(v)):
            raise Reject('unsupported_value', repr(v))
        return float(v).hex() + ('L' if t == 'long double' else '')
    if type(v) not in (bool,int):
        raise Reject('unsupported_value', f'{t}: {v!r}')
    v = int(v)
    # Explicit integer domain checks for x86-64 LP64, char signedness assumed default.
    bits = 8 if 'char' in t else 16 if 'short' in t else 64 if 'long' in t else 1 if t == '_Bool' else 32
    unsigned = 'unsigned' in t or t == '_Bool'
    lo, hi = (0, (1<<bits)-1) if unsigned else (-(1<<(bits-1)), (1<<(bits-1))-1)
    if not lo <= v <= hi:
        raise Reject('unsupported_value', f'{v} outside {t} range')
    if v == -(1<<63):
        return '(-9223372036854775807LL - 1LL)'
    return str(v) + ('ULL' if unsigned else 'LL')


def assert_line(expr, v, t, args, number):
    val = literal(v,t)
    # Compare floating output as a number, not rounded to the target type first.
    if t in FLOAT_TYPES:
        expected = float(v).hex() + 'L'
        return (f'if (!(fabsl((long double)({expr}) - ({expected})) <= '
                f'fmaxl({args.abs_tol.hex()}L, {args.rel_tol.hex()}L * '
                f'fmaxl(fabsl((long double)({expr})), fabsl({expected}))))) return {number};')
    return f'if (({expr}) != ({t})({val})) return {number};'


def wrapper_contract(wrapper, name, names, inputs, outputs, ret, policy):
    """Recognize a deliberately small, inspectable subset of C++ wrapper syntax.

    Strict mode checks the call argument order and direct JSON read/write bindings.
    It rejects unfamiliar syntax rather than guessing an IO layout. Named mode is
    an explicitly experimental fallback, not a verified translation of a wrapper.
    """
    if not re.search(r'\b' + re.escape(name) + r'\s*\(', wrapper):
        raise Reject('unsupported_wrapper', 'target call missing in official wrapper')
    if any(json.dumps(k) not in wrapper for k in set(inputs)|set(outputs)):
        raise Reject('unsupported_wrapper', 'one or more IO keys not present literally in wrapper')
    if policy == 'named':
        if set(inputs) != set(names):
            raise Reject('unsupported_io', f'parameter keys {names!r} != inputs {sorted(inputs)!r}')
        extra = set(outputs) - set(names)
        if ret == 'void':
            if extra: raise Reject('unsupported_io', f'void function extra outputs: {sorted(extra)}')
            return dict(zip(names,names)), None, {k:k for k in outputs}
        if len(extra)!=1 or next(iter(extra)).lower() not in RET_KEYS:
            raise Reject('unsupported_io', f'unknown return-output key: {sorted(extra)}')
        rk=next(iter(extra))
        return dict(zip(names,names)), rk, {k:k for k in outputs if k!=rk}
    # Restrict to one simple call with arguments of the form v, v.data(), &v[0].
    code=re.sub(r'/\*.*?\*/|//[^\n]*','',wrapper,flags=re.S)
    matches=list(re.finditer(r'\b'+re.escape(name)+r'\s*\(([^;{}]*?)\)\s*;',code))
    # Nested calls such as v.data() work because the final ')' must precede ';'.
    if len(matches)!=1:
        raise Reject('unsupported_wrapper', 'cannot establish unique simple target call')
    call=matches[0]; raw_args=call.group(1).strip()
    args=[] if not raw_args else [x.strip() for x in raw_args.split(',')]
    if len(args)!=len(names):
        raise Reject('unsupported_wrapper', 'call argument count differs from C declaration')
    vars=[]
    for v in args:
        m=re.fullmatch(r'(?:&\s*)?([A-Za-z_]\w*)(?:\s*\[\s*0\s*\]|\s*\.\s*data\s*\(\s*\))?',v)
        if not m: raise Reject('unsupported_wrapper', f'complex call argument: {v}')
        vars.append(m.group(1))
    if len(set(vars))!=len(vars):
        raise Reject('unsupported_wrapper','shared argument storage / aliasing')
    def access(k):
        q=re.escape(json.dumps(k))
        return r'(?:\[\s*'+q+r'\s*\]|\.\s*at\s*\(\s*'+q+r'\s*\))'
    before=code[:call.start()]
    # Require a simple initialization/assignment from a single named JSON key.
    mapping={}
    for pname,var in zip(names,vars):
        keys=[]
        for k in inputs:
            pattern=(r'\b'+re.escape(var)+r'\s*=\s*[A-Za-z_]\w*\s*'+access(k)
                     +r'(?:\s*\.\s*get\s*<[^;{}\n]+>\s*\(\s*\))?\s*;')
            if re.search(pattern,before): keys.append(k)
        if len(keys)!=1: raise Reject('unsupported_wrapper',f'cannot uniquely map argument {var}: {keys}')
        mapping[pname]=keys[0]
    if len(set(mapping.values()))!=len(mapping) or set(mapping.values())!=set(inputs):
        raise Reject('unsupported_wrapper','not all input keys map one-to-one to arguments')
    # Detect either a direct output assignment from call, or a simple local return variable.
    stmt_start=max(before.rfind(';'),before.rfind('{'),before.rfind('}'))+1
    lhs=before[stmt_start:].strip()
    direct=[k for k in outputs if re.search(access(k)+r'\s*=\s*$',lhs)]
    after=code[call.end():]
    def writes(k,var):
        return bool(re.search(access(k)+r'\s*=\s*'+re.escape(var)+r'\s*;',after))
    rk=None
    if ret!='void':
        if len(direct)==1: rk=direct[0]
        else:
            m=re.search(r'\b([A-Za-z_]\w*)\s*=\s*$',lhs)
            if not m: raise Reject('unsupported_wrapper','cannot identify return-value binding')
            keys=[k for k in outputs if writes(k,m.group(1))]
            if len(keys)!=1: raise Reject('unsupported_wrapper','cannot identify unique return-output key')
            rk=keys[0]
    elif direct or lhs:
        raise Reject('unsupported_wrapper','unexpected assignment for void call')
    output_map={}
    for k in outputs:
        if k==rk: continue
        candidates=[pname for pname,var in zip(names,vars) if writes(k,var)]
        if len(candidates)!=1: raise Reject('unsupported_wrapper',f'cannot map output {k} to an argument')
        output_map[candidates[0]]=k
    if len(output_map)+int(rk is not None)!=len(outputs):
        raise Reject('unsupported_wrapper','unmapped output keys or multiple outputs for one argument')
    return mapping,rk,output_map

def make_exe_test(node, pair, wrapper, args, i, dummy_after):
    name = node['name']
    if node.get('variadic') or name == 'main':
        raise Reject('unsupported_type', 'variadic or main target')
    fn_type = node['type']['qualType']
    # Function pointer return types and typedef-only return types are deliberately rejected.
    if '(' not in fn_type:
        raise Reject('unsupported_type', fn_type)
    ret = base_type(fn_type.split('(',1)[0])
    if ret != 'void':
        ret = scalar_type(ret)
    params = [x for x in node.get('inner', []) if x.get('kind') == 'ParmVarDecl']
    names = [p.get('name') for p in params]
    if any(not x or not IDENT.fullmatch(x) for x in names) or len(set(names)) != len(names):
        raise Reject('unsupported_type', 'unnamed/duplicate parameters')
    inputs, outputs = io_map(pair['input']), io_map(pair['output'])
    if not outputs:
        raise Reject('unsupported_io', 'no observable output')
    mapping, rk, output_map = wrapper_contract(wrapper,name,names,inputs,outputs,ret,args.wrapper_policy)
    lines, call, checks = [], [], []
    for j, p in enumerate(params):
        key = names[j]
        t = p['type'].get('desugaredQualType',p['type']['qualType'])
        t = base_type(t)
        v = inputs[mapping[key]]
        local = f'eb_arg_{j}'
        if '*' in t:
            if t.count('*') != 1 or not t.endswith('*'):
                raise Reject('unsupported_type', t)
            elt = scalar_type(t[:-1])
            if not isinstance(v,list) or not v:
                raise Reject('unsupported_io', f'{key}: only nonempty flat numeric arrays supported')
            vals = ', '.join(literal(x,elt) for x in v)
            lines.append(f'{elt} {local}[{len(v)}] = {{{vals}}};')
            if key in output_map:
                o = outputs[output_map[key]]
                if not isinstance(o,list) or len(o) != len(v):
                    raise Reject('unsupported_io', f'{key}: output array shape differs')
                checks.extend(assert_line(f'{local}[{k}]', x, elt,args,2) for k,x in enumerate(o))
        else:
            t = scalar_type(t)
            if key in output_map:
                # By-value parameters cannot expose a modified value via a C call.
                raise Reject('unsupported_io', f'{key}: by-value output not supported')
            lines.append(f'{t} {local} = ({t})({literal(v,t)});')
        call.append(local)
    invocation = name + '(' + ', '.join(call) + ')'
    if ret == 'void':
        lines.append(invocation + ';')
    else:
        lines.append(f'{ret} eb_result = {invocation};')
        checks.append(assert_line('eb_result',outputs[rk],ret,args,3))
    if not checks:
        raise Reject('unsupported_io','no assertions generated')
    # A target calling exit(0) before checks must not count as success.
    program = (dummy_after + '\n#include <stdlib.h>\n#include <math.h>\n'
               'static int eb_checked;\nstatic void eb_exit_guard(void) { if (!eb_checked) abort(); }\n'
               'int main(void) {\n  if (atexit(eb_exit_guard) != 0) return 1;\n  '
               + '\n  '.join(lines+checks) + '\n  eb_checked = 1;\n  return 0;\n}\n')
    return {'name':f'exebench_case_{i:04d}', 'program':program}


def prepare(row, work, args):
    src, deps, name = row['source'], row['deps'], row['name']
    if not src.strip():
        raise Reject('missing_source', 'empty reference source')
    if row['dataset'] != 'exebench':
        if not row['test'].strip():
            raise Reject('missing_test', 'empty upstream harness')
        return deps, src, name, [{'name':'upstream_harness','program':row['test']}], ''
    pairs = row['pairs']
    if not isinstance(pairs,list) or not pairs or not all(isinstance(p,dict) and 'input' in p and 'output' in p and p['output'] is not None for p in pairs):
        raise Reject('missing_test','invalid/missing original IO pairs')
    if not name or not IDENT.fullmatch(name) or not row['wrapper']:
        raise Reject('unsupported_wrapper','missing name or official wrapper')
    dummies = [p.get('dummy_funcs') or '' for p in pairs]
    if not all(isinstance(d,str) for d in dummies):
        raise Reject('unsupported_io','non-string dummy functions')
    common = dummies[0] if len(set(dummies)) == 1 else ''
    dep = deps + ('\n'+common if common else '')
    # If dummies vary, keep each in its own test program, after source. Exact
    # exported order is tested; no hidden prefix in the runner.
    first_dummy = '' if common else dummies[0]
    code = dep + '\n' + src + '\n' + first_dummy + '\n'
    start = len((dep+'\n').encode())
    node,_ = ast_for(code,start,start+len(src.encode()),name,work,args)
    tests = [make_exe_test(node,p,row['wrapper'],args,i,'' if common else dummies[i]) for i,p in enumerate(pairs)]
    return dep,src,name,tests,first_dummy


def cflags(opt,args):
    return ['-x','c','-std=gnu11',f'-{opt}',*args.cflag,'-UNDEBUG']


def asm_extract(work, args, name):
    text = checked([args.objdump,'-d','-M','att','--no-show-raw-insn','--disassemble='+name,'assembly.elf'],work,args.compile_timeout,'objdump',True)
    header = re.compile(r'^\s*[0-9a-fA-F]+\s+<([^>]+)>:$')
    insn = re.compile(r'^\s*[0-9a-fA-F]+:\s*(.+?)\s*$')
    inside=False; found=0; lines=[]
    for line in text.splitlines():
        m = header.match(line)
        if m:
            inside=m.group(1)==name
            if inside: found += 1
            continue
        if inside:
            m=insn.match(line)
            if not m: continue
            inst=re.sub(r'\s+#\s+[0-9a-fA-Fx]+\s+<[^>]+>\s*$','',m.group(1))
            p=inst.split(None,1)
            lines.append(f'{p[0]:<6} {p[1]}' if len(p)==2 else p[0])
    if found!=1 or not lines:
        raise Reject('assembly_extract',f'function {name!r} not uniquely emitted')
    if re.search(r'<'+re.escape(name)+r'\.(?:cold|part|isra|constprop|llvm|clone)(?:[.\w]*)(?:\+0x[0-9a-f]+)?>','\n'.join(lines)):
        raise Reject('assembly_extract','target references split function')
    return f'<{name}>:\n'+'\n'.join(lines)


def build_one(row,args):
    pid=row['problem_id']; records=[]; details=[]
    result={'dataset':row['dataset'],'problem_id':pid,'origin':row['origin'],'language':'c','configurations':details}
    try:
        with tempfile.TemporaryDirectory(prefix='clang-c-bench-') as tmp:
            work=Path(tmp)
            deps,src,name,tests,first_dummy=prepare(row,work,args)
            if not tests: raise Reject('missing_test','no tests')
            prefix=deps+'\n'; native=prefix+src+'\n'
            # Parse independently to locate the original target and insert an emission-only
            # attribute in a private assembly-build copy, never in exported source.
            asm_source=native+first_dummy+'\n'
            node,_=ast_for(asm_source,len(prefix.encode()),len((prefix+src).encode()),name,work,args,asm_hint=row.get('asm_hint',''),test=row.get('test',''),fallback=row['dataset']!='exebench')
            name=node['name']
            if name=='main' or not IDENT.fullmatch(name): raise Reject('target_definition','unsupported function name')
            result.update(function_name=name,test_count=len(tests),source_sha256=sha([deps,src]),tests_sha256=sha(tests))
            # Keep a reference in a private assembly translation unit; no source-offset insertion.
            anchor = 'eb_keep_' + sha(pid)[:16]
            annotated=(asm_source + f'\nstatic __typeof__(&{name}) {anchor} __attribute__((used)) = &{name};\n').encode()
            (work/'native.c').write_text(native,encoding='utf-8')
            (work/'assembly.c').write_bytes(annotated+b'\nint main(void) { return 0; }\n')
            for opt in args.opts:
                detail={'optimization':opt,'native_compile_pass':False,'test_compile_pass':False,'execution_pass':False,'assembly_pass':False,'cases':[]}
                details.append(detail)
                try:
                    checked([args.clang,*cflags(opt,args),'-c','native.c','-o','native.o'],work,args.compile_timeout,'native_compile')
                    detail['native_compile_pass']=True
                    for test in tests:
                        case={'name':test['name'],'compile_pass':False,'execution_pass':False}; detail['cases'].append(case)
                        try:
                            (work/'test.c').write_text(native+'\n'+test['program']+'\n',encoding='utf-8')
                            checked([args.clang,*cflags(opt,args),'test.c','-o','test.bin','-lm',*args.ldflag],work,args.compile_timeout,'test_compile')
                            case['compile_pass']=True
                            for rep in range(args.repeats):
                                checked(['./test.bin'],work,args.run_timeout,'test_execute')
                            case['execution_pass']=True
                        except Reject as e:
                            case.update(stage=e.stage,error=str(e))
                    detail['test_compile_pass']=len(detail['cases'])==len(tests) and all(c['compile_pass'] for c in detail['cases'])
                    detail['execution_pass']=detail['test_compile_pass'] and all(c['execution_pass'] for c in detail['cases'])
                    if not detail['execution_pass']:
                        raise Reject('tests_failed','one or more original test programs failed')
                    checked([args.clang,*cflags(opt,args),'assembly.c','-o','assembly.elf','-lm',*args.ldflag],work,args.compile_timeout,'assembly_link')
                    asm=asm_extract(work,args,name)
                    detail['assembly_pass']=True
                    records.append(dict(sample_id=f'{pid}_clang_{opt}',problem_id=pid,compiler='clang',optimization=opt,
                                        architecture='x86_64',language='c',assembly=asm,reference_source=src,
                                        dependencies=deps,tests=tests))
                except Reject as e:
                    detail.update(stage=e.stage,error=str(e))
                # Fail fast by problem unless complete diagnostics requested.
                if not detail['assembly_pass'] and not args.full_diagnostics:
                    break
            result['retained']=len(records)==len(args.opts) and all(x['assembly_pass'] for x in details)
            if not result['retained']: records=[]
    except Reject as e:
        result.update(retained=False,stage=e.stage,error=str(e)); records=[]
    except Exception as e:
        result.update(retained=False,stage='internal_error',error=f'{type(e).__name__}: {e}'); records=[]
    return result,records


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--subset',choices=('all',*DATASETS),default='all')
    p.add_argument('--raw',type=Path,default=Path('data/raw'))
    p.add_argument('--archive',type=Path)
    p.add_argument('--clang',default='clang-14')
    p.add_argument('--objdump',default='objdump')
    p.add_argument('--opt',choices=('all',*OPTS),default='all')
    p.add_argument('--jobs',type=int,default=16)
    p.add_argument('--limit',type=int,default=0,help='Canonical C functions per dataset; zero = all')
    p.add_argument('--compile-timeout',type=float,default=120)
    p.add_argument('--run-timeout',type=float,default=10)
    p.add_argument('--repeats',type=int,default=1)
    p.add_argument('--rel-tol',type=float,default=1e-9)
    p.add_argument('--abs-tol',type=float,default=0.0)
    p.add_argument('--cflag',action='append',default=[],help='Use --cflag=-I/path; only trusted compile flags')
    p.add_argument('--ldflag',action='append',default=[])
    p.add_argument('--wrapper-policy',choices=('strict','named'),default='strict',help='Strict direct wrapper mappings; named is experimental and not verified wrapper translation')
    p.add_argument('--full-diagnostics',action='store_true',help='Continue with other optimization levels on failures')
    p.add_argument('--out-dir',type=Path,default=Path('data/import/clang_c_validated'))
    p.add_argument('--allow-native-execution',action='store_true')
    args=p.parse_args()
    if not args.allow_native_execution: p.error('Run in an isolated disposable environment, then explicitly pass --allow-native-execution')
    if min(args.jobs,args.repeats)<1 or args.limit<0 or min(args.compile_timeout,args.run_timeout)<=0 or not all(math.isfinite(x) and x>=0 for x in (args.rel_tol,args.abs_tol)): p.error('invalid limits/tolerances')
    args.opts=OPTS if args.opt=='all' else (args.opt,)
    args.raw=args.raw.resolve(); args.archive=(args.archive or args.raw/'jordiae-exebench-v1.01'/'test_real.tar.gz').resolve()
    for attr in ('clang','objdump'):
        exe=shutil.which(getattr(args,attr))
        if not exe: p.error(f'Missing {attr}: {getattr(args,attr)}')
        setattr(args,attr,str(Path(exe).absolute()))
    target=subprocess.check_output([args.clang,'-dumpmachine'],text=True).strip()
    if not target.startswith('x86_64'): p.error(f'Only x86-64 native target supported: {target}')
    selected=DATASETS if args.subset=='all' else (args.subset,)
    args.out_dir.mkdir(parents=True,exist_ok=True)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config['clang_version']=subprocess.check_output([args.clang,'--version'],text=True).splitlines()[0]
    config['target']=target; config['protocol']='pure_c_scalar_flat_array_'+args.wrapper_policy+'_v2'; config['assembly_build']='linked ELF with used function-pointer anchor in private source copy, empty main; first dummy context if varied'
    (args.out_dir/f'config_{args.subset}_{args.opt}.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    from tqdm import tqdm
    summary={}
    import itertools
    for ds in selected:
        rows=list(itertools.islice(load_rows(ds,args),args.limit or None))
        if not rows: raise SystemExit(f'No canonical C functions found: {ds}')
        stats=collections.Counter(total_functions=len(rows)); reasons=collections.Counter(); byopt=collections.defaultdict(collections.Counter)
        output=args.out_dir/f'{ds}_clang_{args.opt}.jsonl'
        # Reproducible ordering independent of parallel completion; temporary output is
        # renamed only after the dataset is processed completely.
        pending=output.with_suffix('.jsonl.tmp')
        with pending.open('w',encoding='utf-8') as out, (args.out_dir/f'{ds}_validation.jsonl').open('w',encoding='utf-8') as log, (args.out_dir/f'{ds}_excluded.jsonl').open('w',encoding='utf-8') as bad, cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            results=pool.map(lambda r:build_one(r,args),rows)
            for result,records in tqdm(results,total=len(rows),desc=ds,unit='func'):
                log.write(dump(result)+'\n'); log.flush()
                for d in result['configurations']:
                    c=byopt[d['optimization']]; c['attempted']+=1
                    for k in ('native_compile_pass','test_compile_pass','execution_pass','assembly_pass'):
                        c[k]+=int(d[k])
                    if not d['assembly_pass']: c['failed:'+d.get('stage','unknown')]+=1
                if records:
                    for rec in records: out.write(json.dumps(rec,ensure_ascii=True,allow_nan=False)+'\n')
                    stats['retained_functions']+=1; stats['exported_variants']+=len(records)
                else:
                    bad.write(dump(result)+'\n'); bad.flush(); stats['excluded_functions']+=1
                    stage=result.get('stage') or next((d.get('stage','unknown') for d in result['configurations'] if not d['assembly_pass']),'unknown')
                    reasons[stage]+=1
        pending.replace(output)
        summary[ds]={**stats,'retained_functions':stats['retained_functions'],'exported_variants':stats['exported_variants'],'excluded_functions':stats['excluded_functions'],'reasons':dict(reasons),'by_optimization':{k:dict(v) for k,v in byopt.items()},'output':str(output)}
        print(ds, json.dumps(summary[ds],ensure_ascii=False))
        (args.out_dir/f'{ds}_summary_{args.opt}.json').write_text(json.dumps(summary[ds],indent=2),encoding='utf-8')
        (args.out_dir/f'summary_{args.subset}_{args.opt}.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')

    if args.subset=='all':
        combined=args.out_dir/f'all_clang_{args.opt}.jsonl'
        tmp=combined.with_suffix('.jsonl.tmp')
        with tmp.open('wb') as out:
            for ds in selected:
                with Path(summary[ds]['output']).open('rb') as src: shutil.copyfileobj(src,out)
        tmp.replace(combined)
        print('Combined:',combined)

if __name__=='__main__': main()
