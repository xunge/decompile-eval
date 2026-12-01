#!/usr/bin/env python3
"""Dual compiler benchmark based on V5.1: GCC and Clang, C-only.
Strict common intersection across eight configurations.
HumanEval/MBPP: native C harness. ExeBench: independent native C compile
plus official C++ mixed-wrapper execution, NOT execution of the C object.
Versioned per-dataset/compiler exports; combined exports are opt-in.
All original cases and requested optimization levels must pass. Run inside
an isolated disposable environment; generated and upstream code is untrusted.
"""
import argparse
import copy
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
class Reject(Exception):
    def __init__(self, stage, detail):
        super().__init__(detail)
        self.stage = stage


def dump(x):
    return json.dumps(x, ensure_ascii=True, allow_nan=False, sort_keys=True)


def sha(x):
    return hashlib.sha256(dump(x).encode()).hexdigest()


def run(cmd, cwd, timeout, full_stdout=False, env=None):
    with tempfile.TemporaryFile() as out, tempfile.TemporaryFile() as err:
        p = subprocess.Popen([str(x) for x in cmd], cwd=cwd, stdin=subprocess.DEVNULL,
                             stdout=out, stderr=err, start_new_session=True, env=env)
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


def checked(cmd, cwd, timeout, stage, full_stdout=False, env=None):
    r = run(cmd, cwd, timeout, full_stdout, env)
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
        if getattr(args,'diagnostics_json',None):
            examples=json.loads(args.diagnostics_json.read_text(encoding='utf-8'))['exebench']['examples']
            seen=set()
            for e in examples:
                r=e['raw']
                if r['dataset']!='exebench' or r['problem_id'] in seen: continue
                seen.add(r['problem_id']); yield r
            return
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
    base = [args.clang, '-x', 'c', '-std=gnu11', *getattr(args,'ast_cflag',args.cflag), '-Xclang', '-ast-dump=json']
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


# Keep the original upstream C++ wrapper unchanged except for its temporary
# source include. C linkage does NOT switch the C++ frontend to C syntax.
EXTERN_INCLUDE = re.compile(r'(extern\s*"C"\s*\{\s*#\s*include\s*)["<][^"<>\n]+[">](\s*\})')


def patch_wrapper(wrapper):
    if not isinstance(wrapper,str) or not wrapper.strip():
        raise Reject('missing_wrapper','missing official wrapper')
    patched,n=EXTERN_INCLUDE.subn(lambda m:m.group(1)+'"reference.c"'+m.group(2),wrapper)
    if n!=1: raise Reject('wrapper_include',f'expected one upstream extern C source include, found {n}')
    return patched


def check_pairs(pairs):
    if not isinstance(pairs,list) or not pairs:
        raise Reject('missing_test','no original IO pairs')
    tests=[]
    for i,p in enumerate(pairs):
        if not isinstance(p,dict) or 'input' not in p or 'output' not in p or p['output'] is None:
            raise Reject('invalid_io',f'case {i}: missing input/output')
        dummy=p.get('dummy_funcs')
        if dummy is not None and not isinstance(dummy,str):
            raise Reject('invalid_io',f'case {i}: dummy_funcs is not C source')
        # Keep the raw original JSON structure; no normalization or new oracle.
        t=dict(name=f'exebench_case_{i:04d}',case_id=i,input=p['input'],output=p['output'],
               dummy_funcs=dummy,dummy_funcs_seed=p.get('dummy_funcs_seed'))
        try: dump(t)
        except (TypeError,ValueError) as e: raise Reject('invalid_io',f'case {i}: {e}')
        tests.append(t)
    return tests


def io_difference(actual, expected, rel_tol, abs_tol, path='$'):
    # V1-compatible comparison: identical JSON types, keys, array lengths;
    # floating point tolerance only for float vs float. No ignored fields.
    if type(actual) is not type(expected):
        return {'path':path,'kind':'type_mismatch','actual_type':type(actual).__name__,'expected_type':type(expected).__name__}
    if isinstance(expected,dict):
        if actual.keys()!=expected.keys():
            return {'path':path,'kind':'keys_mismatch','missing':sorted(expected.keys()-actual.keys()),'extra':sorted(actual.keys()-expected.keys())}
        for k,v in expected.items():
            d=io_difference(actual[k],v,rel_tol,abs_tol,path+'['+json.dumps(k)+']')
            if d: return d
    elif isinstance(expected,list):
        if len(actual)!=len(expected): return {'path':path,'kind':'length_mismatch','actual':len(actual),'expected':len(expected)}
        for i,(a,b) in enumerate(zip(actual,expected)):
            d=io_difference(a,b,rel_tol,abs_tol,f'{path}[{i}]')
            if d: return d
    elif isinstance(expected,float):
        if not (math.isfinite(actual) and math.isfinite(expected) and math.isclose(actual,expected,rel_tol=rel_tol,abs_tol=abs_tol)):
            return {'path':path,'kind':'float_mismatch','actual':repr(actual),'expected':repr(expected)}
    elif actual!=expected:
        return {'path':path,'kind':'value_mismatch','actual':repr(actual)[:1000],'expected':repr(expected)[:1000]}
    return None


def no_constant(s):
    raise ValueError('non-finite JSON constant: '+s)


def unique_keys(pairs):
    out={}
    for k,v in pairs:
        if k in out: raise ValueError('duplicate JSON output key: '+k)
        out[k]=v
    return out


def harness_opt(opt,args):
    return opt if args.harness_opt=='match' else args.harness_opt


def test_metadata(protocol,opt,args):
    eb=protocol=='exebench_json'
    return dict(native_compiler_version=args.cc_version,native_compiler_command=Path(args.cc).name,
                test_compiler=args.harness_cxx_version if eb else args.cc_version,
                test_compiler_command=Path(args.harness_cxx if eb else args.cc).name,
                test_optimization=harness_opt(opt,args) if eb else opt,
                test_build_mode='official_mixed_cpp' if eb else 'native_c',
                test_config=dict(cflags=list(args.cflag),cxxflags=list(args.cxxflag) if eb else [],ldflags=list(args.ldflag),
                                 rel_tol=args.rel_tol,abs_tol=args.abs_tol,repeats=args.repeats,
                                 compile_timeout=args.compile_timeout,run_timeout=args.run_timeout))


def case_failure(case,e):
    case.update(stage=e.stage,error=str(e))


def evaluate_cases(sample,source,opt,work,args):
    """Shared build/runner entry point. `source` is the reference OR model C.
    Never reads sample['reference_source'] to evaluate a candidate.
    All tests are attempted, grouped by exact dummy source for ExeBench.
    """
    protocol=sample.get('test_protocol','c_harness')
    tests=sample['tests']; deps=sample['dependencies']
    detail=dict(optimization=opt,native_compile_pass=False,test_compile_pass=False,execution_pass=False,cases=[],groups=[])
    if not isinstance(source,str) or not source.strip(): raise Reject('missing_source','empty candidate')
    if not isinstance(tests,list) or not tests: raise Reject('missing_test','empty tests')
    work.mkdir(parents=True,exist_ok=True)
    if protocol=='c_harness':
        groups={'':list(enumerate(tests))}
    elif protocol=='exebench_json':
        patched=patch_wrapper(sample['wrapper'])
        groups=collections.defaultdict(list)
        for i,t in enumerate(tests):
            if not isinstance(t,dict) or 'input' not in t or 'output' not in t or t['output'] is None: raise Reject('invalid_io',f'case {i}: incomplete IO')
            d=t.get('dummy_funcs')
            if d is not None and not isinstance(d,str): raise Reject('invalid_io',f'case {i}: invalid dummy')
            groups[d or ''].append((i,t))
    else: raise Reject('unknown_protocol',protocol)
    for gid,(dummy,items) in enumerate(groups.items()):
        folder=work/f'group_{gid}'; folder.mkdir()
        code=deps+'\n'+(dummy+'\n' if protocol=='exebench_json' else '')+source+'\n'
        (folder/'reference.c').write_text(code,encoding='utf-8')
        g=dict(group=gid,dummy_sha256=sha(dummy),native_compile_pass=False,case_count=len(items)); detail['groups'].append(g)
        try:
            checked([args.cc,*cflags(opt,args),'-c','reference.c','-o','reference.o'],folder,args.compile_timeout,'native_compile')
            g['native_compile_pass']=True
        except Reject as e:
            case_failure(g,e)
        if protocol=='exebench_json':
            g['test_compile_pass']=False
            if g['native_compile_pass']:
                try:
                    (folder/'wrapper.cpp').write_text(patched,encoding='utf-8')
                    checked([args.harness_cxx,'-x','c++','-std=gnu++17','-'+harness_opt(opt,args),*args.cxxflag,'-UNDEBUG','-fpermissive',
                             '-I',str(args.exebench_include),'wrapper.cpp','-o','test.bin','-lm',*args.ldflag],folder,args.compile_timeout,'wrapper_compile')
                    g['test_compile_pass']=True
                except Reject as e: case_failure(g,e)
        for i,t in items:
            case=dict(case_id=i,name=t.get('name',f'case_{i:04d}'),group=gid,compile_pass=False,execution_pass=False)
            detail['cases'].append(case)
            if not g['native_compile_pass']:
                case.update(stage='native_compile',error='see group compilation log'); continue
            try:
                if protocol=='c_harness':
                    if not isinstance(t.get('program'),str) or not t['program'].strip(): raise Reject('missing_test','empty C harness')
                    (folder/'test.c').write_text(code+'\n'+t['program']+'\n',encoding='utf-8')
                    checked([args.cc,*cflags(opt,args),'test.c','-o','test.bin','-lm',*args.ldflag],folder,args.compile_timeout,'test_compile')
                elif not g['test_compile_pass']:
                    raise Reject('wrapper_compile','see group compilation log')
                case['compile_pass']=True
                for rep in range(args.repeats):
                    if protocol=='c_harness':
                        checked(['./test.bin'],folder,args.run_timeout,'test_execute')
                    else:
                        # No stale output can satisfy a later case.
                        out=folder/'output.json'; out.unlink(missing_ok=True)
                        (folder/'input.json').write_text(json.dumps(t['input'],allow_nan=False),encoding='utf-8')
                        checked(['./test.bin','input.json','output.json'],folder,args.run_timeout,'test_execute')
                        try:
                            if out.stat().st_size>128*1024*1024: raise ValueError('output exceeds 128 MiB')
                            actual=json.loads(out.read_text(encoding='utf-8'),parse_constant=no_constant,object_pairs_hook=unique_keys)
                        except (OSError,ValueError) as e: raise Reject('invalid_output',str(e))
                        diff=io_difference(actual,t['output'],args.rel_tol,args.abs_tol)
                        if diff:
                            case['difference']=diff
                            raise Reject('output_mismatch',dump(diff))
                case['execution_pass']=True
            except Reject as e: case_failure(case,e)
    detail['cases'].sort(key=lambda c:c['case_id'])
    detail['native_compile_pass']=all(g['native_compile_pass'] for g in detail['groups'])
    detail['test_compile_pass']=len(detail['cases'])==len(tests) and all(c['compile_pass'] for c in detail['cases'])
    detail['execution_pass']=detail['test_compile_pass'] and all(c['execution_pass'] for c in detail['cases'])
    detail['testcase_count']=len(tests)
    detail['testcases_passed']=sum(c['execution_pass'] for c in detail['cases'])
    if not detail['execution_pass']:
        detail['stage']='native_compile' if not detail['native_compile_pass'] else ('test_compile' if not detail['test_compile_pass'] else 'tests_failed')
        detail['error']='one or more original cases failed; see cases and groups'
    return detail


def cflags(opt,args):
    return ['-x','c','-std=gnu11',f'-{opt}',*args.cflag,'-UNDEBUG']


def linked_asm_extract(work, args, name):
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
            if re.fullmatch(r'[0-9a-fA-F]{2}(?:\s+[0-9a-fA-F]{2})*',inst): continue
            p=inst.split(None,1)
            lines.append(f'{p[0]:<6} {p[1]}' if len(p)==2 else p[0])
    if found!=1 or not lines:
        raise Reject('assembly_extract',f'function {name!r} not uniquely emitted')
    if re.search(r'<'+re.escape(name)+r'\.(?:cold|part|isra|constprop|llvm|clone)(?:[.\w]*)(?:\+0x[0-9a-f]+)?>','\n'.join(lines)):
        raise Reject('assembly_extract','target references split function')
    return f'<{name}>:\n'+'\n'.join(lines)


def object_asm_extract(work,args,name):
    """Disassemble the exact ELF STT_FUNC range; attach relocation annotations.
    Relocation offsets are section-relative. Do not interpret placeholder calls
    as genuine calls to a neighboring local instruction.
    """
    obj='assembly.o'
    symtab=checked([args.objdump,'-t',obj],work,args.compile_timeout,'assembly_symbols',True)
    if 'file format elf64-x86-64' not in symtab:
        raise Reject('assembly_symbols','expected x86-64 ELF relocatable object')
    sym_re=re.compile(r'^\s*([0-9a-fA-F]+)\s+.*?\bF\s+(\S+)\s+([0-9a-fA-F]+)\s+(\S+)\s*$')
    matches=[]
    for line in symtab.splitlines():
        m=sym_re.match(line)
        if m and m[4]==name and m[2] not in ('*UND*','*ABS*'):
            matches.append((int(m[1],16),m[2],int(m[3],16)))
    if len(matches)!=1 or matches[0][2]<=0:
        raise Reject('assembly_extract',f'expected one nonempty ELF function symbol {name!r}: {matches}')
    start,section,size=matches[0]; end=start+size
    raw=checked([args.objdump,'-dr','-z','-M','att','--no-show-raw-insn','-j',section,
                 f'--start-address=0x{start:x}',f'--stop-address=0x{end:x}',obj],work,args.compile_timeout,'objdump',True)
    rx=re.compile(r'^\s*([0-9a-fA-F]+):\s*(.+?)\s*$')
    instructions=[]; relocs=[]
    for line in raw.splitlines():
        m=rx.match(line)
        if not m: continue
        addr=int(m[1],16); content=m[2]
        if not start<=addr<end: continue
        if content.startswith('R_'):
            fields=content.split(None,1)
            if len(fields)!=2: raise Reject('assembly_relocation','malformed relocation: '+content)
            relocs.append(dict(offset=addr-start,type=fields[0],expression=fields[1]))
        elif content!='...':
            instructions.append((addr,content))
    if not instructions or instructions[0][0]!=start or any(a[0]>=b[0] for a,b in zip(instructions,instructions[1:])):
        raise Reject('assembly_extract','missing or unordered object function instructions')
    lines=[]; attached=[]
    for i,(addr,inst) in enumerate(instructions):
        stop=instructions[i+1][0] if i+1<len(instructions) else end
        rs=[r for r in relocs if addr<=start+r['offset']<stop]
        # Preserve original instruction operands but remove misleading symbolic
        # annotations at relocation sites. The exact relocation is explicit.
        if rs:
            inst=re.sub(r'\s+#.*$','',inst)
            inst=re.sub(r'\s+<[^>]+>','',inst)
        else:
            inst=re.sub(r'\s+#\s+[0-9a-fA-Fx]+\s+<[^>]+>\s*$','',inst)
        parts=inst.split(None,1)
        formatted=f'{parts[0]:<6} {parts[1]}' if len(parts)==2 else parts[0]
        if rs:
            formatted+=' # reloc '+ '; '.join(r['type']+' '+r['expression'] for r in rs)
            attached.extend(dict(r,instruction_offset=addr-start) for r in rs)
        lines.append(formatted)
    if len(attached)!=len(relocs): raise Reject('assembly_relocation','unassigned relocation')
    if re.search(r'<'+re.escape(name)+r'\.(?:cold|part|isra|constprop|llvm|clone)(?:[.\w]*)(?:\+0x[0-9a-f]+)?>','\n'.join(lines)):
        raise Reject('assembly_extract','target references split function')
    return f'<{name}>:\n'+'\n'.join(lines), attached


def build_assembly(work,args,name,opt,mode):
    if mode=='linked':
        checked([args.cc,*cflags(opt,args),'assembly.c','-o','assembly.elf','-lm',*args.ldflag],work,args.compile_timeout,'assembly_link')
        asm=linked_asm_extract(work,args,name)
        return asm,dict(assembly_mode='linked',assembly_relocations=[])
    checked([args.cc,*cflags(opt,args),'-c','assembly.c','-o','assembly.o'],work,args.compile_timeout,'assembly_object_compile')
    asm,relocs=object_asm_extract(work,args,name)
    return asm,dict(assembly_mode='object',assembly_relocations=relocs)



def retry_inline_emission(error,name,mode):
    """Only retry if the target itself was undefined or had no emitted body."""
    if mode=='linked' and error.stage=='assembly_link':
        try:
            msg=json.loads(str(error)).get('stderr','')
        except (ValueError,AttributeError):
            return False
        return bool(re.search(r"undefined reference to [`'\"]"+re.escape(name)+r"['`\"]",msg))
    return (mode=='object' and error.stage=='assembly_extract' and
            str(error)==f'expected one nonempty ELF function symbol {name!r}: []')


def build_assembly_with_emission_retry(work,args,name,opt,mode,code,attempts):
    """Preserve original emission by default; supplement declaration on failure.
    ISO C inline definitions need an external definition for address-taking.
    Never modify the original reference source or the functional test harness.
    """
    path=work/'assembly.c'
    path.write_text(code,encoding='utf-8')
    try:
        return build_assembly(work,args,name,opt,mode)
    except Reject as e:
        if not retry_inline_emission(e,name,mode): raise
        attempts.append(dict(mode=mode,ok=False,stage=e.stage,error=str(e),emission='original'))
    path.write_text(code+f'\nextern __typeof__({name}) {name};\n',encoding='utf-8')
    try:
        asm,meta=build_assembly(work,args,name,opt,mode)
        meta['assembly_emission']='extern_redeclaration'
        return asm,meta
    finally:
        path.write_text(code,encoding='utf-8')


def protocol_fingerprint(sample):
    return sha({k:sample.get(k) for k in ('test_protocol','dependencies','tests','wrapper','iospec')})


def cached_test(old,opt,result,sample,args):
    if not getattr(args,'reuse_passed_tests',False) or not old: return None
    if old.get('source_sha256')!=result['source_sha256'] or old.get('tests_sha256')!=result['tests_sha256']:
        return None
    if old.get('protocol_sha256')!=result['protocol_sha256']:
        # V4 omitted the wrapper fingerprint. Explicit opt-in permits reuse only
        # when input corpus, metadata and settings are unchanged (checked in main).
        if old.get('protocol_sha256') or not args.trust_v4_test_cache: return None
    configs=[d for d in old.get('configurations',[]) if d.get('optimization')==opt]
    if len(configs)!=1: return None
    d=configs[0]
    if not all(d.get(k) is True for k in ('native_compile_pass','test_compile_pass','execution_pass')): return None
    n=len(sample['tests']); cases=d.get('cases',[])
    if d.get('testcase_count')!=n or d.get('testcases_passed')!=n or len(cases)!=n: return None
    if {c.get('case_id') for c in cases}!=set(range(n)) or not all(c.get('compile_pass') is True and c.get('execution_pass') is True for c in cases): return None
    result=copy.deepcopy(d)
    for k in ('stage','error','assembly_pass','assembly_mode','assembly_relocations','assembly_attempts','assembly_fallback_reason','assembly_emission'):
        result.pop(k,None)
    result['functional_test_reused']=True
    return result


def build_one(row,args,old=None):
    pid=row['problem_id']; records=[]; details=[]
    result=dict(compiler=args.compiler,dataset=row['dataset'],problem_id=pid,origin=row['origin'],language='c',configurations=details)
    try:
        with tempfile.TemporaryDirectory(prefix='clang-c-bench-') as tmp:
            work=Path(tmp); deps,src,name=row['deps'],row['source'],row['name']
            if not src.strip(): raise Reject('missing_source','empty reference source')
            eb=row['dataset']=='exebench'
            if eb:
                if not IDENT.fullmatch(name or '') or name=='main': raise Reject('target_definition','invalid upstream fname')
                patch_wrapper(row['wrapper'])
                tests=check_pairs(row['pairs'])
                # Reuse exact original test protocol; do not convert the wrapper.
                sample=dict(test_protocol='exebench_json',wrapper=row['wrapper'],iospec=row.get('iospec'),tests=tests,dependencies=deps)
                # First original case defines the assembly context. Native compile
                # and wrapper execution still cover ALL dummy groups.
                first_dummy=tests[0]['dummy_funcs'] or ''
                assembly_prefix=deps+'\n'+first_dummy+'\n'
                sample['assembly_dummy_case']=0
                sample['assembly_dummy_sha256']=sha(first_dummy)
                sample['assembly_dummy_context_count']=len({t['dummy_funcs'] or '' for t in tests})
                # Official fname is authoritative; actual ELF symbol must exist.
                # Avoid AST preprocessing rejections for ExeBench entirely.
            else:
                if not row['test'].strip(): raise Reject('missing_test','empty upstream harness')
                tests=[dict(name='upstream_harness',program=row['test'])]
                sample=dict(test_protocol='c_harness',tests=tests,dependencies=deps)
                assembly_prefix=deps+'\n'
                asm_source=assembly_prefix+src+'\n'
                node,_=ast_for(asm_source,len(assembly_prefix.encode()),len((assembly_prefix+src).encode()),name,work,args,asm_hint=row.get('asm_hint',''),test=row.get('test',''),fallback=True)
                name=node['name']
            if name=='main' or not IDENT.fullmatch(name): raise Reject('target_definition','unsupported function name')
            result.update(function_name=name,test_count=len(tests),test_protocol=sample['test_protocol'],source_sha256=sha([deps,src]),tests_sha256=sha(tests),protocol_sha256=protocol_fingerprint(sample))
            anchor='eb_keep_'+sha(pid)[:16]
            annotated=assembly_prefix+src+f'\nstatic __typeof__(&{name}) {anchor} __attribute__((used)) = &{name};\nint main(void) {{ return 0; }}\n'
            # Evaluate original tests independently of how assembly is extracted.
            for opt in args.opts:
                detail=cached_test(old,opt,result,sample,args)
                if detail is None:
                    detail=evaluate_cases(sample,src,opt,work/opt,args)
                    detail['functional_test_reused']=False
                detail['assembly_pass']=False; details.append(detail)
                if not detail['execution_pass'] and not args.full_diagnostics: break
            # Auto mode falls back for the entire FUNCTION, not single variants.
            # Thus a function never mixes linked/object across O0--O3.
            mode=args.assembly_mode
            def assemble_all(actual_mode):
                made=[]
                for detail in details:
                    if not detail['execution_pass']: continue
                    opt=detail['optimization']
                    for k in ('stage','error','assembly_mode','assembly_relocations','assembly_emission'):
                        detail.pop(k,None)
                    detail['assembly_pass']=False
                    try:
                        # No synthetic main needed for ET_REL. Keep the same anchor.
                        code=annotated if actual_mode=='linked' else annotated.rsplit('int main(void) { return 0; }',1)[0]
                        asm,meta=build_assembly_with_emission_retry(work,args,name,opt,actual_mode,code,detail.setdefault('assembly_attempts',[]))
                        detail.update(assembly_pass=True,**meta)
                        detail.setdefault('assembly_attempts',[]).append(dict(mode=actual_mode,ok=True))
                        made.append(dict(sample_id=f'{pid}_{args.compiler}_{opt}',problem_id=pid,compiler=args.compiler,optimization=opt,
                                         architecture='x86_64',language='c',assembly=asm,reference_source=src,function_name=name,
                                         **sample,**test_metadata(sample['test_protocol'],opt,args),**meta,
                                         assembly_profile=args.profile,
                                         assembly_compile_command=[args.cc,*cflags(opt,args),*(['assembly.c','-o','assembly.elf','-lm',*args.ldflag] if actual_mode=='linked' else ['-c','assembly.c','-o','assembly.o'])],
                                         assembly_source_context='v5_1_anchor_empty_main' if actual_mode=='linked' else 'v5_1_anchor_object'))
                    except Reject as e:
                        detail.update(stage=e.stage,error=str(e))
                        detail.setdefault('assembly_attempts',[]).append(dict(mode=actual_mode,ok=False,stage=e.stage,error=str(e)))
                return made
            records=assemble_all('linked' if mode=='auto' else mode)
            if mode=='auto' and any(d['execution_pass'] and not d['assembly_pass'] and d.get('stage')=='assembly_link' for d in details):
                result['assembly_fallback_reason']='linked assembly failed; regenerate all passing optimizations as objects'
                records=assemble_all('object')
            result['retained']=len(records)==len(args.opts) and all(d['assembly_pass'] for d in details)
            if not result['retained']: records=[]
    except Reject as e: result.update(retained=False,stage=e.stage,error=str(e)); records=[]
    except Exception as e: result.update(retained=False,stage='internal_error',error=f'{type(e).__name__}: {e}'); records=[]
    return result,records



def split_attachment_source(code):
    # Only move a contiguous prefix of include directives / blank lines;
    # leave other preprocessor directives, types and helper code untouched.
    lines=code.splitlines(keepends=True); end=0
    for i,line in enumerate(lines):
        if not line.strip() or re.fullmatch(r'\s*#\s*include\s*[<"][^>"\n]+[>"]\s*',line):
            end=i+1
        else: break
    return ''.join(lines[:end]), ''.join(lines[end:])


def attachment_rows(gcc_path,clang_path,offset=0):
    def load(path):
        raw=json.loads(path.read_text(encoding='utf-8')); result={}
        if not isinstance(raw,list): raise ValueError('attachment must be a JSON array')
        for r in raw:
            if not isinstance(r['task_id'],int) or isinstance(r['task_id'],bool): raise ValueError('task_id must be integer')
            key=(r['task_id'],r['type'])
            if key in result or key[1] not in OPTS: raise ValueError(f'invalid or duplicate attachment key {key}')
            if not all(isinstance(r[k],str) and r[k].strip() for k in ('c_func','c_test','input_asm_prompt')): raise ValueError(f'empty attachment field {key}')
            result[key]=r
        return result
    a,b=load(gcc_path),load(clang_path)
    if a.keys()!=b.keys(): raise ValueError('attachment GCC/Clang key sets differ')
    for tid in sorted({k[0] for k in a}):
        if any((tid,opt) not in a for opt in OPTS): raise ValueError(f'missing optimization: {tid}')
        r=a[tid,'O0']; code,test=r['c_func'],r['c_test']
        for d in (a,b):
            for opt in OPTS:
                q=d[tid,opt]
                if (q['c_func'],q['c_test'])!=(code,test): raise ValueError(f'source/test differs: {tid}/{opt}')
        labels={re.match(r'^\s*<([A-Za-z_]\w*)>:',d[tid,opt]['input_asm_prompt']) .group(1)
                for d in (a,b) for opt in OPTS if re.match(r'^\s*<([A-Za-z_]\w*)>:',d[tid,opt]['input_asm_prompt'])}
        if len(labels)!=1: raise ValueError(f'ambiguous target label {tid}: {labels}')
        deps,src=split_attachment_source(code)
        yield dict(dataset='humaneval',problem_id=f'humaneval_{tid+offset}',source=src,deps=deps,name=next(iter(labels)),test=test,
                   asm_hint=b[tid,'O0']['input_asm_prompt'],origin={'task_id':tid,'id_offset':offset,'gcc_json':str(gcc_path),'clang_json':str(clang_path)})


def get_rows(ds,args):
    if ds=='humaneval' and args.humaneval_gcc_json:
        return attachment_rows(args.humaneval_gcc_json,args.humaneval_clang_json,args.humaneval_id_offset)
    return load_rows(ds,args)


def all_pass(result,records,compiler):
    if not result.get('retained') or len(records)!=4: return False
    conf=result.get('configurations',[])
    return (len(conf)==4 and {d['optimization'] for d in conf}==set(OPTS)
            and all(all(d.get(k) is True for k in ('native_compile_pass','test_compile_pass','execution_pass','assembly_pass')) for d in conf)
            and {(r['compiler'],r['optimization']) for r in records}=={(compiler,o) for o in OPTS})


def build_pair(row,args_by_compiler):
    results={}; records={}
    for cc,args in args_by_compiler.items():
        results[cc],records[cc]=build_one(row,args)
    passes={cc:all_pass(results[cc],records[cc],cc) for cc in results}
    error=None
    if all(passes.values()):
        fingerprints={(r.get('source_sha256'),r.get('protocol_sha256'),r.get('function_name')) for r in results.values()}
        if len(fingerprints)!=1: error='cross_compiler_source_or_target_mismatch'
        # For auto, enforce a single assembly origin for all eight variants.
        if not error and len({r['assembly_mode'] for rr in records.values() for r in rr})!=1:
            for cc,args in args_by_compiler.items():
                if any(r['assembly_mode']!='object' for r in records[cc]):
                    newargs=copy.copy(args); newargs.assembly_mode='object'; newargs.reuse_passed_tests=True
                    results[cc],records[cc]=build_one(row,newargs,results[cc])
            passes={cc:all_pass(results[cc],records[cc],cc) for cc in results}
            if all(passes.values()) and len({r['assembly_mode'] for rr in records.values() for r in rr})!=1: error='mixed_assembly_modes'
    retained=all(passes.values()) and error is None
    merged=[r for cc in ('gcc','clang') for r in records[cc]] if retained else []
    info=dict(dataset=row['dataset'],problem_id=row['problem_id'],language='c',origin=row['origin'],retained=retained,compiler_pass=passes,compilers=results)
    if error: info['stage']=error
    if not retained: info['failure_reasons']={cc:results[cc].get('stage') or next((d.get('stage','unknown') for d in results[cc]['configurations'] if not d.get('assembly_pass')),'unknown') for cc in results if not passes[cc]}
    return info,merged


def main():
    import itertools
    from tqdm import tqdm
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--subset',choices=('all',*DATASETS),default='all')
    p.add_argument('--raw',type=Path,default=Path('data/raw')); p.add_argument('--archive',type=Path)
    p.add_argument('--diagnostics-json',type=Path)
    p.add_argument('--humaneval-gcc-json',type=Path); p.add_argument('--humaneval-clang-json',type=Path)
    p.add_argument('--humaneval-id-offset',type=int,default=0,help='Only if upstream task_id to problem_id offset is independently verified')
    p.add_argument('--gcc',default='gcc-11'); p.add_argument('--clang',default='clang-14'); p.add_argument('--objdump',default='objdump')
    p.add_argument('--harness-cxx',default='g++-11'); p.add_argument('--harness-opt',choices=('match',*OPTS),default='match')
    p.add_argument('--exebench-include',type=Path,default=Path('third_party/exebench/exebench'))
    p.add_argument('--profile',choices=('attachment','v5.1','uniform'),default='attachment',help='attachment approximates observed GCC CET/SSP and Clang absence; v5.1 retains default flags; uniform disables both for both compilers')
    p.add_argument('--assembly-mode',choices=('linked','object','auto'),default='linked')
    p.add_argument('--opt',choices=('all',),default='all',help='strict intersection always O0--O3')
    p.add_argument('--jobs',type=int,default=32); p.add_argument('--limit',type=int,default=0)
    p.add_argument('--compile-timeout',type=float,default=120); p.add_argument('--run-timeout',type=float,default=10)
    p.add_argument('--repeats',type=int,default=1); p.add_argument('--rel-tol',type=float,default=1e-9); p.add_argument('--abs-tol',type=float,default=0.0)
    for flag in ('cflag','gcc-cflag','clang-cflag','cxxflag','ldflag'):
        p.add_argument('--'+flag,action='append',default=[],help='additional trusted flags; use --'+flag+'=VALUE')
    p.add_argument('--full-diagnostics',action='store_true',help='try remaining optimization levels after any failure')
    p.add_argument('--out-dir',type=Path,default=Path('data/import/gcc_clang_c_validated_v5_1'))
    p.add_argument('--emit-combined',action='store_true',help='also export per-dataset dual-compiler and all-dataset JSONL files')
    p.add_argument('--allow-native-execution',action='store_true')
    args=p.parse_args()
    if not args.allow_native_execution: p.error('Run in an isolated disposable environment; explicitly pass --allow-native-execution')
    if min(args.jobs,args.repeats)<1 or args.limit<0 or min(args.compile_timeout,args.run_timeout)<=0 or not all(math.isfinite(x) and x>=0 for x in (args.rel_tol,args.abs_tol)): p.error('invalid limits/tolerances')
    if bool(args.humaneval_gcc_json)!=bool(args.humaneval_clang_json): p.error('provide both HumanEval attachments or neither')
    if args.humaneval_id_offset and not args.humaneval_gcc_json: p.error('ID offset only applies to attachment mode')
    if args.diagnostics_json and args.subset!='exebench': p.error('--diagnostics-json requires --subset exebench')
    args.raw=args.raw.resolve(); args.archive=(args.archive or args.raw/'jordiae-exebench-v1.01'/'test_real.tar.gz').resolve()
    args.exebench_include=args.exebench_include.resolve(); args.opts=OPTS; args.reuse_passed_tests=False; args.trust_v4_test_cache=False
    selected=DATASETS if args.subset=='all' else (args.subset,)
    def resolve(key):
        v=shutil.which(getattr(args,key))
        if not v: p.error('missing tool: '+getattr(args,key))
        setattr(args,key,str(Path(v).absolute()))
        return subprocess.check_output([v,'--version'],text=True).splitlines()[0]
    versions={key:resolve(key) for key in ('gcc','clang','objdump')}
    # Query the executable, not its filename (gcc-11 may actually be 11.5.0).
    compiler_versions={}
    for cc in ('gcc','clang'):
        flags=['-dumpfullversion','-dumpversion'] if cc=='gcc' else ['-dumpversion']
        try:
            number=subprocess.check_output([getattr(args,cc),*flags],text=True).strip()
        except (OSError,subprocess.CalledProcessError) as e:
            p.error(f'{cc}: cannot query compiler version: {e}')
        if not re.fullmatch(r'[0-9]+(?:\.[0-9]+){1,3}',number):
            p.error(f'{cc}: unexpected numeric compiler version: {number!r}')
        compiler_versions[cc]=number
    pair_tag=f"gcc_{compiler_versions['gcc']}_clang_{compiler_versions['clang']}"
    print('Compiler versions: '+', '.join(f'{cc}={v}' for cc,v in compiler_versions.items()),flush=True)

    for cc in ('gcc','clang'):
        triple=subprocess.check_output([getattr(args,cc),'-dumpmachine'],text=True).strip()
        if not triple.startswith('x86_64') or 'linux' not in triple: p.error(f'{cc}: expected x86-64 Linux toolchain: {triple}')
    args.harness_cxx_version=None
    if 'exebench' in selected:
        args.harness_cxx_version=resolve('harness_cxx')
        if not args.diagnostics_json and not args.archive.is_file(): p.error('missing archive '+str(args.archive))
        with tempfile.TemporaryDirectory() as t:
            d=Path(t); (d/'probe.cpp').write_text('#include <nlohmann/json.hpp>\n#include <clib/synthesizer.h>\nint main(){return 0;}\n')
            probe=run([args.harness_cxx,'-std=gnu++17',*args.cxxflag,'-I',str(args.exebench_include),'-fsyntax-only','probe.cpp'],d,args.compile_timeout)
            if not probe['ok']: p.error('ExeBench header preflight failed: '+probe['stderr'])
    profiles={'attachment':{'gcc':['-fPIE','-fcf-protection=branch','-fstack-protector-strong'],'clang':['-fPIE','-fcf-protection=none','-fno-stack-protector']},
              'uniform':{cc:['-fPIE','-fcf-protection=none','-fno-stack-protector'] for cc in ('gcc','clang')},
              'v5.1':{cc:[] for cc in ('gcc','clang')}}
    ccargs={}
    for cc in ('gcc','clang'):
        a=copy.copy(args); a.compiler=cc; a.cc=getattr(args,cc); a.cc_version=versions[cc]
        a.cflag=[*profiles[args.profile][cc],*args.cflag,*getattr(args,cc+'_cflag')]
        a.ldflag=(['-pie'] if args.profile!='v5.1' else [])+args.ldflag
        # AST is a name resolver only, never the GCC code-generation frontend.
        a.ast_cflag=[*profiles[args.profile]['clang'],*args.cflag,*args.clang_cflag]
        ccargs[cc]=a
    args.out_dir.mkdir(parents=True,exist_ok=True)
    config=dict(vars(args)); config.update(versions=versions,compiler_versions=compiler_versions,actual_flags={cc:{'native':a.cflag,'link':a.ldflag,'ast':a.ast_cflag} for cc,a in ccargs.items()},selection='both compilers × O0--O3 native C compile, original tests, assembly extraction; ExeBench mixed C++ tests are independent')
    def save_json(path,value):
        tmp=path.with_suffix(path.suffix+'.tmp'); tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str)+'\n',encoding='utf-8'); tmp.replace(path)
    save_json(args.out_dir/f'config_{args.subset}.json',config)
    summaries={}
    for ds in selected:
        rows=list(itertools.islice(get_rows(ds,args),args.limit or None))
        if not rows: p.error('no C functions found for '+ds)
        if len({r['problem_id'] for r in rows})!=len(rows): p.error('duplicate problem IDs')
        paths={cc:args.out_dir/f'{ds}_{cc}_{compiler_versions[cc]}.jsonl' for cc in ('gcc','clang')}
        if args.emit_combined:
            paths['both']=args.out_dir/f'{ds}_{pair_tag}.jsonl'
        paths.update({k:args.out_dir/f'{ds}_{k}.jsonl' for k in ('validation','excluded')})
        keys=tuple(paths)
        tmp={k:v.with_suffix('.jsonl.tmp') for k,v in paths.items()}
        stats=collections.Counter(total_functions=len(rows)); reasons=collections.Counter(); by=collections.defaultdict(collections.Counter); modes=collections.Counter()
        from contextlib import ExitStack
        with ExitStack() as stack,cf.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            f={k:stack.enter_context(v.open('w',encoding='utf-8')) for k,v in tmp.items()}
            for result,records in tqdm(pool.map(lambda r:build_pair(r,ccargs),rows),total=len(rows),desc=ds,unit='func'):
                f['validation'].write(dump(result)+'\n')
                for cc,rr in result['compilers'].items():
                    stats[cc+'_individually_valid']+=int(result['compiler_pass'][cc])
                    for d in rr['configurations']:
                        c=by[cc+'_'+d['optimization']]; c['attempted']+=1
                        for key in ('native_compile_pass','test_compile_pass','execution_pass','assembly_pass'): c[key]+=int(d.get(key,False))
                        if not d.get('assembly_pass'): c['failed:'+d.get('stage','unknown')]+=1
                if not records:
                    stats['excluded_functions']+=1; f['excluded'].write(dump(result)+'\n')
                    if result.get('stage'): reasons[result['stage']]+=1
                    for cc,reason in result.get('failure_reasons',{}).items(): reasons[cc+':'+reason]+=1
                    continue
                if len(records)!=8 or len({r['sample_id'] for r in records})!=8: raise RuntimeError('eight-variant invariant failed')
                stats['retained_functions']+=1; stats['exported_variants']+=8; modes[records[0]['assembly_mode']]+=1
                for r in records:
                    line=dump(r)+'\n'; f[r['compiler']].write(line)
                    if args.emit_combined: f['both'].write(line)
        for k in keys: tmp[k].replace(paths[k])
        summaries[ds]={**stats,'retained_functions':stats['retained_functions'],'excluded_functions':stats['excluded_functions'],'exported_variants':stats['exported_variants'],'reasons':dict(reasons),'by_compiler_optimization':{k:dict(v) for k,v in by.items()},'assembly_modes_functions':dict(modes),'outputs':{k:str(v) for k,v in paths.items()}}
        save_json(args.out_dir/f'{ds}_summary.json',summaries[ds]); print(ds,json.dumps(summaries[ds],ensure_ascii=False))
    save_json(args.out_dir/f'summary_{args.subset}.json',summaries)
    if args.subset=='all' and args.emit_combined:
        for cc in ('gcc','clang','both'):
            tag=pair_tag if cc=='both' else f'{cc}_{compiler_versions[cc]}'
            out=args.out_dir/f'all_{tag}.jsonl'; temp=out.with_suffix('.jsonl.tmp')
            with temp.open('wb') as dst:
                for ds in selected:
                    with Path(summaries[ds]['outputs'][cc]).open('rb') as src: shutil.copyfileobj(src,dst)
            temp.replace(out)


if __name__=='__main__': main()
