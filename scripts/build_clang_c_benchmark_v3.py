#!/usr/bin/env python3
"""Build a strict C-only, Clang-validated, assembly-backed benchmark.

Every exported problem has passed every test at every requested optimization.
ExeBench adaptation verifies real_iospec and the observed generated wrapper grammar.
Supports scalars, strings, flat arrays and corresponding returns. Other layouts
are rejected rather than guessed. It is not the entire official wrapper protocol.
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
        if set(v)=={'var','value'} and isinstance(v['var'],list) and isinstance(v['value'],list):
            if len(v['var']) != len(v['value']):
                raise Reject('unsupported_io','flattened IO lengths differ')
            return io_map([{'var':k,'value':x} for k,x in zip(v['var'],v['value'])])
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


# Official ExeBench generated-wrapper grammar, observed in real diagnostics.
# Reject anything outside the verified subset; no named-key fallback.
def eb_require(ok, msg, stage='unsupported_wrapper'):
    if not ok: raise Reject(stage, msg)

EB_SCALARS = {'int8':'signed char','uint8':'unsigned char','int16':'short','uint16':'unsigned short',
              'int32':'int','uint32':'unsigned int','int64':'long','uint64':'unsigned long',
              'float32':'float','float64':'double','bool':'_Bool'}

def eb_type(spec):
    if spec == 'string': return ('string','char',None)
    if spec in EB_SCALARS: return ('scalar',EB_SCALARS[spec],None)
    m=re.fullmatch(r'array\((\w+)#(\d+)\)',str(spec))
    if m and m[1] in EB_SCALARS and 0<int(m[2])<=100000:
        return ('array',EB_SCALARS[m[1]],int(m[2]))
    raise Reject('unsupported_type',repr(spec))

def eb_norm_type(t):
    t=base_type(t).replace('bool','_Bool') if t.strip()=='bool' else base_type(t)
    return {'signed':'int','signed int':'int','short int':'short','signed short':'short','signed short int':'short','unsigned short int':'unsigned short','long int':'long','signed long':'long','signed long int':'long','unsigned long int':'unsigned long','unsigned':'unsigned int','long long int':'long long','unsigned long long int':'unsigned long long'}.get(t,t)

def eb_match_type(t, spec):
    kind,base,_=spec
    t=eb_norm_type(t)
    if kind!='scalar':
        if not t.endswith('*'): return False
        t=eb_norm_type(t[:-1])
    # Wrapper uses char for int8; default x86-64 char is signed.
    return t==base or (base=='signed char' and t=='char') or (base=='long' and t=='long long') or (base=='unsigned long' and t=='unsigned long long')

def eb_contract(row,node):
    s=row.get('iospec'); w=row['wrapper']; name=node['name']
    eb_require(isinstance(s,dict),'missing real_iospec')
    eb_require(not s.get('globals') and not s.get('classmap') and not s.get('needs_cast'),'globals/classes/casts not supported')
    eb_require(not s.get('execcmd'),'custom execution command not supported')
    args=s.get('funargs'); ins=s.get('livein'); outs=s.get('liveout'); rets=s.get('returnvarname'); tm=s.get('typemap')
    eb_require(all(isinstance(x,list) and all(isinstance(k,str) and IDENT.fullmatch(k) for k in x) and len(x)==len(set(x)) for x in [args,ins,outs,rets]) and isinstance(tm,dict),'invalid IO specification')
    eb_require(s.get('funname')==name and set(args)==set(ins) and len(rets)<=1 and not set(rets)&set(args) and set(outs)<=set(args),'unsupported function/IO mapping')
    params=[p for p in node.get('inner',[]) if p.get('kind')=='ParmVarDecl']
    eb_require(len(params)==len(args) and not node.get('variadic') and name!='main','unsupported parameter count or variadic target')
    keys=args+rets; types={k:eb_type(tm.get(k)) for k in keys}
    # Exact body templates, with arbitrary generated temporary names and whitespace.
    # Only accept the observed input loop, direct scalar conversion, strdup, and
    # output serialization loop. No guessing from matching parameter names.
    main=re.search(r'\bint\s+main\s*\([^{}]*\)\s*\{(.*)\}\s*$',w,re.S)
    out=re.search(r'\bvoid\s+write_output\s*\(([^{}]*)\)\s*\{(.*?)\}\s*int\s+main\s*\(',w,re.S)
    eb_require(main and out,'missing generated main/write_output')
    def compact(x): return re.sub(r'\s+','',x)
    # Parse declaration types before stripping whitespace.
    declared={}
    for d in out[1].split(',') if out[1].strip() else []:
        m=re.fullmatch(r'\s*(.+?)([A-Za-z_]\w*)\s*',d)
        eb_require(m and m[2] in types and m[2] not in declared,'unsupported write_output signature')
        declared[m[2]]=m[1].strip()
    eb_require(list(declared)==keys,'write_output argument order differs')
    eb_require(all(eb_match_type(declared[k],types[k]) for k in keys),'wrapper type differs from real_iospec','unsupported_type')
    body=compact(main[1]); prefix='char*inpname=argv[1];output_file=argv[2];std::ifstreamifs(inpname);jsoninput_json=json::parse(ifs);'
    eb_require(body.startswith(prefix),'unrecognized main setup'); body=body[len(prefix):]
    # Input order may differ from function argument order; use livein order or detect key.
    pending=set(ins)
    while pending:
        matched=False
        for k in sorted(pending):
            kind,base,n=types[k]; typ=compact(declared[k]); key=json.dumps(k); q=re.escape(key); v=re.escape(k)
            if kind=='string': pat=re.escape(typ+k+'=strdup(input_json['+key+'].get<std::string>().c_str());')
            elif kind=='scalar':
                pat=re.escape(typ+k+'=input_json['+key+']')+r'(?:\.get<'+re.escape(typ)+r'>\(\))?;'
            else:
                et=compact(base_type(declared[k][:-1]))
                pat=(r'std::vector<'+re.escape(et)+r'>(\w+);for\(auto&(\w+):input_json\['+q+r'\]\)\{'+re.escape(et)+r'(\w+)=\2;\1\.push_back\(\3\);\}'+re.escape(typ+k)+r'=&\1\[0\];')
            m=re.match(pat,body)
            if m:
                body=body[m.end():]; pending.remove(k); matched=True; break
        eb_require(matched,'unrecognized input initialization near '+body[:160])
    call='clock_tbegin=clock();'+((compact(declared[rets[0]])+rets[0]+'=') if rets else '')+name+'('+','.join(args)+');'
    tail='clock_tend=clock();std::cout<<"Time:"<<(double)(end-begin)/CLOCKS_PER_SEC<<std::endl;std::cout<<"AccTime:"<<(double)AcceleratorTotalNanos/CLOCKS_PER_SEC<<std::endl;write_output('+','.join(keys)+');'
    eb_require(body==call+tail,'target call or main tail differs from verified template')
    # Every output (including unchanged pointer arrays) must be observed exactly.
    output=compact(out[2]); prefix='jsonoutput_json;'; suffix='std::ofstreamout_str(output_file);out_str<<std::setw(4)<<output_json<<std::endl;'
    eb_require(output.startswith(prefix) and output.endswith(suffix),'unrecognized output setup')
    output=output[len(prefix):-len(suffix)]; pending=set(outs+rets)
    while pending:
        matched=False
        for k in sorted(pending):
            kind,base,n=types[k]; key=json.dumps(k); v=re.escape(k)
            if kind=='array':
                et=compact(base_type(declared[k][:-1]))
                pat=(r'std::vector<json>(\w+);for\(unsignedint(\w+)=0;\2<'+str(n)+r';\2\+\+\)\{'+re.escape(et)+r'(\w+)='+v+r'\[\2\];\1\.push_back\(\3\);\}'+re.escape('output_json['+key+']')+r'=\1;')
            else: pat=re.escape('output_json['+key+']='+k+';')
            m=re.match(pat,output)
            if m: output=output[m.end():]; pending.remove(k); matched=True; break
        eb_require(matched,'unrecognized output serialization near '+output[:160])
    eb_require(not output,'extra output logic')
    eb_require(bool(outs or rets),'no observable output','unsupported_io')
    # Preserve original C parameter types, reject pointer/scalar disagreement.
    ctypes=[]
    for p,k in zip(params,args):
        t=base_type(p['type'].get('desugaredQualType',p['type']['qualType']))
        eb_require(bool(re.fullmatch(r'[A-Za-z_]\w*(?:\s+[A-Za-z_]\w*)*(?:\s*\*)?',t)),f'complex parameter type {t}','unsupported_type')
        eb_require(t.endswith('*')==(types[k][0]!='scalar'),f'pointer/scalar mismatch {k}: {t} vs {tm[k]}','unsupported_type')
        ctypes.append(t)
    return args,outs,rets,types,declared,ctypes

def eb_bytes(s):
    eb_require(isinstance(s,str) and '\0' not in s,'non-string or embedded NUL','unsupported_value')
    return s.encode('utf-8')

def eb_string_literal(b):
    return '"'+''.join('\\%03o'%v for v in b)+'"'

def eb_number(v,t):
    # The official JSON library converts numeric values into the declared
    # storage type. Unsigned narrowing is defined in C; signed narrowing is
    # not assumed unless value is in range.
    if t.startswith('unsigned') and type(v) is int:
        bits=8 if 'char' in t else 16 if 'short' in t else 64 if 'long' in t else 32
        v=v%(1<<bits)
    return literal(v,t)

def eb_program(node, pair, contract, args, i, dummy):
    names,outs,rets,types,declared,ctypes=contract
    inputs,outputs=io_map(pair['input']),io_map(pair['output'])
    eb_require(set(inputs)==set(names) and set(outputs)==set(outs+rets),'case keys differ from IO spec','unsupported_io')
    lines=[]; checks=[]; locals={}
    for j,(k,t) in enumerate(zip(names,ctypes)):
        kind,base,n=types[k]; storage=eb_norm_type(declared[k]); local=f'eb_arg_{j}'; locals[k]=local
        v=inputs[k]; bt=eb_norm_type(storage[:-1]) if kind!='scalar' else storage
        # Exact underlying type compatibility rather than casting an incompatible pointer.
        actual=base_type(t[:-1]) if kind!='scalar' else t
        lines.append(f'_Static_assert(__builtin_types_compatible_p({actual}, {bt}), "ExeBench argument type mismatch");')
        if kind=='string':
            b=eb_bytes(v); q=eb_string_literal(b)
            lines.extend([f'char *{local} = malloc({len(b)+1});',f'if (!{local}) return 1;',f'memcpy({local}, {q}, {len(b)+1});'])
        elif kind=='array':
            eb_require(isinstance(v,list) and len(v)==n,f'{k}: input length does not equal {n}','unsupported_io')
            vals=', '.join(eb_number(x,bt) for x in v)
            lines.extend([f'{bt} *{local} = malloc(sizeof(*{local}) * {n});',f'if (!{local}) return 1;',f'const {bt} eb_init_{j}[{n}] = {{{vals}}};',f'memcpy({local}, eb_init_{j}, sizeof(eb_init_{j}));'])
        else:
            lines.append(f'{bt} {local} = ({bt})({eb_number(v,bt)});')
    invocation=node['name']+'('+', '.join(locals[k] for k in names)+')'
    if rets:
        k=rets[0]; locals[k]='eb_result'; kind,base,n=types[k]; wt=eb_norm_type(declared[k]); bt=eb_norm_type(wt[:-1]) if kind!='scalar' else wt
        lines.append(f'__auto_type eb_result = {invocation};')
        expr='__typeof__(*eb_result)' if kind!='scalar' else '__typeof__(eb_result)'
        lines.append(f'_Static_assert(__builtin_types_compatible_p({expr}, {bt}), "ExeBench return type mismatch");')
    else: lines.append(invocation+';')
    for k in outs+rets:
        kind,base,n=types[k]; expr=locals[k]; v=outputs[k]; wt=eb_norm_type(declared[k]); bt=eb_norm_type(wt[:-1]) if kind!='scalar' else wt
        if kind=='string':
            b=eb_bytes(v); q=eb_string_literal(b)
            checks.append(f'if (!{expr} || strncmp({expr}, {q}, {len(b)+1}) != 0) return 2;')
        elif kind=='array':
            eb_require(isinstance(v,list) and len(v)==n,f'{k}: output length does not equal {n}','unsupported_io')
            checks.append(f'if (!{expr}) return 2;')
            checks.extend(assert_line(f'{expr}[{j}]',x,bt,args,2) for j,x in enumerate(v))
        else: checks.append(assert_line(expr,v,bt,args,2))
    program=(dummy+'\n#include <stdlib.h>\n#include <math.h>\n#include <string.h>\n#include <stdbool.h>\n'
             'static int eb_checked;\nstatic void eb_exit_guard(void) { if (!eb_checked) abort(); }\n'
             'int main(void) {\n  if (atexit(eb_exit_guard) != 0) return 1;\n  '+'\n  '.join(lines+checks)+'\n  eb_checked = 1;\n  return 0;\n}\n')
    return {'name':f'exebench_case_{i:04d}','program':program}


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
    contract = eb_contract(row,node)
    tests = [eb_program(node,p,contract,args,i,'' if common else dummies[i]) for i,p in enumerate(pairs)]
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
                            checked([args.clang,*cflags(opt,args),*(['-Werror=int-conversion','-Werror=incompatible-pointer-types'] if row['dataset']=='exebench' else []),'test.c','-o','test.bin','-lm',*args.ldflag],work,args.compile_timeout,'test_compile')
                            case['compile_pass']=True
                            for rep in range(args.repeats):
                                checked(['./test.bin'],work,args.run_timeout,'test_execute')
                            if row['dataset']=='exebench' and getattr(args,'sanitize_exebench',False):
                                checked([args.clang,*cflags(opt,args),'-Werror=int-conversion','-Werror=incompatible-pointer-types','-fsanitize=address,undefined','-fno-sanitize-recover=all','test.c','-o','test_san.bin','-lm',*args.ldflag],work,args.compile_timeout,'sanitizer_compile')
                                env={**os.environ,'ASAN_OPTIONS':'detect_leaks=0:halt_on_error=1','UBSAN_OPTIONS':'halt_on_error=1'}
                                checked(['./test_san.bin'],work,args.run_timeout,'sanitizer_execute',env=env)
                                case['sanitizer_pass']=True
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
    p.add_argument('--diagnostics-json',type=Path,help='Use collected ExeBench representative raw records instead of the archive; diagnostic subset only')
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
    p.add_argument('--wrapper-policy',choices=('strict',),default='strict',help='Verify official IO specification and generated wrapper template')
    p.add_argument('--sanitize-exebench',action='store_true',help='Additionally require ASan/UBSan execution for every ExeBench case; no effect on exported assembly')
    p.add_argument('--full-diagnostics',action='store_true',help='Continue with other optimization levels on failures')
    p.add_argument('--out-dir',type=Path,default=Path('data/import/clang_c_validated_v3'))
    p.add_argument('--allow-native-execution',action='store_true')
    args=p.parse_args()
    if args.diagnostics_json and args.subset!='exebench': p.error('--diagnostics-json requires --subset exebench')
    if not args.allow_native_execution: p.error('Run in an isolated disposable environment, then explicitly pass --allow-native-execution')
    if min(args.jobs,args.repeats)<1 or args.limit<0 or min(args.compile_timeout,args.run_timeout)<=0 or not all(math.isfinite(x) and x>=0 for x in (args.rel_tol,args.abs_tol)): p.error('invalid limits/tolerances')
    args.opts=OPTS if args.opt=='all' else (args.opt,)
    if args.diagnostics_json and args.out_dir==Path('data/import/clang_c_validated_v3'):
        args.out_dir=Path('data/validation/exebench_v3_diagnostics')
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
    config['target']=target; config['protocol']='pure_c_verified_iospec_wrapper_v3'; config['assembly_build']='linked ELF with used function-pointer anchor in private source copy, empty main; first dummy context if varied'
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
