#!/usr/bin/env python3
"""Summarize failures from v1 or v2 validation JSONL (no native execution)."""
import argparse
import collections
import json
from pathlib import Path
import re


def error_category(message):
    rules = [
        ('undefined_reference', r'undefined reference|unresolved external'),
        ('multiple_definition', r'multiple definition|duplicate symbol'),
        ('missing_header', r'file not found|no such file or directory'),
        ('pointer_conversion', r'void\s*\*|invalid conversion|incompatible pointer|cannot initialize.*(?:pointer|type)|assigning to.*from incompatible'),
        ('undeclared_identifier', r'undeclared|not declared|implicit declaration'),
        ('type_conflict', r'conflicting types|conflicting declaration|redefinition|incomplete type|unknown type'),
        ('syntax_or_cpp_compatibility', r'expected |designat|restrict|_Bool|narrowing|not allowed|forbids'),
        ('unsupported_interface', r'AST source location|global requires|explicit interface|overlapping interface|macro-generated|initializer AST|unsized global'),
    ]
    for name, pattern in rules:
        if re.search(pattern, message, re.I): return name
    return 'other'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('input', type=Path, help='results.jsonl or failures.jsonl')
    p.add_argument('--subset', choices=('all','humaneval','mbpp','exebench'), default='all')
    p.add_argument('--compiler', choices=('all','gcc','clang'), default='all')
    p.add_argument('--opt', choices=('all','O0','O1','O2','O3'), default='O0')
    p.add_argument('--out', type=Path, default=Path('failure_analysis.json'))
    args=p.parse_args()
    stats=collections.defaultdict(collections.Counter)
    examples=collections.defaultdict(list)
    with args.input.open() as f:
        for line in f:
            if not line.strip(): continue
            r=json.loads(line)
            if r.get('language') != 'c': continue
            if any(v!='all' and r.get(k)!=v for k,v in [('dataset',args.subset),('compiler',args.compiler),('optimization',args.opt)]): continue
            key=(r['dataset'],r['compiler'],r['optimization'])
            c=stats[key];c['records_read']+=1
            for k in ('native_compile_pass','test_compile_pass','execution_pass','oracle_validated'):
                c[k+'_failed']+=int(not r.get(k,False))
            if r.get('test_compile_pass') and not r.get('execution_pass'): c['failed_after_compile']+=1
            if r.get('no_oracle'): c['no_oracle']+=1
            if r.get('internal_error'): c['internal_error']+=1
            events=set()
            # v2 stage details avoid counting the same error twice in harness_compiles.
            runs=[('native_compile',x) for x in r.get('native_compiles',[])]+[(x.get('stage','harness_compile'),x) for x in (r.get('build_stages') or r.get('harness_compiles',[]))]
            for stage,x in runs:
                if x.get('ok'): continue
                msg=x.get('stderr','') or ''
                category='timeout' if x.get('timeout') else error_category(msg)
                event=f'{stage}:{category}';events.add(event)
                if len(examples[(*key,event)])<5:
                    examples[(*key,event)].append({'problem_id':r['problem_id'],'function_name':r.get('function_name'),'stderr':msg[-3000:]})
            for case in r.get('cases',[]):
                status=case.get('status','unknown')
                if status=='pass':continue
                c['cases:'+status]+=1;events.add('functions:'+status)
                if status=='output_mismatch':
                    diff=case.get('difference') or {}
                    if not diff:
                        a,b=case.get('actual_output'),case.get('expected_output')
                        diff={'kind':'root_type_mismatch' if type(a)!=type(b) else 'unclassified_v1','actual':a,'expected':b}
                    kind=diff.get('kind','unknown');c['differences:'+kind]+=1
                    ek=(*key,'difference:'+kind)
                    if len(examples[ek])<5:examples[ek].append({'problem_id':r['problem_id'],'case_id':case.get('case_id'),'difference':diff})
            c.update(events)
    report=[]
    for key,c in sorted(stats.items()):
        print('\n'+' / '.join(key))
        for k,n in c.most_common(): print(f'{n:7} {k}')
        report.append({'dataset':key[0],'compiler':key[1],'optimization':key[2],'counts':dict(c),'examples':{k[3]:v for k,v in examples.items() if k[:3]==key}})
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps({'input':str(args.input),'note':'Counts refer to records read; categories can overlap. failures.jsonl is not a full denominator.','groups':report},ensure_ascii=False,indent=2))
    print(f'\nSaved: {args.out}')

if __name__=='__main__':main()
