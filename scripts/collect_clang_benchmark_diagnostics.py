#!/usr/bin/env python3
"""Collect representative raw benchmark records for investigating conversion failures.
Run beside build_clang_c_benchmark.py (or _v2.py). Does not compile or execute code.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
try:
    from build_clang_c_benchmark_v2 import load_rows
except ImportError:
    from build_clang_c_benchmark import load_rows

DATASETS = ('humaneval','mbpp','exebench')

def failure_group(stage, msg):
    if stage == 'unsupported_wrapper':
        for key in ('target call missing', 'IO keys not present', 'unique simple target call',
                    'argument count differs', 'complex call argument', 'shared argument storage',
                    'cannot uniquely map argument', 'not all input keys', 'return-value binding',
                    'unique return-output key', 'unexpected assignment', 'cannot map output',
                    'unmapped output keys', 'missing name'):
            if key in msg: return stage + ':' + key
    if stage == 'unsupported_type': return stage + ':' + msg[:160]
    return stage

def collect(dataset, args, excluded):
    grouped = defaultdict(list)
    counts = Counter()
    for line in excluded.open(encoding='utf8'):
        if not line.strip(): continue
        r = json.loads(line)
        err = r if r.get('stage') else next((d for d in r.get('configurations',[]) if not d.get('assembly_pass')), {})
        stage = err.get('stage','unknown')
        group = failure_group(stage, str(err.get('error','')))
        counts[group] += 1
        if len(grouped[group]) < args.per_group: grouped[group].append(r)
    wanted = {r['problem_id']:(g,r) for g,rs in grouped.items() for r in rs}
    found = []
    for row in load_rows(dataset,args):
        pid = row['problem_id']
        if pid not in wanted: continue
        group, failure = wanted.pop(pid)
        # Preserve actual wrapper, IO spec, every IO pair and source. No generated guesses.
        found.append({'group':group,'failure':failure,'raw':row})
        if not wanted: break
    return {'counts':dict(counts),'examples':found,'missing_problem_ids':sorted(wanted)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('data/raw'))
    p.add_argument('--archive',type=Path)
    p.add_argument('--results-dir',type=Path,default=Path('data/import/clang_c_validated'))
    p.add_argument('--subset',choices=('all',*DATASETS),default='all')
    p.add_argument('--per-group',type=int,default=3)
    p.add_argument('--out',type=Path,default=Path('data/validation/clang_builder_diagnostics.json'))
    args=p.parse_args()
    if args.per_group<1: p.error('--per-group must be positive')
    args.raw=args.raw.resolve()
    args.archive=(args.archive or args.raw/'jordiae-exebench-v1.01'/'test_real.tar.gz').resolve()
    selected=DATASETS if args.subset=='all' else (args.subset,)
    result={}
    for ds in selected:
        excluded=args.results_dir/f'{ds}_excluded.jsonl'
        if not excluded.is_file():
            print(f'Skip {ds}: {excluded} does not exist')
            continue
        result[ds]=collect(ds,args,excluded)
        print(ds, json.dumps(result[ds]['counts'],ensure_ascii=False), 'examples:',len(result[ds]['examples']))
    if not result: p.error('no exclusion logs found')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,ensure_ascii=True),encoding='utf8')
    print('Saved:',args.out)

if __name__=='__main__': main()
