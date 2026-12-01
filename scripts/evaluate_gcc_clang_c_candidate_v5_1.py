#!/usr/bin/env python3
"""Evaluate one model-generated C source against a dual-compiler V5.1 sample.
Place alongside build_gcc_clang_c_benchmark_v5_1.py. Untrusted code: isolated VM/container only.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
from build_gcc_clang_c_benchmark_v5_1 import evaluate_cases, Reject, OPTS, dump


def load_sample(path, sample_id):
    found = None
    with path.open(encoding='utf-8') as f:
        for line in f:
            if not line.strip(): continue
            row=json.loads(line)
            if row.get('sample_id')==sample_id:
                if found is not None: raise ValueError('duplicate sample_id')
                found=row
    if found is None: raise ValueError(f'sample_id not found: {sample_id}')
    return found


def evaluate_candidate(sample, generated_source, *, clang=None, gcc=None, harness_cxx=None,
                       exebench_include='third_party/exebench/exebench',
                       allow_toolchain_mismatch=False):
    """Public API. Reuse export settings; no reference source used as a fallback.
    Returns native_compile_pass, test_compile_pass, execution_pass, case counts,
    group diagnostics and explicit compiler metadata. Caller MUST isolate execution.
    """
    if sample.get('language')!='c' or sample.get('compiler') not in ('gcc','clang') or sample.get('architecture')!='x86_64':
        raise ValueError('expected C/GCC-or-Clang/x86_64 sample')
    protocol=sample.get('test_protocol','c_harness')
    if protocol not in ('c_harness','exebench_json'): raise ValueError('unsupported test_protocol: '+str(protocol))
    opt=sample['optimization']; hop=sample.get('test_optimization',opt)
    if opt not in OPTS or hop not in OPTS: raise ValueError('invalid optimization')
    cfg=sample.get('test_config',{})
    def compiler(name):
        exe=shutil.which(name)
        if not exe: raise ValueError('compiler not found: '+name)
        exe=str(Path(exe).absolute())
        ver=subprocess.check_output([exe,'--version'],text=True).splitlines()[0]
        return exe,ver
    family=sample['compiler']
    override=gcc if family=='gcc' else clang
    cc,ccver=compiler(override or sample.get('native_compiler_command') or ('gcc-11' if family=='gcc' else 'clang-14'))
    if not subprocess.check_output([cc,'-dumpmachine'],text=True).strip().startswith('x86_64'):
        raise ValueError('native compiler target is not x86_64')
    cxx,cxxver=(None,None)
    if protocol=='exebench_json':
        cxx,cxxver=compiler(harness_cxx or sample.get('test_compiler_command') or 'clang++-14')
    expected=[('native',sample.get('native_compiler_version'),ccver),
              ('test',sample.get('test_compiler'),cxxver if protocol=='exebench_json' else ccver)]
    mismatches=[dict(role=role,expected=want,actual=got) for role,want,got in expected if want and want!=got]
    if mismatches and not allow_toolchain_mismatch:
        raise ValueError('toolchain differs from exported sample; '+dump(mismatches))
    args=SimpleNamespace(cc=cc,harness_cxx=cxx,harness_opt=hop,exebench_include=Path(exebench_include).resolve(),
                         cflag=cfg.get('cflags',[]),cxxflag=cfg.get('cxxflags',[]),ldflag=cfg.get('ldflags',[]),
                         compile_timeout=cfg.get('compile_timeout',120),run_timeout=cfg.get('run_timeout',10),
                         repeats=cfg.get('repeats',1),rel_tol=cfg.get('rel_tol',1e-9),abs_tol=cfg.get('abs_tol',0.0))
    with tempfile.TemporaryDirectory(prefix='eval-candidate-v5-') as tmp:
        try:
            result=evaluate_cases(sample,generated_source,opt,Path(tmp),args)
        except Reject as e:
            result=dict(native_compile_pass=False,test_compile_pass=False,execution_pass=False,
                        testcase_count=len(sample.get('tests',[])),testcases_passed=0,cases=[],stage=e.stage,error=str(e))
    result.update(sample_id=sample.get('sample_id'),test_protocol=protocol,optimization=opt,test_optimization=hop,
                  native_compiler_version=ccver,test_compiler=cxxver if protocol=='exebench_json' else ccver,
                  toolchain_mismatches=mismatches)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--sample-id',required=True)
    p.add_argument('--source',type=Path,required=True,help='Model-generated C source file, no markdown fences')
    p.add_argument('--clang'); p.add_argument('--gcc'); p.add_argument('--harness-cxx')
    p.add_argument('--exebench-include',type=Path,default=Path('third_party/exebench/exebench'))
    p.add_argument('--allow-toolchain-mismatch',action='store_true')
    p.add_argument('--allow-native-execution',action='store_true')
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if not args.allow_native_execution: p.error('Use an isolated environment, then pass --allow-native-execution')
    try:
        row=load_sample(args.dataset,args.sample_id)
        result=evaluate_candidate(row,args.source.read_text(encoding='utf-8'),clang=args.clang,gcc=args.gcc,harness_cxx=args.harness_cxx,
                                  exebench_include=args.exebench_include,allow_toolchain_mismatch=args.allow_toolchain_mismatch)
    except (ValueError,OSError,KeyError) as e: p.error(str(e))
    report=json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)
    if args.out:
        args.out.parent.mkdir(parents=True,exist_ok=True); args.out.write_text(report+'\n',encoding='utf-8')
    print(report)
    raise SystemExit(0 if result['execution_pass'] else 1)

if __name__=='__main__': main()
