"""ExeBench I/O-wrapper execution adapter.

ExeBench functions are executed by compiling a C++ wrapper (provided in the
dataset) together with the candidate/reference C source and a vendored copy of
nlohmann/json + clib/synthesizer.  Each test writes input.json, runs
``program input.json output.json`` and reads output.json.  Comparison follows
the official ``diff_io`` semantics.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from .config import (
    MAX_SOURCE_CHARS, SANDBOX_IMAGE, COMPILE_TIMEOUT, TEST_TIMEOUT,
    LOG_LIMIT_BYTES,
)
from .sandbox import EvalOutcome, extract_c

_DEPS = Path(__file__).with_name('exebench_deps')
_RUNNER = Path(__file__).with_name('exebench_runner.py')


def sample_signature(sample: dict, runtime: str = 'docker:gcc:14:g++') -> str:
    h = hashlib.sha256()
    for key in ('reference_source', 'dependencies', 'test_wrapper',
                'tests_json', 'real_iospec', 'language', 'compiler', 'optimization',
                'test_compiler', 'test_compiler_version', 'native_compiler_version',
                'native_compiler_command', 'test_compiler_command',
                'test_optimization', 'test_build_mode', 'test_config_json'):
        h.update(str(sample.get(key) or '').encode('utf-8'))
        h.update(b'\0')
    # Comparator semantics participate in the cache key.
    h.update(b'io_compare_strict_v5_1:type_keys_lengths_float\0')
    h.update(str(runtime or '').encode('utf-8'))
    return h.hexdigest()


def normalize_exebench_io(value: Any) -> Any:
    """Decode legacy {'var': [...], 'value': [...]} I/O records."""
    if isinstance(value, dict) and 'var' in value and 'value' in value:
        keys, vals = value['var'], value['value']
        if isinstance(keys, list) and isinstance(vals, list) and len(keys) == len(vals):
            return {str(k): _decode(v) for k, v in zip(keys, vals)}
    if isinstance(value, list) and all(isinstance(x, dict) and 'var' in x for x in value):
        return {str(x['var']): _decode(x.get('value')) for x in value}
    return value


def _decode(value: Any) -> Any:
    if isinstance(value, str):
        try:
            return json.loads(value)
        except (TypeError, ValueError):
            return value
    return value


def normalize_tests(tests: Any) -> list[dict]:
    """Normalize unified ExeBench tests and legacy testcases.

    Invalid cases raise instead of being silently skipped: the importer must
    report the exact sample/case and refuse a partial benchmark.
    """
    if not isinstance(tests, list) or not tests:
        raise ValueError('tests must be a non-empty list')
    out = []
    for i, item in enumerate(tests):
        if not isinstance(item, dict):
            raise ValueError(f'case {i}: test must be an object')
        raw_input = item.get('input')
        if raw_input is None:
            raw_input = item.get('args')
        if raw_input is None:
            raw_input = item.get('input_json')
        expected = item.get('expected_output')
        if expected is None and 'output' in item:
            expected = item['output']
        if expected is None and 'expected' in item:
            expected = item['expected']
        if raw_input is None:
            raise ValueError(f'case {i}: missing input')
        if expected is None:
            raise ValueError(f'case {i}: missing expected_output/output/expected')
        dummy = item.get('dummy_funcs')
        if dummy is not None and not isinstance(dummy, str):
            raise ValueError(f'case {i}: dummy_funcs must be a string')
        out.append({
            'name': str(item.get('name') or f'test_{i}')[:100],
            'input': normalize_exebench_io(raw_input),
            'expected_output': normalize_exebench_io(expected),
            'dummy_funcs': dummy or '',
            'dummy_funcs_seed': item.get('dummy_funcs_seed'),
            'case_index': i,
        })
    return out


def rewrite_wrapper(wrapper: str) -> str:
    """Replace the dataset's temporary candidate include with candidate.c."""
    pattern = re.compile(r'#include\s+["\'][^"\']*(?:pytmpfile|/tmp/)[^"\']*\.c["\']')
    replaced, count = pattern.subn('#include "candidate.c"', wrapper, count=1)
    if count:
        return replaced
    if re.search(r'#include\s+["\']candidate\.c["\']', wrapper):
        return wrapper
    return 'extern "C" {\n#include "candidate.c"\n}\n' + wrapper


def diff_io(observed: Any, expected: Any, rel_tol: float = 1e-9,
            abs_tol: float = 0.0) -> bool:
    """Strict V5.1-compatible comparison."""
    if type(observed) is not type(expected):
        return False
    if isinstance(observed, bool):
        return observed == expected
    if isinstance(observed, dict):
        if set(observed) != set(expected):
            return False
        return all(diff_io(observed[k], expected[k], rel_tol, abs_tol)
                   for k in expected)
    if isinstance(observed, list):
        return (len(observed) == len(expected) and
                all(diff_io(a, b, rel_tol, abs_tol)
                    for a, b in zip(observed, expected)))
    if isinstance(observed, float):
        return (math.isfinite(observed) and math.isfinite(expected) and
                math.isclose(observed, expected, rel_tol=rel_tol, abs_tol=abs_tol))
    return observed == expected


def diff_detail(observed: Any, expected: Any, path: str = '$',
                rel_tol: float = 1e-9, abs_tol: float = 0.0) -> str:
    if type(observed) is not type(expected):
        return f'{path}: type {type(observed).__name__} != {type(expected).__name__}'
    if isinstance(observed, dict):
        missing=sorted(set(expected)-set(observed)); extra=sorted(set(observed)-set(expected))
        if missing or extra:
            return f'{path}: keys missing={missing} extra={extra}'
        for key in expected:
            if not diff_io(observed[key], expected[key], rel_tol, abs_tol):
                return diff_detail(observed[key], expected[key], f'{path}[{key!r}]',
                                   rel_tol, abs_tol)
        return ''
    if isinstance(observed, list):
        if len(observed) != len(expected):
            return f'{path}: length {len(observed)} != {len(expected)}'
        for i, (a, b) in enumerate(zip(observed, expected)):
            if not diff_io(a, b, rel_tol, abs_tol):
                return diff_detail(a, b, f'{path}[{i}]', rel_tol, abs_tol)
        return ''
    if isinstance(observed, float):
        return '' if math.isclose(observed, expected, rel_tol=rel_tol, abs_tol=abs_tol) else             f'{path}: {observed!r} != {expected!r}'
    return '' if observed == expected else f'{path}: {observed!r} != {expected!r}'


def _group_tests(source: str, tests: list[dict], prefix: str = '') -> list[dict]:
    groups: dict[tuple[str, str], dict] = {}
    for test in tests:
        key = (str(test.get('dummy_funcs') or ''), json.dumps(
            test.get('dummy_funcs_seed'), ensure_ascii=False, sort_keys=True))
        group = groups.setdefault(key, {'dummy_funcs': key[0], 'tests': []})
        group['tests'].append(test)
    variants = []
    for i, group in enumerate(groups.values()):
        variants.append({
            'group': i,
            'source': prefix + group['dummy_funcs'] + '\n' + source + '\n',
            'tests': [{'index': t.get('case_index', j),
                       'input': t['input']} for j, t in enumerate(group['tests'])],
        })
    return variants


def _prepare_input(source: str, wrapper: str, tests: list[dict],
                   temp: str, compile_timeout: int, test_timeout: int,
                   prefix: str = '', optimization: str = 'O0',
                   test_optimization: str = 'O0', test_config: dict | None = None) -> Path:
    root = Path(temp)
    inp = root / 'input'
    inp.mkdir(parents=True)
    shutil.copytree(_DEPS, inp / 'include')
    shutil.copy2(_DEPS / 'clib' / 'synthesizer.c', inp / 'synthesizer.c')
    shutil.copy2(_RUNNER, inp / 'exebench_runner.py')
    (inp / 'wrapper.cpp').write_text(rewrite_wrapper(wrapper), encoding='utf-8')
    variants = _group_tests(source, tests, prefix)
    for variant in variants:
        cfg = test_config or {}
        variant['compile_timeout'] = float(cfg.get('compile_timeout', compile_timeout))
        variant['test_timeout'] = float(cfg.get('run_timeout', test_timeout))
        variant['optimization'] = optimization
        variant['test_optimization'] = test_optimization
        variant['test_config'] = test_config or {}
    (inp / 'variants.json').write_text(json.dumps(variants, ensure_ascii=False),
                                       encoding='utf-8')
    for path in [inp, inp / 'include', inp / 'synthesizer.c',
                 inp / 'exebench_runner.py', inp / 'wrapper.cpp', inp / 'variants.json']:
        os.chmod(path, 0o755 if path.is_dir() else 0o644)
    return root


def _docker_command(inp: Path, docker_bin: str) -> list[str]:
    return [
        docker_bin, 'run', '--rm', '--network', 'none', '--read-only',
        '--pids-limit', '64', '--memory', '2g', '--cpus', '1',
        '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
        '--env', 'PYTHONDONTWRITEBYTECODE=1',
        '--user', '65534:65534', '--workdir', '/work',
        '--tmpfs', '/work:rw,exec,nosuid,nodev,size=512m,mode=1777',
        '--tmpfs', '/tmp:rw,nosuid,nodev,size=64m,mode=1777',
        '--mount', f'type=bind,source={inp},target=/input,readonly',
        SANDBOX_IMAGE, 'python3', '/input/exebench_runner.py', '/input', '/work',
    ]


def _parse_events(raw: str) -> tuple[list[dict], str]:
    events = []
    noise = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            noise.append(line)
            continue
        if isinstance(item, dict) and item.get('type') in ('native_compile', 'compile', 'test', 'done'):
            events.append(item)
        else:
            noise.append(line)
    return events, '\n'.join(noise[-100:])


def _classify(events: list[dict], tests: list[dict], source: str,
              prefix: str = '', test_config: dict | None = None) -> EvalOutcome:
    cfg = test_config or {}
    rel_tol = float(cfg.get('rel_tol', 1e-9))
    abs_tol = float(cfg.get('abs_tol', 0.0))
    natives = {int(e['group']): e for e in events if e.get('type') == 'native_compile'}
    has_native = bool(natives)
    compiles = {int(e['group']): e for e in events if e.get('type') == 'compile'}
    test_events = {(int(e.get('group', -1)), int(e.get('index', -1))): e
                   for e in events if e.get('type') == 'test'}
    groups = _group_tests(source, tests, prefix)
    records = []
    compiled_all = bool(groups)
    native_all = bool(groups)
    link_error = False
    compile_logs = []
    for group in groups:
        gi = group['group']
        native_ev = natives.get(gi)
        native_ok = True if not has_native else bool(
            native_ev and not native_ev.get('spawn_error')
            and not native_ev.get('timed_out') and native_ev.get('returncode') == 0)
        native_all = native_all and native_ok
        if native_ev:
            compile_logs.append(f'--- native group {gi} stderr ---\n{native_ev.get("stderr", "")}')
        ev = compiles.get(gi)
        ok = native_ok and bool(ev and not ev.get('spawn_error') and not ev.get('timed_out')
                  and ev.get('returncode') == 0)
        compiled_all = compiled_all and ok
        if ev:
            compile_logs.append(
                f'--- group {gi} stdout ---\n{ev.get("stdout", "")}\n'
                f'--- group {gi} stderr ---\n{ev.get("stderr", "")}')
            if not ok and any(mark in (ev.get('stderr') or '') for mark in
                              ('undefined reference', 'ld:', 'collect2:')):
                link_error = True
        for test in group['tests']:
            index = int(test['index'])
            ev = test_events.get((gi, index))
            expected = tests[index]['expected_output'] if index < len(tests) else None
            if not ok:
                records.append(_record(index, 'LINK_ERROR' if link_error else 'COMPILE_ERROR',
                                       tests[index].get('input') if index < len(tests) else None,
                                       expected, None, '', '', None, 0,
                                       'wrapper compilation failed'))
                continue
            if ev is None:
                records.append(_record(index, 'INFRA_ERROR',
                                       tests[index].get('input') if index < len(tests) else None,
                                       expected, None, '', '', None, 0,
                                       'missing wrapper test event'))
                continue
            actual = ev.get('actual')
            if ev.get('timed_out'):
                status, msg = 'TIMEOUT', 'wrapper execution timed out'
            elif ev.get('returncode') != 0:
                status, msg = 'RUNTIME_ERROR', f'exit {ev.get("returncode")}'
            elif ev.get('output_error'):
                status, msg = 'INVALID_OUTPUT', ev['output_error']
            elif not diff_io(actual, expected, rel_tol, abs_tol):
                status, msg = 'WRONG_ANSWER', diff_detail(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol)
            else:
                status, msg = 'PASS', ''
            records.append(_record(index, status,
                                   tests[index].get('input') if index < len(tests) else None,
                                   expected, actual,
                                   ev.get('stdout', ''), ev.get('stderr', ''),
                                   ev.get('returncode'), ev.get('duration_ms', 0),
                                   msg))
    passed = sum(r['status'] == 'PASS' for r in records)
    if not compiled_all:
        status = 'LINK_ERROR' if link_error else 'COMPILE_ERROR'
    elif passed == len(records):
        status = 'TEST_PASS'
    elif any(r['status'] == 'TIMEOUT' for r in records):
        status = 'TIMEOUT'
    elif any(r['status'] == 'RUNTIME_ERROR' for r in records):
        status = 'RUNTIME_ERROR'
    elif any(r['status'] == 'INVALID_OUTPUT' for r in records):
        status = 'INVALID_OUTPUT'
    else:
        status = 'WRONG_ANSWER'
    reason = '; '.join(f'{r["name"]}: {r["error_message"]}' for r in records
                       if r['error_message'])[:800]
    return EvalOutcome(
        status, compiled_all, passed, len(records),
        compile_log='\n'.join(compile_logs)[:20000],
        run_log='\n'.join(f'{r["name"]}: {r["status"]} {r["error_message"]}' for r in records)[:20000],
        error=reason, compile_ms=sum(int(e.get('duration_ms') or 0) for e in compiles.values()),
        test_ms=sum(int(e.get('duration_ms') or 0) for e in test_events.values()),
        tests=records, harness_mode='exebench', failure_reason=reason,
        source_compile_success=native_all if has_native else compiled_all,
        compile_stage='native' if not native_all else ('exebench' if compiled_all else 'wrapper'),
        native_compile_success=native_all if has_native else None,
        wrapper_compile_success=compiled_all,
        runtime_detail={'engine': 'docker', 'image': SANDBOX_IMAGE,
                        'test_optimization': next(iter(compiles.values()), {}).get('optimization', '') if compiles else ''})


def _record(index: int, status: str, input_value: Any, expected: Any, actual: Any,
            stdout: str, stderr: str, exit_code: int | None, duration_ms: int,
            error: str) -> dict:
    return {
        'index': index, 'name': f'test_{index}', 'status': status,
        'passed': status == 'PASS', 'input': input_value,
        'expected_output': expected,
        'actual_output': actual, 'stdout': stdout or '', 'stderr': stderr or '',
        'exit_code': exit_code, 'duration_ms': int(duration_ms or 0),
        'error_message': error or None,
    }


def evaluate_exebench(candidate: str, reference_source: str, dependencies: str,
                      wrapper: str, tests: list[dict], *, function_signature: str = '',
                      language: str = 'c',
                      compile_timeout: int = COMPILE_TIMEOUT,
                      test_timeout: int = TEST_TIMEOUT,
                      docker_bin: str = 'docker',
                      log_limit: int = LOG_LIMIT_BYTES,
                      optimization: str = 'O0',
                      test_optimization: str | None = None,
                      test_config: dict | None = None) -> EvalOutcome:
    candidate = extract_c(candidate or '')
    if not candidate:
        return EvalOutcome('MODEL_EMPTY', False, 0, len(tests),
                           error='Model output was empty.', harness_mode='exebench')
    try:
        tests = normalize_tests(tests)
    except ValueError as exc:
        return EvalOutcome('INVALID_BENCHMARK', None, 0, len(tests or []),
                           error=f'Invalid ExeBench tests: {exc}', harness_mode='exebench')
    if not tests:
        return EvalOutcome('INVALID_BENCHMARK', None, 0, 0,
                           error='ExeBench sample has no I/O tests.')
    if not wrapper:
        return EvalOutcome('INVALID_BENCHMARK', None, 0, len(tests),
                           error='ExeBench sample has no wrapper.')
    prefix = dependencies + '\n'
    source = candidate + '\n'
    if len(prefix + source) > MAX_SOURCE_CHARS:
        return EvalOutcome('COMPILE_ERROR', False, 0, len(tests),
                           error='Generated source exceeds size limit.')
    tmp_root = os.getenv('DEC_EVAL_TMP_DIR') or os.getenv('TMPDIR') or None
    if tmp_root:
        os.makedirs(tmp_root, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='decexebench_', dir=tmp_root) as temp:
        root = _prepare_input(source, wrapper, tests, temp,
                              compile_timeout, test_timeout, prefix=prefix,
                              optimization=optimization,
                              test_optimization=test_optimization or optimization,
                              test_config=test_config or {})
        cmd = _docker_command(root / 'input', docker_bin)
        overall = min(3600, compile_timeout * max(1, len(_group_tests(source, tests)))
                      + test_timeout * len(tests) + 120)
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=overall, check=False)
        except FileNotFoundError:
            return EvalOutcome('INFRA_ERROR', None, 0, len(tests),
                               error='Docker command not found.')
        except subprocess.TimeoutExpired:
            return EvalOutcome('INFRA_ERROR', None, 0, len(tests),
                               error='ExeBench Docker invocation timed out.')
        except PermissionError as exc:
            return EvalOutcome('INFRA_ERROR', None, 0, len(tests),
                               error=f'Docker permission error: {exc}')
        except Exception as exc:
            return EvalOutcome('INFRA_ERROR', None, 0, len(tests),
                               error=f'Docker error: {type(exc).__name__}: {exc}')
        events, noise = _parse_events(proc.stdout.decode('utf-8', 'replace'))
        if not events:
            return EvalOutcome('INFRA_ERROR', None, 0, len(tests),
                               error=f'No ExeBench events from sandbox: {noise[:1000]}',
                               compile_log=proc.stderr.decode('utf-8', 'replace')[-20000:])
        return _classify(events, tests, source, prefix, test_config=test_config)


async def evaluate_exebench_async(candidate: str, reference_source: str,
                                  dependencies: str, wrapper: str,
                                  tests: list[dict], **kwargs) -> EvalOutcome:
    return await asyncio.to_thread(
        evaluate_exebench, candidate, reference_source, dependencies,
        wrapper, tests, **kwargs)


def evaluate_exebench_host(candidate: str, reference_source: str, dependencies: str,
                           wrapper: str, tests: list[dict], *,
                           native_compiler: str = 'gcc',
                           wrapper_compiler: str = 'g++',
                           optimization: str = 'O0',
                           test_optimization: str | None = None,
                           test_config: dict | None = None,
                           language: str = 'c',
                           compile_timeout: int = 120,
                           test_timeout: int = 10,
                           log_limit: int = LOG_LIMIT_BYTES) -> EvalOutcome:
    """Native host ExeBench evaluator (no Docker).

    Native C compilation and official C++ wrapper compilation are kept
    separate.  Each dummy_funcs group is compiled independently.
    """
    from .host_sandbox import _run
    candidate = extract_c(candidate or '')
    if not candidate:
        return EvalOutcome('MODEL_EMPTY', False, 0, len(tests),
                           error='Model output was empty.', harness_mode='exebench')
    try:
        tests = normalize_tests(tests)
    except ValueError as exc:
        return EvalOutcome('INVALID_BENCHMARK', None, 0, len(tests or []),
                           error=f'Invalid ExeBench tests: {exc}', harness_mode='exebench')
    if not tests:
        return EvalOutcome('INVALID_BENCHMARK', None, 0, 0,
                           error='ExeBench sample has no I/O tests.', harness_mode='exebench')
    if not wrapper:
        return EvalOutcome('INVALID_BENCHMARK', None, 0, len(tests),
                           error='ExeBench sample has no wrapper.', harness_mode='exebench')
    cfg = test_config or {}
    c_flags = [str(x) for x in cfg.get('cflags', [])]
    cxx_flags = [str(x) for x in cfg.get('cxxflags', [])]
    ld_flags = [str(x) for x in cfg.get('ldflags', [])]
    rel_tol = float(cfg.get('rel_tol', 1e-9))
    abs_tol = float(cfg.get('abs_tol', 0.0))
    repeats = max(1, int(cfg.get('repeats', 1)))
    compile_timeout = int(cfg.get('compile_timeout', compile_timeout))
    test_timeout = int(cfg.get('run_timeout', test_timeout))
    hop = test_optimization or optimization
    source = candidate + '\n'
    if len(dependencies) + len(source) > MAX_SOURCE_CHARS:
        return EvalOutcome('COMPILE_ERROR', False, 0, len(tests),
                           error='Generated source exceeds size limit.', harness_mode='exebench')
    tmp_root = os.getenv('DEC_EVAL_TMP_DIR') or os.getenv('TMPDIR') or None
    if tmp_root:
        os.makedirs(tmp_root, exist_ok=True)
    groups = _group_tests(source, tests, prefix=dependencies + '\n')
    records = []
    native_ok = bool(groups)
    wrapper_ok = bool(groups)
    compile_logs = []
    with tempfile.TemporaryDirectory(prefix='decexebench_host_', dir=tmp_root) as temp:
        root = Path(temp)
        for gi, group in enumerate(groups):
            folder = root / f'group_{gi}'
            folder.mkdir()
            shutil.copytree(_DEPS, folder / 'include')
            shutil.copy2(_DEPS / 'clib' / 'synthesizer.c', folder / 'synthesizer.c')
            (folder / 'candidate.c').write_text(group['source'], encoding='utf-8')
            (folder / 'wrapper.cpp').write_text(rewrite_wrapper(wrapper), encoding='utf-8')
            native = _run(
                [native_compiler, '-x', 'c', '-std=gnu11', f'-{optimization}',
                 *c_flags, '-UNDEBUG', '-c', 'candidate.c', '-o', 'native.o'],
                str(folder), compile_timeout)
            compile_logs.append(f'--- native group {gi} ---\n{native.get("stderr", "")}')
            group_native = not (native.get('spawn_error') or native.get('timed_out')
                                or native.get('returncode') != 0)
            native_ok = native_ok and group_native
            wrapper_result = {'returncode': None, 'stderr': 'native compile failed'}
            if group_native:
                wrapper_result = _run(
                    [wrapper_compiler, '-x', 'c++', '-std=gnu++17', f'-{hop}',
                     *c_flags, *cxx_flags, '-UNDEBUG', '-fpermissive',
                     '-I', str(folder / 'include'), '-I', str(folder / 'include' / 'clib'),
                     'wrapper.cpp', 'synthesizer.c', '-o', 'test.bin', '-lm', *ld_flags],
                    str(folder), compile_timeout)
                compile_logs.append(f'--- wrapper group {gi} ---\n{wrapper_result.get("stderr", "")}')
            group_wrapper = group_native and not (
                wrapper_result.get('spawn_error') or wrapper_result.get('timed_out')
                or wrapper_result.get('returncode') != 0)
            wrapper_ok = wrapper_ok and group_wrapper
            for test in group['tests']:
                index = int(test['index'])
                expected = tests[index]['expected_output']
                if not group_native:
                    status, msg = 'COMPILE_ERROR', 'native C compilation failed'
                elif not group_wrapper:
                    status, msg = 'COMPILE_ERROR', 'official C++ wrapper compilation failed'
                else:
                    (folder / 'input.json').write_text(
                        json.dumps(test['input'], ensure_ascii=False, allow_nan=False),
                        encoding='utf-8')
                    out_path = folder / 'output.json'
                    try: out_path.unlink()
                    except OSError: pass
                    result = _run(['./test.bin', 'input.json', 'output.json'],
                                  str(folder), test_timeout)
                    actual = None
                    output_error = ''
                    try:
                        actual = json.loads(out_path.read_text(encoding='utf-8'))
                    except Exception as exc:
                        output_error = f'{type(exc).__name__}: {exc}'
                    if result.get('timed_out'):
                        status, msg = 'TIMEOUT', 'wrapper execution timed out'
                    elif result.get('returncode') != 0:
                        status, msg = 'RUNTIME_ERROR', f'exit {result.get("returncode")}'
                    elif output_error:
                        status, msg = 'INVALID_OUTPUT', output_error
                    elif not diff_io(actual, expected, rel_tol, abs_tol):
                        status, msg = 'WRONG_ANSWER', diff_detail(actual, expected, rel_tol=rel_tol, abs_tol=abs_tol)
                    else:
                        status, msg = 'PASS', ''
                    if status == 'PASS':
                        for _ in range(repeats - 1):
                            try: out_path.unlink()
                            except OSError: pass
                            repeated = _run(['./test.bin', 'input.json', 'output.json'],
                                            str(folder), test_timeout)
                            if repeated.get('timed_out') or repeated.get('returncode') != 0:
                                status, msg = 'RUNTIME_ERROR', 'repeat execution failed'
                                break
                            try:
                                actual2 = json.loads(out_path.read_text(encoding='utf-8'))
                            except Exception as exc:
                                status, msg = 'INVALID_OUTPUT', str(exc)
                                break
                            if not diff_io(actual2, expected, rel_tol, abs_tol):
                                status, msg = 'WRONG_ANSWER', 'repeat output differs'
                                break
                records.append({
                    'index': index, 'name': f'test_{index}', 'status': status,
                    'passed': status == 'PASS', 'input': tests[index].get('input'),
                    'expected_output': expected,
                    'actual_output': actual if group_native and group_wrapper else None,
                    'stdout': result.get('stdout', '') if group_native and group_wrapper else '',
                    'stderr': result.get('stderr', '') if group_native and group_wrapper else '',
                    'exit_code': result.get('exit_code') if group_native and group_wrapper else None,
                    'duration_ms': result.get('duration_ms', 0) if group_native and group_wrapper else 0,
                    'error_message': msg or None,
                })
    passed = sum(r['passed'] for r in records)
    if not native_ok:
        status = 'COMPILE_ERROR'
    elif not wrapper_ok:
        status = 'COMPILE_ERROR'
    elif passed == len(records):
        status = 'TEST_PASS'
    elif any(r['status'] == 'TIMEOUT' for r in records):
        status = 'TIMEOUT'
    elif any(r['status'] == 'RUNTIME_ERROR' for r in records):
        status = 'RUNTIME_ERROR'
    elif any(r['status'] == 'INVALID_OUTPUT' for r in records):
        status = 'INVALID_OUTPUT'
    else:
        status = 'WRONG_ANSWER'
    reason = '; '.join(f'{r["name"]}: {r["error_message"]}' for r in records
                       if r['error_message'])[:800]
    detail = {
        'native_compile_pass': native_ok,
        'test_compile_pass': wrapper_ok,
        'testcase_count': len(records),
        'testcases_passed': passed,
        'native_compiler': native_compiler,
        'wrapper_compiler': wrapper_compiler,
        'test_optimization': hop,
        'cflags': c_flags, 'cxxflags': cxx_flags, 'ldflags': ld_flags,
        'groups': [{'group': g['group'], 'source_sha256': hashlib.sha256(
            g['source'].encode()).hexdigest()} for g in groups],
    }
    outcome = EvalOutcome(
        status, wrapper_ok, passed, len(records),
        compile_log='\n'.join(compile_logs)[:20000],
        run_log='\n'.join(f'{r["name"]}: {r["status"]} {r["error_message"]}' for r in records)[:20000],
        error=reason, tests=records, harness_mode='exebench',
        failure_reason=reason, source_compile_success=native_ok,
        compile_stage='native' if not native_ok else ('wrapper' if not wrapper_ok else 'exebench'))
    outcome.native_compile_success = native_ok
    outcome.wrapper_compile_success = wrapper_ok
    outcome.host_exebench_detail = detail
    outcome.runtime_detail = detail
    return outcome


async def evaluate_exebench_host_async(candidate: str, reference_source: str,
                                       dependencies: str, wrapper: str,
                                       tests: list[dict], **kwargs) -> EvalOutcome:
    return await asyncio.to_thread(
        evaluate_exebench_host, candidate, reference_source, dependencies,
        wrapper, tests, **kwargs)
