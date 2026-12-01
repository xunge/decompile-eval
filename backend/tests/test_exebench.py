"""ExeBench adapter, import and official diff_io tests."""
import json
import os
import shutil

import pytest
from fastapi.testclient import TestClient

from app import db
from app.exebench import (diff_io, diff_detail, normalize_tests, rewrite_wrapper,
                          sample_signature, _classify, _record)
from app.main import app


def _tests():
    return [
        {'name': 'test_0', 'input': {'x': 1}, 'expected_output': {'value': 2},
         'dummy_funcs': '', 'dummy_funcs_seed': None, 'case_index': 0},
        {'name': 'test_1', 'input': {'x': [1, 2]}, 'expected_output': {'value': 3.0},
         'dummy_funcs': '', 'dummy_funcs_seed': None, 'case_index': 1},
    ]


def test_diff_io_official_nested_and_float():
    assert diff_io({'a': [1, {'b': 2.0}]}, {'a': [1, {'b': 2.0}]})
    assert diff_io({'a': 2.0}, {'a': 2.0 + 1e-12})
    assert not diff_io({'a': 1}, {'a': True})       # official type strictness
    assert not diff_io({'a': [1, 2]}, {'a': [1]})
    assert not diff_io({'a': 1, 'extra': 2}, {'a': 1})
    assert 'length' in diff_detail({'a': [1]}, {'a': [1, 2]}) or 'length' in diff_detail([1], [1, 2])


def test_normalize_legacy_and_unified_tests():
    legacy = {'var': ['x'], 'value': [1]}
    out = normalize_tests([{'input': legacy, 'output': {'var': ['y'], 'value': [2]}}])
    assert out[0]['input'] == {'x': 1}
    assert out[0]['expected_output'] == {'y': 2}


def test_wrapper_rewrite_candidate_include():
    wrapper = 'extern "C" {\n#include "/tmp/pytmpfile_abc.c"\n}\nint main(){return 0;}'
    assert '#include "candidate.c"' in rewrite_wrapper(wrapper)
    assert '/tmp/pytmpfile' not in rewrite_wrapper(wrapper)
    no_include = 'int main(){return 0;}'
    assert 'candidate.c' in rewrite_wrapper(no_include)


def test_signature_changes_with_tests_and_dummy():
    sample = {'reference_source': 'int f(void){return 1;}', 'dependencies': '',
              'test_wrapper': 'w', 'tests_json': '[]', 'real_iospec': '{}',
              'language': 'c', 'compiler': 'gcc', 'optimization': 'O0'}
    first = sample_signature(sample)
    sample['tests_json'] = '[{"input":1}]'
    assert sample_signature(sample) != first


def _compile(group, rc=0, stderr=''):
    return {'type': 'compile', 'group': group, 'returncode': rc,
            'stdout': '', 'stderr': stderr, 'duration_ms': 5, 'timed_out': False}


def test_classify_pass_wrong_and_invalid_output():
    tests = _tests()
    events = [_compile(0),
              {'type': 'test', 'group': 0, 'index': 0, 'actual': {'value': 2},
               'returncode': 0, 'stdout': '', 'stderr': '', 'duration_ms': 2,
               'timed_out': False, 'output_error': ''},
              {'type': 'test', 'group': 0, 'index': 1, 'actual': {'value': 4.0},
               'returncode': 0, 'stdout': '', 'stderr': '', 'duration_ms': 2,
               'timed_out': False, 'output_error': ''}]
    outcome = _classify(events, tests, 'int f(void){return 1;}')
    assert outcome.status == 'WRONG_ANSWER'
    assert outcome.tests_passed == 1
    assert outcome.tests_total == 2
    assert outcome.tests[0]['status'] == 'PASS'
    assert outcome.tests[1]['status'] == 'WRONG_ANSWER'


def test_classify_compile_link_and_timeout():
    tests = _tests()
    link = _classify([_compile(0, 1, 'undefined reference to helper')],
                     tests, 'int f(void){return 1;}')
    assert link.status == 'LINK_ERROR' and link.compile_success is False
    timeout = _classify([_compile(0),
                         {'type': 'test', 'group': 0, 'index': 0, 'actual': None,
                          'returncode': None, 'timed_out': True, 'duration_ms': 999,
                          'stdout': '', 'stderr': '', 'output_error': ''},
                         {'type': 'test', 'group': 0, 'index': 1, 'actual': None,
                          'returncode': 0, 'timed_out': False, 'duration_ms': 1,
                          'stdout': '', 'stderr': '', 'output_error': 'bad json'}],
                        tests, 'int f(void){return 1;}')
    assert timeout.status == 'TIMEOUT'


def test_import_exebench_streaming_and_delete():
    raw = json.dumps({
        'sample_id': 'exebench_test_import_1',
        'problem_id': 'p1', 'assembly': 'func0:\n ret', 'reference_source': 'int f(void){return 1;}',
        'dependencies': '', 'test_protocol': 'exebench_io',
        'test_wrapper': 'extern "C" {\n#include "/tmp/x.c"\n}\nint main(){return 0;}',
        'real_iospec': {'typemap': {}},
        'function_name': 'f', 'function_signature': 'int f(void)',
        'tests': [{'name': 'test_0', 'input': {}, 'expected_output': {'x': 1},
                   'dummy_funcs': '', 'dummy_funcs_seed': None}],
    }).encode()
    with TestClient(app) as client:
        response = client.post('/api/datasets/import',
            data={'name': 'ExeBench import', 'version': 'v1'},
            files={'file': ('eb.jsonl', raw, 'application/jsonl')})
        assert response.status_code == 201, response.text
        body = response.json()
        assert body['sample_count'] == 1
        assert body['by_compiler'] == {'gcc': 1}
        did = body['dataset_id']
        samples = client.get(f'/api/datasets/{did}/samples').json()
        assert samples[0]['sample_key'] == 'exebench_test_import_1'
        assert client.delete(f'/api/datasets/{did}').status_code == 200


def test_import_invalid_exebench_reports_line():
    bad = json.dumps({'sample_id': 'bad', 'assembly': 'x', 'reference_source': 'int f(){}',
                      'test_protocol': 'exebench_io', 'tests': [{'input': {}}]}).encode()
    with TestClient(app) as client:
        response = client.post('/api/datasets/import',
            data={'name': 'Bad', 'version': 'v1'},
            files={'file': ('bad.jsonl', bad, 'application/jsonl')})
        assert response.status_code == 422
        detail = response.json()['detail']
        assert detail['line'] == 1
        assert 'expected_output' in json.dumps(detail)


def test_import_legacy_exebench_testcases():
    raw = json.dumps({
        'sample_id': 'legacy_eb', 'assembly': 'x', 'reference_source': 'int f(){}',
        'testcases': [{'input': {'x': 1}, 'output': {'x': 1}}],
        'real_exe_wrapper': 'int main(){return 0;}',
    }).encode()
    with TestClient(app) as client:
        response = client.post('/api/datasets/import',
            data={'name': 'Legacy EB', 'version': 'v1'},
            files={'file': ('legacy.jsonl', raw, 'application/jsonl')})
        assert response.status_code == 201, response.text
        did = response.json()['dataset_id']
        assert client.delete(f'/api/datasets/{did}').status_code == 200


def _v51_sample():
    return {
        'sample_id': 'exebench_v51_1', 'problem_id': 'p_v51',
        'assembly': 'func0:\n ret', 'reference_source': 'int f(void){return 1;}',
        'dependencies': '#include <stdio.h>\n', 'language': 'c',
        'test_protocol': 'exebench_json', 'compiler': 'gcc', 'optimization': 'O0',
        'test_compiler': 'g++-11 (Ubuntu 11.5.0) 11.5.0',
        'test_compiler_command': 'g++-11', 'native_compiler_command': 'gcc-11',
        'native_compiler_version': 'gcc-11 (Ubuntu 11.5.0) 11.5.0',
        'test_optimization': 'O2', 'test_build_mode': 'official_mixed_cpp',
        'test_config': {'cflags': ['-fPIE'], 'cxxflags': [], 'ldflags': ['-pie'],
                        'rel_tol': 1e-9, 'abs_tol': 0.0, 'run_timeout': 10},
        'assembly_profile': 'attachment', 'assembly_mode': 'linked',
        'assembly_emission': 'object',
        'wrapper': 'extern "C" {\n#include "/tmp/x.c"\n}\nint main(){return 0;}',
        'iospec': {'typemap': {'x': 'int32'}},
        'tests': [{'name': 'case0', 'input': {'x': 1}, 'output': {'x': 2}}],
    }


def test_import_v51_wrapper_iospec_output_and_metadata():
    from app.main import validate_sample
    item = validate_sample(_v51_sample(), 1)
    assert item['test_protocol'] == 'exebench_io'
    assert item['test_compiler'] == 'g++-11 (Ubuntu 11.5.0) 11.5.0'
    assert item['test_compiler_version'] == '11.5.0'
    assert item['test_optimization'] == 'O2'
    assert item['assembly_emission'] == 'object'
    assert item['test_config_json']
    assert 'g++-11' in item['test_wrapper'] or item['test_wrapper']
    tests = json.loads(item['tests_json'])
    assert tests[0]['expected_output'] == {'x': 2}
    assert json.loads(item['real_iospec'])['typemap']['x'] == 'int32'


def test_import_v51_missing_output_reports_line_sample_case():
    from app.main import validate_sample
    sample = _v51_sample()
    sample['tests'] = [{'name': 'bad', 'input': {'x': 1}}]
    with pytest.raises(ValueError) as exc:
        validate_sample(sample, 7)
    msg = str(exc.value)
    assert 'Line 7' in msg and 'exebench_v51_1' in msg and 'case 0' in msg and 'expected' in msg


def test_import_v51_real_first_row():
    path = '../data/import/gcc_clang_c_validated_v5_1/exebench_gcc_11.5.0.jsonl'
    if not os.path.exists(path):
        pytest.skip('V5.1 dataset fixture not present')
    with open(path, encoding='utf-8') as fp:
        sample = json.loads(next(fp))
    from app.main import validate_sample
    item = validate_sample(sample, 1)
    assert item['test_protocol'] == 'exebench_io'
    assert item['native_compiler_command'] == 'gcc-11'
    assert item['test_compiler_command'] == 'g++-11'
    assert item['test_optimization'] == 'O0'
    assert len(json.loads(item['tests_json'])) == len(sample['tests'])


def test_strict_v51_io_comparison():
    assert diff_io({'a': 1.0}, {'a': 1.0 + 1e-10})
    assert not diff_io({'a': 1.0}, {'a': 1.1})
    assert not diff_io({'a': 1}, {'a': 1.0})       # Python JSON types differ
    assert not diff_io({'a': 1}, {'a': 1, 'b': 2})  # extra expected key
    assert not diff_io({'a': [1, 2]}, {'a': [1, 2, 3]})


def test_host_exebench_v51_reference_and_wrong_source():
    path = '../data/import/gcc_clang_c_validated_v5_1/exebench_gcc_11.5.0.jsonl'
    if not os.path.exists(path) or not shutil.which('g++-11'):
        pytest.skip('V5.1 fixture or g++-11 unavailable')
    from app.exebench import evaluate_exebench_host
    with open(path, encoding='utf-8') as fp:
        sample = json.loads(next(fp))
    kwargs = dict(native_compiler='/usr/bin/gcc-11', wrapper_compiler='/usr/bin/g++-11',
                  optimization='O0', test_optimization='O0',
                  test_config=sample.get('test_config') or {})
    good = evaluate_exebench_host(sample['reference_source'], sample['reference_source'],
                                  sample['dependencies'], sample['wrapper'],
                                  sample['tests'], **kwargs)
    assert good.status == 'TEST_PASS', good.error
    assert good.source_compile_success and good.compile_success
    assert good.tests_passed == len(sample['tests'])
    bad = evaluate_exebench_host('int num2str(void){return 0;}', sample['reference_source'],
                                 sample['dependencies'], sample['wrapper'],
                                 sample['tests'], **kwargs)
    assert bad.status != 'TEST_PASS'
    assert bad.tests_passed < len(sample['tests'])


def test_import_error_has_sample_and_case_fields():
    bad = json.dumps({'sample_id': 'bad_case', 'assembly': 'x',
                      'reference_source': 'int f(){}', 'test_protocol': 'exebench_io',
                      'wrapper': 'int main(){return 0;}',
                      'tests': [{'input': {'x': 1}}]}).encode()
    with TestClient(app) as client:
        r = client.post('/api/datasets/import',
                        data={'name': 'Bad Case', 'version': 'v1'},
                        files={'file': ('bad.jsonl', bad, 'application/jsonl')})
        assert r.status_code == 422
        detail = r.json()['detail']
        assert detail['line'] == 1
        assert detail['sample_id'] == 'bad_case'
        assert detail['case'] == 0
        assert 'expected' in detail['reason']


def test_import_more_than_500_rows_hits_batch_path():
    rows = []
    for i in range(501):
        rows.append(json.dumps({
            'sample_id': f'batch_{i}', 'assembly': 'ret',
            'reference_source': 'int f(void){return 1;}',
            'tests': [{'program': 'int main(void){return f()==1?0:1;}'}],
            'optimization': 'O0',
        }))
    raw = ('\n'.join(rows) + '\n').encode()
    with TestClient(app) as client:
        r = client.post('/api/datasets/import',
                        data={'name': 'Batch 501', 'version': 'v1'},
                        files={'file': ('batch.jsonl', raw, 'application/jsonl')})
        assert r.status_code == 201, r.text
        assert r.json()['sample_count'] == 501
        did = r.json()['dataset_id']
        assert client.delete(f'/api/datasets/{did}').status_code == 200
