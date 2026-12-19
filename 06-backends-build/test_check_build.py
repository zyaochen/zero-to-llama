"""Unit tests for check_build.py using synthetic system_info, CMakeCache.txt, and cpuinfo data."""

import builtins
import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import check_build as cb

SCRIPT = os.path.join(HERE, 'check_build.py')
LOGS = os.path.join(HERE, 'logs')

SAMPLE_CPUINFO = """\
processor\t: 0
vendor_id\t: GenuineIntel
model name\t: Synthetic Xeon
flags\t\t: fpu pni ssse3 avx avx2 f16c fma bmi2 avx512f avx512cd avx512vl avx512dq avx512bw avx512_vnni
bugs\t\t:
"""

SAMPLE_SYSINFO = (
    '0.04.030.569 I system_info: n_threads = 4 (n_threads_batch = 4) / 4 | '
    'CPU : SSE3 = 1 | SSSE3 = 1 | AVX = 1 | AVX2 = 1 | F16C = 1 | FMA = 1 | '
    'BMI2 = 1 | AVX512 = 1 | AVX512_VNNI = 0 | LLAMAFILE = 1 | OPENMP = 1 | REPACK = 1 | '
    'CUDA : ARCHS = 890 | USE_GRAPHS = 1 |'
)

SAMPLE_CACHE = """\
# Synthetic CMakeCache.txt
CMAKE_BUILD_TYPE:STRING=Debug
BUILD_SHARED_LIBS:BOOL=ON
GGML_NATIVE:BOOL=ON
GGML_BLAS:BOOL=ON
GGML_BACKEND_DL:BOOL=OFF
GGML_CUDA:BOOL=ON
GGML_VULKAN:BOOL=OFF
UNRELATED_VAR:STRING=ignored
"""


def run_main_capture(argv, flags_set=None):
    buf = io.StringIO()
    patchers = [
        mock.patch.object(sys, 'argv', argv),
        contextlib.redirect_stdout(buf),
    ]
    if flags_set is not None:
        patchers.append(mock.patch.object(cb, 'cpu_flags', return_value=flags_set))
    with contextlib.ExitStack() as stack:
        for p in patchers:
            stack.enter_context(p)
        rc = cb.main()
    return rc, buf.getvalue()


class ParseSysinfoTest(unittest.TestCase):
    def test_extracts_cpu_segment_only(self):
        info = cb.parse_sysinfo(SAMPLE_SYSINFO)
        self.assertEqual(info['SSE3'], 1)
        self.assertEqual(info['AVX512'], 1)
        self.assertEqual(info['AVX512_VNNI'], 0)
        self.assertEqual(info['LLAMAFILE'], 1)
        self.assertNotIn('ARCHS', info)
        self.assertNotIn('USE_GRAPHS', info)

    def test_bare_key_values_without_cpu_prefix(self):
        info = cb.parse_sysinfo('SSE3 = 1 | AVX2 = 0 | OPENMP = 1')
        self.assertEqual(info, {'SSE3': 1, 'AVX2': 0, 'OPENMP': 1})

    def test_fixture_sysinfo_log(self):
        path = os.path.join(LOGS, 'dl.sysinfo.txt')
        self.assertTrue(os.path.exists(path))
        with open(path, encoding='utf-8') as f:
            line = f.read().strip()
        info = cb.parse_sysinfo(line)
        self.assertEqual(info['AVX2'], 1)
        self.assertEqual(info['AVX512_BF16'], 1)
        self.assertEqual(info['REPACK'], 1)


class CpuFlagsTest(unittest.TestCase):
    def test_reads_flags_line_from_cpuinfo(self):
        fake_open = mock.mock_open(read_data=SAMPLE_CPUINFO)
        with mock.patch.object(builtins, 'open', fake_open):
            flags = cb.cpu_flags()
        self.assertIn('pni', flags)
        self.assertIn('avx2', flags)
        self.assertIn('avx512f', flags)
        self.assertIn('avx512_vnni', flags)
        self.assertNotIn('amx_int8', flags)

    def test_missing_cpuinfo_returns_empty_set(self):
        with mock.patch.object(builtins, 'open', side_effect=OSError('no /proc/cpuinfo')):
            self.assertEqual(cb.cpu_flags(), set())


class CacheParseTest(unittest.TestCase):
    def test_parses_cmake_cache_entries(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, 'CMakeCache.txt'), 'w', encoding='utf-8') as f:
                f.write(SAMPLE_CACHE)
            cc = cb.cache(d)
        self.assertEqual(cc['CMAKE_BUILD_TYPE'], 'Debug')
        self.assertEqual(cc['BUILD_SHARED_LIBS'], 'ON')
        self.assertEqual(cc['GGML_NATIVE'], 'ON')
        self.assertEqual(cc['GGML_BLAS'], 'ON')
        self.assertEqual(cc['GGML_CUDA'], 'ON')
        self.assertNotIn('UNRELATED_VAR', cc)

    def test_missing_cmake_cache_returns_empty(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(cb.cache(d), {})


class CrossCheckMainTest(unittest.TestCase):
    def test_no_args_returns_2(self):
        rc, out = run_main_capture(['check_build.py'], flags_set=set())
        self.assertEqual(rc, 2)
        self.assertIn('check_build.py', out)

    def test_missing_and_unused_flags_reported(self):
        # CPU has SSE3 + AVX + AVX2 + F16C, lacks AVX512 (missing avx512bw) and AMX_INT8
        have = {'pni', 'avx', 'avx2', 'f16c', 'avx512f', 'avx512cd', 'avx512vl', 'avx512dq'}
        # Binary compiled with AVX512=1 (MISSING avx512bw), AVX2=0 (UNUSED), F16C omitted (UNUSED)
        sysinfo = 'CPU : SSE3 = 1 | AVX = 1 | AVX2 = 0 | AVX512 = 1 | LLAMAFILE = 1 |'
        rc, out = run_main_capture(['check_build.py', '--sysinfo', sysinfo], flags_set=have)
        self.assertEqual(rc, 1)
        self.assertIn('opt LLAMAFILE = 1', out)
        self.assertIn('MISSING  AVX512 编进去了，这台 CPU 没有 avx512bw', out)
        self.assertIn('UNUSED   AVX2 这台 CPU 有，但编译时没打开', out)
        self.assertIn('UNUSED   F16C 这台 CPU 有，system_info 里没有这一项', out)
        self.assertIn('missing 1 unused 2', out)

    def test_clean_sysinfo_match_returns_0(self):
        have = {'pni', 'ssse3', 'avx', 'avx2', 'avx_vnni', 'amx_int8'}
        sysinfo = 'CPU : SSE3 = 1 | SSSE3 = 1 | AVX = 1 | AVX2 = 1 | OPENMP = 1 |'
        rc, out = run_main_capture(['check_build.py', '--sysinfo', sysinfo], flags_set=have)
        self.assertEqual(rc, 0)
        self.assertIn('opt OPENMP = 1', out)
        self.assertIn('missing 0 unused 0', out)

    def test_empty_cpu_flags_skips_missing_and_unused(self):
        sysinfo = 'CPU : SSE3 = 1 | AVX512 = 1 |'
        rc, out = run_main_capture(['check_build.py', '--sysinfo', sysinfo], flags_set=set())
        self.assertEqual(rc, 0)
        self.assertIn('missing 0 unused 0', out)

    def test_cmake_cache_notes_and_gpu_summary(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, 'CMakeCache.txt'), 'w', encoding='utf-8') as f:
                f.write(SAMPLE_CACHE)
            rc, out = run_main_capture(['check_build.py', d], flags_set=set())
        self.assertEqual(rc, 0)
        self.assertIn('build Debug shared ON native ON dl OFF gpu CUDA', out)
        self.assertIn('NOTE     CMAKE_BUILD_TYPE=Debug', out)
        self.assertIn('NOTE     GGML_NATIVE=ON', out)
        self.assertIn('NOTE     GGML_BLAS=ON', out)
        self.assertNotIn('GGML_BACKEND_DL=ON', out)

    def test_cmake_cache_release_backend_dl_suppresses_native_note(self):
        cache_txt = (
            'CMAKE_BUILD_TYPE:STRING=Release\n'
            'BUILD_SHARED_LIBS:BOOL=ON\n'
            'GGML_NATIVE:BOOL=ON\n'
            'GGML_BACKEND_DL:BOOL=ON\n'
        )
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, 'CMakeCache.txt'), 'w', encoding='utf-8') as f:
                f.write(cache_txt)
            rc, out = run_main_capture(['check_build.py', d], flags_set=set())
        self.assertEqual(rc, 0)
        self.assertIn('build Release shared ON native ON dl ON gpu none', out)
        self.assertNotIn('CMAKE_BUILD_TYPE', out)
        self.assertNotIn('GGML_NATIVE=ON', out)
        self.assertIn('NOTE     GGML_BACKEND_DL=ON', out)

    def test_build_dir_with_mocked_run_sysinfo(self):
        fake_proc = subprocess.CompletedProcess(
            args=['llama-completion'],
            returncode=0,
            stdout='',
            stderr=(
                'load_backend: loaded CPU backend from /opt/llama/libggml-cpu-haswell.so\n'
                'system_info: n_threads = 4 / 4 | CPU : SSE3 = 1 | AVX2 = 1 | REPACK = 1 |\n'
            ),
        )
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, 'CMakeCache.txt'), 'w', encoding='utf-8') as f:
                f.write('CMAKE_BUILD_TYPE:STRING=RelWithDebInfo\nGGML_BACKEND_DL:BOOL=ON\n')
            with mock.patch.object(subprocess, 'run', return_value=fake_proc):
                rc, out = run_main_capture(
                    ['check_build.py', d, os.path.join(d, 'dummy.gguf')],
                    flags_set={'pni', 'avx2'},
                )
        self.assertEqual(rc, 0)
        self.assertIn('loaded CPU <- libggml-cpu-haswell.so', out)
        self.assertIn('opt REPACK = 1', out)
        self.assertIn('missing 0 unused 0', out)


class CliTest(unittest.TestCase):
    def test_cli_no_args_exits_2(self):
        r = subprocess.run(
            [sys.executable, SCRIPT],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r.returncode, 2)
        self.assertIn('check_build.py', r.stdout)

    def test_cli_with_synthetic_build_dir(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, 'CMakeCache.txt'), 'w', encoding='utf-8') as f:
                f.write('CMAKE_BUILD_TYPE:STRING=Release\nGGML_METAL:BOOL=ON\n')
            r = subprocess.run(
                [sys.executable, SCRIPT, d],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('gpu METAL', r.stdout)
        self.assertIn('missing 0 unused 0', r.stdout)


if __name__ == '__main__':
    unittest.main()
