"""Unit tests for sched_parse.py covering .log/.log.gz parsing, node counts, and CLI execution."""

import contextlib
import gzip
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
import sched_parse

SCRIPT = os.path.join(HERE, 'sched_parse.py')
LOGS = os.path.join(HERE, 'logs')

SYNTH_LOG = """\
preamble line before any split
## SPLIT #0: graph 0 (small)
  node #  0 (GET_ROWS)
  node #  2 (MUL_MAT)
## SPLIT #0: graph 1 (largest, with skipped view indices 1, 3, 5)
  node #  0 (GET_ROWS)
  node #  2 (RMS_NORM)
  node #  4 (MUL_MAT)
  node #  6 (MUL_MAT)
  node #  7 (ADD)
## SPLIT #0: graph 2 (truncated tail)
  node #  0 (GET_ROWS)
"""


def run_main_capture(argv):
    buf = io.StringIO()
    with mock.patch.object(sys, 'argv', argv), contextlib.redirect_stdout(buf):
        sched_parse.main()
    return buf.getvalue()


class LoadTest(unittest.TestCase):
    def test_load_plain_and_gzip_identical(self):
        with tempfile.TemporaryDirectory() as d:
            plain = os.path.join(d, 'sample.log')
            gz = os.path.join(d, 'sample.log.gz')
            with open(plain, 'w', encoding='utf-8') as f:
                f.write(SYNTH_LOG)
            with gzip.open(gz, 'wt', encoding='utf-8') as f:
                f.write(SYNTH_LOG)

            self.assertEqual(sched_parse.load(plain), SYNTH_LOG)
            self.assertEqual(sched_parse.load(gz), SYNTH_LOG)

    def test_load_replaces_invalid_utf8(self):
        with tempfile.TemporaryDirectory() as d:
            plain = os.path.join(d, 'bad.log')
            with open(plain, 'wb') as f:
                f.write(b'ok \xff\xfe end\n')
            text = sched_parse.load(plain)
            self.assertIn('ok ', text)
            self.assertIn('�', text)
            self.assertIn(' end', text)


class ParseMainTest(unittest.TestCase):
    def test_synthetic_plain_and_gz_node_counts(self):
        with tempfile.TemporaryDirectory() as d:
            plain = os.path.join(d, 'sched.log')
            gz = os.path.join(d, 'sched.log.gz')
            with open(plain, 'w', encoding='utf-8') as f:
                f.write(SYNTH_LOG)
            with gzip.open(gz, 'wt', encoding='utf-8') as f:
                f.write(SYNTH_LOG)

            for path in (plain, gz):
                out = run_main_capture(['sched_parse.py', path])
                lines = out.strip().splitlines()
                self.assertEqual(lines[0], 'graphs printed 3')
                self.assertEqual(
                    lines[1],
                    'largest graph: listed 5, max idx 7, total nodes 8, views 3',
                )
                self.assertTrue(lines[2].startswith('MUL_MAT 2'))
                for token in ('GET_ROWS 1', 'RMS_NORM 1', 'ADD 1'):
                    self.assertIn(token, lines[2])

    def test_no_split_markers_prints_zero_graphs(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'empty.log')
            with open(path, 'w', encoding='utf-8') as f:
                f.write('no splits here\n')
            out = run_main_capture(['sched_parse.py', path])
            self.assertEqual(out.strip(), 'graphs printed 0')

    def test_missing_arg_exits_with_doc(self):
        with mock.patch.object(sys, 'argv', ['sched_parse.py']), self.assertRaises(SystemExit) as ctx:
            sched_parse.main()
        self.assertIn('sched_parse.py', str(ctx.exception))


class FixtureLogsTest(unittest.TestCase):
    def test_sched_log_gz_fixture(self):
        path = os.path.join(LOGS, 'sched.log.gz')
        self.assertTrue(os.path.exists(path), f'missing fixture: {path}')
        out = run_main_capture(['sched_parse.py', path])
        lines = out.strip().splitlines()
        self.assertEqual(lines[0], 'graphs printed 17')
        self.assertEqual(
            lines[1],
            'largest graph: listed 653, max idx 988, total nodes 989, views 336',
        )
        self.assertIn('MUL_MAT 197', lines[2])
        self.assertIn('FLASH_ATTN 28', lines[2])
        self.assertNotIn('SOFT_MAX', lines[2])

    def test_sched_nofa_log_gz_fixture(self):
        path = os.path.join(LOGS, 'sched_nofa.log.gz')
        self.assertTrue(os.path.exists(path), f'missing fixture: {path}')
        out = run_main_capture(['sched_parse.py', path])
        lines = out.strip().splitlines()
        self.assertEqual(lines[0], 'graphs printed 14')
        self.assertEqual(
            lines[1],
            'largest graph: listed 737, max idx 1128, total nodes 1129, views 392',
        )
        self.assertIn('MUL_MAT 253', lines[2])
        self.assertIn('SOFT_MAX 28', lines[2])
        self.assertIn('CONT 28', lines[2])
        self.assertNotIn('FLASH_ATTN', lines[2])


class CliTest(unittest.TestCase):
    def test_cli_plain_log(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, 'run.log')
            with open(path, 'w', encoding='utf-8') as f:
                f.write(SYNTH_LOG)
            r = subprocess.run(
                [sys.executable, SCRIPT, path],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn('graphs printed 3', r.stdout)
            self.assertIn(
                'largest graph: listed 5, max idx 7, total nodes 8, views 3',
                r.stdout,
            )

    def test_cli_gzip_fixture(self):
        path = os.path.join(LOGS, 'sched.log.gz')
        r = subprocess.run(
            [sys.executable, SCRIPT, path],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn('graphs printed 17', r.stdout)
        self.assertIn('total nodes 989, views 336', r.stdout)

    def test_cli_no_args_exits_nonzero(self):
        r = subprocess.run(
            [sys.executable, SCRIPT],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('sched_parse.py', r.stderr)


if __name__ == '__main__':
    unittest.main()
