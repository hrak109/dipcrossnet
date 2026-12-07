import subprocess
import sys
import unittest
from pathlib import Path


class TestCLI(unittest.TestCase):
    def test_run_py_help_exits_cleanly(self):
        project_root = Path(__file__).resolve().parent.parent
        result = subprocess.run([sys.executable, str(project_root / "run.py"), "--help"], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0)
        self.assertIn("DipCrossNet", result.stdout)
