from pathlib import Path
import os
import subprocess
import sys
import tempfile
import unittest


class SQLiteExampleTests(unittest.TestCase):
    def test_offline_lifecycle(self):
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, "-B", "-m", "examples.sqlite_index"],
                cwd=Path(__file__).resolve().parents[1],
                env={**os.environ, "TMPDIR": folder},
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(list(Path(folder).iterdir()), [])
        self.assertEqual(result.stdout.splitlines(), [
            "First pass vectors saved: 1",
            "Retry vectors saved: 0",
            "Keywords only: ['parts']",
            "Hybrid: ['guide', 'parts']",
            "guide Fix a bike at bench 2",
            "Optional advice: Recommendation(recommendation='answer', supporting_ids=('guide',))",
            "Old evidence after correction: []",
            "guide Fix a bike at bench 3",
            "Evidence after removal: []",
            "Fresh search: []",
        ])
