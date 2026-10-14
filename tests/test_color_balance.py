from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]


class ColorBalanceTests(unittest.TestCase):
    def test_visibility_only_safety_and_color_curriculum(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary=Path(tmp)/"test"
            subprocess.run(["gcc","-std=c11","-O2","-DPUFFER_HEADLESS","-I.","-Isrc",
                            "tests/test_darkchess_color.c","-lm","-o",str(binary)],cwd=ROOT,check=True)
            subprocess.run([str(binary)],cwd=ROOT,check=True)


if __name__=="__main__":
    unittest.main()
