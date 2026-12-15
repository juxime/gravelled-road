"""Network expansion must retain the old recurrent policy before training."""
from array import array
import ctypes
import hashlib
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from widen_darkchess_policy import widen


class WidenTests(unittest.TestCase):
    def test_recurrent_outputs_and_value_preserved_across_resets(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "infer.c"
            source.write_text('#include "src/puffercpu.c"\n'
                'void sequence(const char* path,int h,int layers,int steps,float* obs,float* out){'
                'Weights* w=load_weights(path);int sizes[]={4673};'
                'PufferNet* p=make_puffernet(w,1,899,h,layers,sizes,1);'
                'for(int t=0;t<steps;t++){if(t%11==0){float done=1;mingru_zero_term(p->mingru,&done);}'
                'linear(p->encoder,obs+t*899);mingru(p->mingru,p->encoder->output);'
                'linear(p->decoder,p->mingru->output);memcpy(out+t*4674,p->decoder->output,4674*sizeof(float));}'
                'free_puffernet(p);free(w);}\n')
            library = root / "infer.so"
            subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-I", str(ROOT), str(source), "-lm", "-o", str(library)], check=True)
            native = ctypes.CDLL(str(library))
            native.sequence.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float)]
            hidden, layers, steps = 16, 3, 35
            rng = random.Random(41)
            values = array("f", (rng.uniform(-0.1, 0.1) for _ in range(hidden*(899+4674)+layers*3*hidden*hidden)))
            old = root / "old.bin"; old.write_bytes(values.tobytes())
            before = hashlib.sha256(old.read_bytes()).hexdigest()
            obs = (ctypes.c_float * (steps*899))(*(rng.uniform(-1, 1) for _ in range(steps*899)))
            reference = (ctypes.c_float * (steps*4674))()
            native.sequence(str(old).encode(), hidden, layers, steps, obs, reference)
            for width in (16, 32, 64):
                with self.subTest(width=width):
                    target = root / f"wide{width}.bin"
                    report = widen(old, target, hidden, layers, width)
                    self.assertEqual(report["parameters"], width*(899+4674)+layers*3*width*width)
                    actual = (ctypes.c_float * (steps*4674))()
                    native.sequence(str(target).encode(), width, layers, steps, obs, actual)
                    self.assertLess(max(abs(a-b) for a,b in zip(reference, actual)), 1e-6)
                    self.assertEqual(widen(old, target, hidden, layers, width), report)
                    if width > hidden:
                        with self.assertRaisesRegex(ValueError, "different widened"):
                            widen(old, target, hidden, layers, width, seed=74)
            self.assertEqual(hashlib.sha256(old.read_bytes()).hexdigest(), before)
            with self.assertRaises(ValueError): widen(old, root/"bad.bin", hidden, layers, 8)


if __name__ == "__main__":
    unittest.main()
