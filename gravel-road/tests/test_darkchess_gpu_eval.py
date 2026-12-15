"""Run with PUFFER_CUDA_TESTS=1 inside a single-GPU allocation."""
from array import array
import ctypes
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_darkchess_paragons as matches


@unittest.skipUnless(os.environ.get("PUFFER_CUDA_TESTS") == "1", "requires an allocated CUDA device")
class GpuEvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.probe = cls.root / "probe"
        subprocess.run(["/usr/local/cuda/bin/nvcc", "-std=c++17", "-O3", "-arch=sm_90", "--fmad=false",
                        str(ROOT / "tests/darkchess_gpu_probe.cu"), "-lcublas", "-o", str(cls.probe)], check=True)
        bridge = cls.root / "cpu.c"
        bridge.write_text('#include "src/puffercpu.c"\n'
            'void sequence(const char* path,int h,int layers,int dim,int batch,int steps,float* obs,float* out){'
            'Weights* w=load_weights(path);int sizes[]={4673};'
            'PufferNet* p=make_puffernet(w,batch,dim,h,layers,sizes,1);'
            'for(int t=0;t<steps;t++){if(t%7==0)memset(p->mingru->state,0,layers*batch*h*sizeof(float));'
            'linear(p->encoder,obs+t*batch*dim);mingru(p->mingru,p->encoder->output);'
            'linear(p->decoder,p->mingru->output);memcpy(out+t*batch*4674,p->decoder->output,batch*4674*sizeof(float));}'
            'free_puffernet(p);free(w);}\n')
        library = cls.root / "cpu.so"
        subprocess.run(["gcc", "-O3", "-shared", "-fPIC", "-I", str(ROOT), str(bridge), "-lm", "-o", str(library)], check=True)
        cls.cpu = ctypes.CDLL(str(library))
        cls.cpu.sequence.argtypes = [ctypes.c_char_p] + [ctypes.c_int]*5 + [ctypes.POINTER(ctypes.c_float)]*2
        cls.cpu_match = cls.root / "cpu_match"
        subprocess.run(["gcc", "-std=c11", "-O3", "-DPUFFER_HEADLESS", "-D_POSIX_C_SOURCE=200809L", "-fopenmp",
                        "-I", str(ROOT), "-I", str(ROOT / "src"), str(ROOT / "scripts/evaluate_darkchess_league.c"),
                        "-lm", "-o", str(cls.cpu_match)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def model(self, tag, hidden, layers, dim, zero=False):
        path = self.root / f"{tag}.bin"
        rng = random.Random(83)
        count = hidden*(dim+4674) + layers*3*hidden*hidden
        scale = 0.15 / math.sqrt(hidden)
        values = array("f", (0 if zero else rng.uniform(-scale, scale) for _ in range(count)))
        path.write_bytes(values.tobytes())
        return path

    def test_recurrent_logits_values_and_resets_match_cpu(self):
        for hidden, layers, dim, batch in [(16, 2, 899, 3), (64, 4, 901, 5), (128, 3, 901, 2), (512, 4, 899, 3)]:
            with self.subTest(hidden=hidden, layers=layers, dim=dim):
                path = self.model(f"sequence-{hidden}", hidden, layers, dim)
                steps = 16
                rng = random.Random(59)
                obs = array("f", (rng.uniform(-1, 1) for _ in range(steps*batch*dim)))
                source, target = self.root / "obs.bin", self.root / "logits.bin"
                source.write_bytes(obs.tobytes())
                subprocess.run([str(self.probe), str(path), str(hidden), str(layers), str(batch), str(steps), str(source), str(target)], check=True)
                gpu = array("f"); gpu.frombytes(target.read_bytes())
                reference = (ctypes.c_float * (steps*batch*4674))()
                self.cpu.sequence(str(path).encode(), hidden, layers, dim, batch, steps,
                                  (ctypes.c_float * len(obs)).from_buffer(obs), reference)
                self.assertEqual(len(gpu), len(reference))
                error = max(abs(a-b) for a,b in zip(gpu, reference))
                self.assertLess(error, 3e-6)

    def test_mixed_shapes_encodings_full_archive_and_partial_batch(self):
        opponents = []
        for i in range(10):
            h, layers, dim = (8, 1, 899) if i % 2 else (16, 2, 901)
            path = self.model(f"opponent-{i}", h, layers, dim, zero=True)
            opponents.append({"paragon_id": f"p{i:04d}", "run_id": str(i), "hidden": h, "layers": layers,
                              "weights": str(path), "weights_sha256": matches.digest(path)})
        manifest = self.root / "manifest.json"
        matches.atomic_json(manifest, matches.make_manifest(opponents, "p0009", max_plies=60))
        candidate = opponents[1]["weights"]
        for games in (4, 258):
            with self.subTest(games=games), patch.object(matches, "BINARY", self.cpu_match):
                cpu = matches.evaluate(candidate, 8, 1, manifest, games, 73, 4, self.root/"cpu.json")
                gpu = matches.evaluate(candidate, 8, 1, manifest, games, 73, 4, self.root/"gpu.json", backend="cuda")
                self.assertEqual(gpu["backend"], "cuda_fp32")
                self.assertEqual(gpu["gpu_offset"], 0)
                self.assertEqual(gpu["opponents"], cpu["opponents"])
                self.assertEqual(gpu["total_games"], games*10)
                self.assertEqual(gpu["minimum_score"], 0.5)

    def test_real_archive_scores_and_corrupt_policy_rejection(self):
        registry = json.loads((ROOT/"logs/darkchess_paragons/registry.json").read_text())
        manifest = self.root / "real.json"
        matches.atomic_json(manifest, matches.make_manifest(registry["paragons"], registry["hero_id"]))
        hero = next(p for p in registry["paragons"] if p["paragon_id"] == registry["hero_id"])
        for tag, path, hidden in [("hero", hero["weights"], hero["hidden"]),
                                  ("wide", str(Path(hero["weights"]).with_name("training_format2_h512.bin")), 512)]:
            with self.subTest(policy=tag), patch.object(matches, "BINARY", self.cpu_match):
                cpu = matches.evaluate(path, hidden, hero["layers"], manifest, 32, 9751, 4, self.root/"real-cpu.json")
                gpu = matches.evaluate(path, hidden, hero["layers"], manifest, 32, 9751, 4, self.root/"real-gpu.json", backend="cuda")
                for a, b in zip(cpu["opponents"], gpu["opponents"]):
                    self.assertAlmostEqual(a["score"], b["score"], delta=1/32)
                    self.assertEqual(b["invalids"], 0)
                self.assertEqual(gpu["hero_score"], 0.5)
        bad = self.root / "bad.bin"; bad.write_bytes(b"short")
        with self.assertRaises(subprocess.CalledProcessError):
            matches.evaluate(bad, 8, 1, manifest, 2, 73, 1, self.root/"bad.json", backend="cuda")
        path = self.model("nonfinite", 8, 1, 899)
        values = array("f"); values.frombytes(path.read_bytes()); values[0] = float("nan"); path.write_bytes(values.tobytes())
        with self.assertRaises(subprocess.CalledProcessError):
            matches.evaluate(path, 8, 1, manifest, 2, 73, 1, self.root/"bad-nan.json", backend="cuda")


if __name__ == "__main__":
    unittest.main()
