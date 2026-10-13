"""Exercise Slurm continuation control without submitting jobs."""
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SweepJobTests(unittest.TestCase):
    script_name = "darkchess_continue.sbatch"
    state_name = "darkchess_continuous"
    trainer_name = "puffer_darkchess"
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "build").mkdir()
        (self.root / "bin").mkdir()
        (self.root / "logs" / self.state_name).mkdir(parents=True)
        self.script("build/test_darkchess_cuda", "exit 0")
        self.script("bin/scontrol", 'printf "%s\\n" "$*" >> requeues')

    def script(self, path, content):
        target = self.root / path
        target.write_text("#!/usr/bin/env bash\n" + content + "\n")
        target.chmod(0o755)

    def start(self, content, extra_env=None):
        self.script("build/" + self.trainer_name, 'if [[ "$1" == train ]]; then exit 0; fi\nprintf "%s\\n" "$*" > arguments\n' + content)
        env = dict(os.environ, SLURM_SUBMIT_DIR=str(self.root), SLURM_JOB_ID="12345",
                   PATH=str(self.root / "bin") + os.pathsep + os.environ["PATH"])
        if extra_env: env.update(extra_env)
        process = subprocess.Popen(["bash", str(ROOT / "scripts" / self.script_name)],
                                   env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   text=True, start_new_session=True)
        self.addCleanup(lambda: self.cleanup_process(process))
        return process

    @staticmethod
    def cleanup_process(process):
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()
        if process.stdout: process.stdout.close()
        if process.stderr: process.stderr.close()

    def ready(self):
        deadline = time.monotonic() + 3
        while not (self.root / "ready").exists():
            if time.monotonic() > deadline: self.fail("Mock trainer did not start")
            time.sleep(0.02)

    def test_success_requeues_same_job_with_unlimited_resume(self):
        p = self.start("exit 0")
        out, err = p.communicate(timeout=3)
        self.assertEqual(p.returncode, 0, (out, err))
        self.assertEqual((self.root / "requeues").read_text(), "requeue 12345\n")
        args = (self.root / "arguments").read_text()
        self.assertIn("--sweep.max_runs=0", args)
        self.assertIn(f"--sweep.resume_dir=logs/{self.state_name}/darkchess", args)

    def test_failure_stops_without_requeue(self):
        p = self.start("exit 7")
        p.communicate(timeout=3)
        self.assertEqual(p.returncode, 7)
        self.assertFalse((self.root / "requeues").exists())

    def test_stop_file_stops_without_requeue(self):
        p = self.start(f"touch logs/{self.state_name}/STOP\nexit 0")
        p.communicate(timeout=3)
        self.assertEqual(p.returncode, 0)
        self.assertFalse((self.root / "requeues").exists())

    def test_warning_drains_and_requeues(self):
        p = self.start("trap 'exit 0' USR1\ntouch ready\nwhile true; do sleep 0.05; done")
        self.ready()
        p.send_signal(signal.SIGUSR1)
        p.wait(timeout=3)
        self.assertEqual(p.returncode, 0)
        self.assertEqual((self.root / "requeues").read_text(), "requeue 12345\n")

    def test_cancel_does_not_requeue(self):
        p = self.start("touch ready\nwhile true; do sleep 0.05; done")
        self.ready()
        p.send_signal(signal.SIGTERM)
        p.wait(timeout=3)
        self.assertEqual(p.returncode, 143)
        self.assertFalse((self.root / "requeues").exists())


class SelfplaySweepJobTests(SweepJobTests):
    script_name = "darkchess_selfplay.sbatch"
    state_name = "darkchess_selfplay"
    trainer_name = "puffer_darkchess_selfplay"

    def setUp(self):
        super().setUp()
        self.script("build/test_darkchess_selfplay_cuda", "exit 0")
        (self.root / "scripts").mkdir()
        (self.root / "scripts/prepare_darkchess_selfplay.py").write_text(
            "for i in range(8): print('--selfplay.mock'+str(i)+'=1')\n")

    def test_worker_step_exits_without_requeuing_allocation(self):
        p = self.start("exit 0", {"DARKCHESS_REQUEUE": "0",
                                  "DARKCHESS_SWEEP_MAX_SECONDS": "7200"})
        out, err = p.communicate(timeout=3)
        self.assertEqual(p.returncode, 0, (out, err))
        self.assertFalse((self.root / "requeues").exists())
        self.assertIn("--sweep.max_seconds=7200", (self.root / "arguments").read_text())

    def test_worker_warning_drains_without_requeuing_allocation(self):
        p = self.start("trap 'exit 0' USR1\ntouch ready\nwhile true; do sleep 0.05; done",
                       {"DARKCHESS_REQUEUE": "0"})
        self.ready()
        p.send_signal(signal.SIGUSR1)
        p.wait(timeout=3)
        self.assertEqual(p.returncode, 0)
        self.assertFalse((self.root / "requeues").exists())

    def test_invalid_worker_duration_fails_before_starting(self):
        p = self.start("exit 0", {"DARKCHESS_SWEEP_MAX_SECONDS": "0"})
        p.communicate(timeout=3)
        self.assertEqual(p.returncode, 2)
        self.assertFalse((self.root / "arguments").exists())


class ParagonSweepJobTests(SelfplaySweepJobTests):
    script_name = "darkchess_paragons.sbatch"
    state_name = "darkchess_paragons"
    trainer_name = "puffer_darkchess_paragons"

    def setUp(self):
        super().setUp()
        (self.root / "scripts/qualify_darkchess_paragons.py").write_text("pass\n")
        (self.root / "scripts/darkchess_paragons.py").write_text(
            "import os,sys\n"
            "duration=sys.argv[2].split('=',1)[1]\n"
            "os.execv('./build/puffer_darkchess_paragons', ['puffer_darkchess_paragons', 'sweep', "
            "'--sweep.max_runs=0', '--sweep.resume_dir=logs/darkchess_paragons/darkchess', "
            "'--sweep.max_seconds='+duration])\n")


if __name__ == "__main__":
    unittest.main()
