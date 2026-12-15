"""Exercise Slurm continuation control without submitting jobs."""
import fcntl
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
                   SLURM_GPUS_ON_NODE="1", SLURM_CPUS_PER_TASK="8",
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
        (self.root / "scripts/qualify_darkchess_paragons.py").write_text(
            "import pathlib,sys\npathlib.Path('qualification_args').write_text(' '.join(sys.argv[1:]))\n")
        (self.root / "scripts/darkchess_paragons.py").write_text(
            "import os,sys\n"
            "options=dict(arg[2:].split('=',1) for arg in sys.argv[2:])\n"
            "os.environ['MOCK_DRAIN_FILE']=options.get('drain-file','unused')\n"
            "os.execv('./build/puffer_darkchess_paragons', ['puffer_darkchess_paragons', 'sweep', "
            "'--sweep.max_runs=0', '--sweep.resume_dir=logs/darkchess_paragons/darkchess', "
            "'--sweep.max_seconds='+options['max-seconds'], '--sweep.gpus='+options['gpus'], '--train.gpus=1'])\n")

    def test_six_gpu_allocation_uses_six_independent_trials(self):
        p = self.start('printf "%s" "$OMP_NUM_THREADS" > omp_threads\nexit 0',
                       {"SLURM_GPUS_ON_NODE": "6", "SLURM_CPUS_PER_TASK": "48"})
        out, err = p.communicate(timeout=3)
        self.assertEqual(p.returncode, 0, (out, err))
        self.assertIn("--sweep.gpus=6", (self.root / "arguments").read_text())
        self.assertIn("--train.gpus=1", (self.root / "arguments").read_text())
        self.assertEqual((self.root / "qualification_args").read_text(), "--gpus=6 --teacher=paired")
        self.assertEqual((self.root / "omp_threads").read_text(), "8")

    def test_warning_during_qualification_does_not_start_training(self):
        (self.root / "scripts/qualify_darkchess_paragons.py").write_text(
            "import pathlib,time\npathlib.Path('ready').touch()\ntime.sleep(0.15)\n")
        p = self.start("exit 0")
        self.ready()
        p.send_signal(signal.SIGUSR1)
        p.wait(timeout=3)
        self.assertEqual(p.returncode, 0)
        self.assertFalse((self.root / "arguments").exists())
        self.assertEqual((self.root / "requeues").read_text(), "requeue 12345\n")

    def check_persistent_warning(self, requeue):
        p = self.start('touch ready\nwhile [[ ! -f "$MOCK_DRAIN_FILE" ]]; do sleep 0.02; done\nexit 0',
                       {"DARKCHESS_REQUEUE": str(requeue)})
        self.ready()
        p.send_signal(signal.SIGUSR1)
        p.wait(timeout=3)
        self.assertEqual(p.returncode, 0)
        self.assertEqual((self.root / "requeues").exists(), bool(requeue))
        self.assertEqual(len(list((self.root / "logs/darkchess_paragons").glob("drain-*"))), 1)

    def test_warning_drains_and_requeues(self):
        self.check_persistent_warning(1)

    def test_worker_warning_drains_without_requeuing_allocation(self):
        self.check_persistent_warning(0)

    def test_dispatch_budget_respects_actual_allocation_end(self):
        p = self.start("exit 0", {"DARKCHESS_ALLOCATION_END_EPOCH": str(int(time.time()) + 6000),
                                  "DARKCHESS_SWEEP_MAX_SECONDS": "84300"})
        p.communicate(timeout=3)
        self.assertEqual(p.returncode, 0)
        option = next(arg for arg in (self.root / "arguments").read_text().split()
                      if arg.startswith("--sweep.max_seconds="))
        seconds = int(option.split("=")[1])
        self.assertGreater(seconds, 3800)
        self.assertLessEqual(seconds, 3900)

    def test_parallel_trials_require_enough_allocated_resources(self):
        for env in ({"SLURM_GPUS_ON_NODE": "6", "SLURM_CPUS_PER_TASK": "8"},
                    {"SLURM_GPUS_ON_NODE": "1", "SLURM_CPUS_PER_TASK": "48", "DARKCHESS_SWEEP_GPUS": "6"},
                    {"DARKCHESS_SWEEP_GPUS": "0"}):
            with self.subTest(env=env):
                p = self.start("exit 0", env)
                p.communicate(timeout=3)
                self.assertEqual(p.returncode, 2)
                self.assertFalse((self.root / "qualification_args").exists())
                self.assertFalse((self.root / "arguments").exists())

    def test_migration_qualifies_then_waits_for_existing_sweep(self):
        for stop in (False, True):
            with self.subTest(stop=stop):
                for name in ("qualification_args", "arguments", "requeues"):
                    (self.root / name).unlink(missing_ok=True)
                with (self.root / "logs" / self.state_name / "sweep.lock").open("w") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    p = self.start("exit 0", {"DARKCHESS_LOCK_WAIT_SECONDS": "3"})
                    deadline = time.monotonic() + 3
                    while not (self.root / "qualification_args").exists():
                        if time.monotonic() > deadline: self.fail("Qualification did not finish")
                        time.sleep(0.01)
                    self.assertIsNone(p.poll())
                    self.assertFalse((self.root / "arguments").exists())
                    if stop:
                        (self.root / "logs" / self.state_name / "STOP").touch()
                    fcntl.flock(lock, fcntl.LOCK_UN)
                out, err = p.communicate(timeout=3)
                self.assertEqual(p.returncode, 0, (out, err))
                self.assertEqual((self.root / "arguments").exists(), not stop)
                self.assertEqual((self.root / "requeues").exists(), not stop)


class HolderStepTests(unittest.TestCase):
    def run_holder(self, remaining):
        from datetime import datetime, timezone
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "scripts").mkdir(); (root / "bin").mkdir()
            (root / "logs/darkchess_paragons").mkdir(parents=True)
            script = root / "scripts/run_darkchess_paragons_holder.sh"
            script.write_text((ROOT / "scripts/run_darkchess_paragons_holder.sh").read_text())
            end = datetime.fromtimestamp(time.time() + remaining, timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
            control = root / "bin/scontrol"
            control.write_text(f'#!/bin/bash\nprintf "JobId=12345 EndTime={end}\\n"\n')
            control.chmod(0o755)
            run = root / "bin/srun"
            run.write_text('#!/bin/bash\nprintf "%s\\n" "$*" > step-arguments\n'
                'printf "%s %s %s\\n" "$DARKCHESS_REQUEUE" "$DARKCHESS_TEACHER_MODE" "$DARKCHESS_SWEEP_MAX_SECONDS" > step-env\n'
                'touch logs/darkchess_paragons/STOP\n')
            run.chmod(0o755)
            env = dict(os.environ, SLURM_JOB_ID="12345", PATH=str(root / "bin") + os.pathsep + os.environ["PATH"])
            result = subprocess.run(["bash", str(script)], env=env, text=True, capture_output=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            return (root / "step-arguments").read_text(), (root / "step-env").read_text()

    def test_uses_one_day_six_gpu_step_without_requeuing_holder(self):
        args, env = self.run_holder(7 * 86400)
        for value in ("--jobid=12345", "--gres=gpu:6", "--cpus-per-task=48", "--mem=144G", "--time=1440", "--exact", "--exclusive"):
            self.assertIn(value, args)
        self.assertEqual(env.strip(), "0 paired 84300")

    def test_step_duration_never_exceeds_parent_allocation(self):
        args, env = self.run_holder(7200)
        minutes = int(next(arg for arg in args.split() if arg.startswith("--time=")).split("=")[1])
        self.assertLess(minutes, 120)
        self.assertGreater(minutes, 115)
        seconds = int(env.split()[-1])
        self.assertGreater(seconds, 4900)
        self.assertLessEqual(seconds, 4980)


if __name__ == "__main__":
    unittest.main()
