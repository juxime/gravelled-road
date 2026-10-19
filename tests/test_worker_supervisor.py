import json
import fcntl
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import darkchess_worker_supervisor as supervisor


class WorkerSupervisorTests(unittest.TestCase):
    def test_guardian_waits_without_duplicating_a_live_detached_supervisor(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);self.fixture(folder);path=folder/'supervisor.lock'
            with path.open('a') as owner,path.open('a') as watcher:
                fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.assertFalse(supervisor.acquire_supervisor(watcher,folder,'branching'))
                with patch.object(supervisor.time,'sleep',side_effect=lambda _:fcntl.flock(owner,fcntl.LOCK_UN)) as sleep:
                    self.assertTrue(supervisor.acquire_supervisor(watcher,folder,'branching',watch=True))
                sleep.assert_called_once_with(5)

    def fixture(self,folder):
        d=folder/'workers/branching';d.mkdir(parents=True)
        plan=dict(id='fresh',status='pending',progress=str(folder/'progress.json'))
        worker=dict(status='pretraining',pretraining=plan)
        (d/'worker.json').write_text(json.dumps(worker));(d/'STOP').write_text('pretraining:fresh\n')
        return d,worker

    def test_pretraining_marker_allows_training_but_expert_pause_and_real_stop_do_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);d,w=self.fixture(folder)
            self.assertFalse(supervisor.stopped(folder,'branching'))
            w['pretraining']['status']='paused';(d/'worker.json').write_text(json.dumps(w))
            self.assertTrue(supervisor.stopped(folder,'branching'))
            w['pretraining']['status']='pending';(d/'worker.json').write_text(json.dumps(w))
            (d/'STOP').write_text('user stop\n');self.assertTrue(supervisor.stopped(folder,'branching'))

    def test_watchdog_allows_initialization_before_rejecting_stale_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);self.fixture(folder)
            with patch.object(supervisor.time,'time',return_value=1000):
                self.assertFalse(supervisor.stalled(folder,'branching',900,600))
                self.assertTrue(supervisor.stalled(folder,'branching',0,600))

    def test_failed_worker_restarts_and_clean_stop_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);self.fixture(folder)
            args=SimpleNamespace(state=folder,worker='branching',steps=1000,stall_seconds=600)
            class Process:
                def __init__(self,pid,code):self.pid=pid;self.code=code
                def poll(self):return self.code
                def wait(self,**kwargs):return self.code
            with patch.object(supervisor.subprocess,'Popen',side_effect=[Process(11,-9),Process(12,0)]) as launch,\
                 patch.object(supervisor.time,'sleep'):
                self.assertEqual(supervisor.supervise(args),0)
            self.assertEqual(launch.call_count,2)
            for call in launch.call_args_list:
                self.assertTrue(call.kwargs['start_new_session'])
                self.assertEqual(call.args[0][-3:],['branching','--steps','1000'])

    def test_large_ledger_grace_ends_after_first_new_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);self.fixture(folder);progress=folder/'progress.json'
            progress.write_text('{}');os.utime(progress,(100,100))
            with patch.object(supervisor.time,'time',return_value=1000):
                self.assertFalse(supervisor.stalled(folder,'branching',200,600,3600))
                self.assertTrue(supervisor.stalled(folder,'branching',200,600,700))
                os.utime(progress,(300,300))
                self.assertTrue(supervisor.stalled(folder,'branching',200,600,3600))


if __name__=='__main__':unittest.main()
