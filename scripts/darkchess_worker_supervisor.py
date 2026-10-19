#!/usr/bin/env python3
"""Keep one league worker alive independently of an interactive tool session."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from evaluate_darkchess_paragons import atomic_json

ROOT=Path(__file__).resolve().parents[1]
PYTHON=ROOT.parents[1]/'.venv/bin/python'


def stopped(folder, method):
    if (folder/'STOP').exists():return True
    directory=folder/'workers'/method
    worker=json.loads((directory/'worker.json').read_text())
    plan=worker.get('pretraining',{})
    if plan.get('status')=='paused' or worker.get('status')=='pretraining_paused':return True
    pause=directory/'STOP'
    if not pause.exists():return False
    # The pretraining marker blocks PPO, while allowing the offline phase.
    return not (plan and plan.get('status')!='complete'
        and pause.read_text().strip()=='pretraining:'+plan['id'])


def stalled(folder,method,started,limit,startup_limit=None):
    worker=json.loads((folder/'workers'/method/'worker.json').read_text())
    plan=worker.get('pretraining',{})
    if worker.get('status')!='pretraining' or not plan.get('progress'):return False
    path=Path(plan['progress'])
    modified=path.stat().st_mtime if path.exists() else 0
    if modified<started and startup_limit is not None:
        return time.time()-started>startup_limit
    heartbeat=max(started,modified)
    return time.time()-heartbeat>limit


def terminate(process):
    if process.poll() is not None:return
    try:os.killpg(process.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:process.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:os.killpg(process.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        process.wait()


def acquire_supervisor(lock,folder,method,watch=False):
    """A Slurm guardian can wait for an existing detached supervisor safely."""
    while True:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if not watch or stopped(folder,method):return False
            time.sleep(5)


def supervise(args):
    folder=args.state.resolve();directory=folder/'workers'/args.worker
    failures=0
    while not stopped(folder,args.worker):
        # Another manager may already be healthy. Wait without launching a
        # duplicate, or consuming a finite restart allowance.
        with (directory/'run.lock').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(5);continue
        started=time.time()
        command=[str(PYTHON),str(ROOT/'scripts/darkchess_shared_league.py'),'run',
            '--state',str(folder),'--worker',args.worker,'--steps',str(args.steps)]
        with (directory/'manager.out').open('a') as output:
            process=subprocess.Popen(command,cwd=ROOT,stdout=output,stderr=subprocess.STDOUT,
                                     start_new_session=True)
        atomic_json(directory/'supervisor.json',dict(pid=os.getpid(),worker=args.worker,
            manager_pid=process.pid,status='running',at=started,restarts=failures))
        print(json.dumps(dict(event='worker_supervised',worker=args.worker,manager_pid=process.pid)),flush=True)
        try:
            while process.poll() is None:
                if stopped(folder,args.worker):terminate(process);return 0
                if stalled(folder,args.worker,started,args.stall_seconds,args.startup_seconds):
                    print(json.dumps(dict(event='pretraining_stalled',worker=args.worker)),flush=True)
                    terminate(process);break
                time.sleep(5)
            code=process.wait()
        finally:terminate(process)
        if code==0:return 0  # Explicit stop or expert pause, never auto-override it.
        failures+=1
        atomic_json(directory/'supervisor.json',dict(pid=os.getpid(),worker=args.worker,
            status='retrying',returncode=code,at=time.time(),restarts=failures))
        print(json.dumps(dict(event='worker_restarting',worker=args.worker,returncode=code,
                              attempt=failures)),flush=True)
        time.sleep(min(60,2**min(failures,6)))
    return 0


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state',type=Path,required=True)
    parser.add_argument('--worker',choices=('baseline','reconstruction','branching'),required=True)
    parser.add_argument('--steps',type=int,default=1000000000000)
    parser.add_argument('--stall-seconds',type=int,default=600)
    parser.add_argument('--startup-seconds',type=int,default=600,
                        help='Initial grace for restoring large pretraining novelty ledgers')
    parser.add_argument('--daemon',action='store_true')
    parser.add_argument('--watch-existing',action='store_true')
    args=parser.parse_args();directory=args.state.resolve()/'workers'/args.worker
    if args.stall_seconds<60:parser.error('Stall timeout must be at least 60 seconds')
    if args.startup_seconds<60:parser.error('Startup timeout must be at least 60 seconds')
    with (directory/'supervisor.lock').open('a') as lock:
        if not acquire_supervisor(lock,args.state.resolve(),args.worker,args.watch_existing):
            print(json.dumps(dict(status='already_supervised',worker=args.worker)),flush=True);return 0
        if args.daemon:
            pid=os.fork()
            if pid:
                print(json.dumps(dict(supervisor_pid=pid,worker=args.worker)),flush=True);return 0
            os.setsid()
            output=os.open(directory/'supervisor.out',os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
            empty=os.open(os.devnull,os.O_RDONLY)
            os.dup2(empty,0);os.dup2(output,1);os.dup2(output,2);os.close(empty);os.close(output)
        def shutdown(signum,frame):raise KeyboardInterrupt()
        signal.signal(signal.SIGTERM,shutdown)
        try:return supervise(args)
        except KeyboardInterrupt:return 0


if __name__=='__main__':sys.exit(main())
