import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from darkchess_tensorboard import ScalarWriter,consume


class LiveBranchingTests(unittest.TestCase):
    def test_sweep_profiles_are_not_silently_mixed(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary=Path(tmp)/'test'
            subprocess.run(['gcc','-std=c11','-O2','tests/test_branching_sweep_resume.c',
                            '-lm','-o',str(binary)],cwd=ROOT,check=True)
            subprocess.run([str(binary)],cwd=ROOT,check=True)

    def test_complete_game_and_information_state_cloning(self):
        with tempfile.TemporaryDirectory() as tmp:
            binary=Path(tmp)/'test'
            subprocess.run(['gcc','-std=c11','-O2','-DPUFFER_HEADLESS','-I.','-Isrc',
                            'tests/test_darkchess_branch_clone.c','-lm','-o',str(binary)],cwd=ROOT,check=True)
            subprocess.run([str(binary)],cwd=ROOT,check=True)

    def test_tensorboard_stream_handles_partial_lines(self):
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);path=folder/'metrics.jsonl'
            first=json.dumps({'wall_time':100,'metrics':{'agent_steps':10,'branch/consumed':3}})+'\n'
            second=json.dumps({'wall_time':101,'metrics':{'agent_steps':20,'branch/consumed':4}})+'\n'
            path.write_text(first+second[:12])
            writer=ScalarWriter(folder/'events')
            offset=consume(path,writer)
            self.assertEqual(offset,len(first))
            with path.open('a') as stream:stream.write(second[12:])
            offset=consume(path,writer,offset)
            self.assertEqual(offset,len(first+second))
            writer.close()
            events=EventAccumulator(str(folder/'events')).Reload().Scalars('branch/consumed')
            self.assertEqual([(e.step,e.value) for e in events],[(10,3),(20,4)])


if __name__=='__main__':
    unittest.main()
