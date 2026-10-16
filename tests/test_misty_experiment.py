"""Run using the isolated Misty venv after building misty_bridge.so."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from darkchess_misty_worker import Sessions, encode
from export_misty_imitation import export


class ImitationContractTests(unittest.TestCase):
    def test_export_rejects_missing_recurrent_observation(self):
        self.reject([dict(ply=0,teacher_action=877,legal_actions=[877]),
                     dict(ply=2,teacher_action=877,legal_actions=[877])],'recurrent')

    def test_export_rejects_target_outside_native_mask(self):
        self.reject([dict(ply=0,teacher_action=877,legal_actions=[878])],'Illegal teacher')

    def reject(self,rows,message):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'source';case=source/'trial';case.mkdir(parents=True)
            for row in rows:row.update(episode='test',color=1,observation=encode('?'*64,1,row['ply']))
            (case/'labels.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            with self.assertRaisesRegex(ValueError,message):export(source,Path(temp)/'dataset')

    def test_offturn_observation_is_retained_with_noop_and_no_target(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'source';case=source/'trial';case.mkdir(parents=True)
            rows=[dict(episode='test',color=1,ply=ply,observation=encode('?'*64,1,ply),
                teacher_action=877 if ply==0 else -100,legal_actions=[877] if ply==0 else []) for ply in range(2)]
            (case/'labels.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            target=Path(temp)/'dataset';export(source,target)
            data=np.load(target/'sequence_00000.npz')
            self.assertEqual(data['observations'].shape,(2,899))
            self.assertEqual(data['teacher'].tolist(),[877,-100])
            self.assertTrue(data['legal'][1,4672]);self.assertTrue((data['board_targets']==-100).all())

    def test_wire_rejects_extra_fields_and_invalid_fog(self):
        service=Sessions.__new__(Sessions)
        with self.assertRaises(ValueError):
            service.request(b'lane 1 1 0 -1 - - '+b'?'*64+b' 877:e2e4 extra-hidden-state')
        with self.assertRaises(ValueError):
            service.request(b'lane 1 1 0 -1 - - bad 877:e2e4')


class RustNativeIntegrationTests(unittest.TestCase):
    def test_rules_and_encoding_parity_with_native_referee(self):
        from check_misty_compatibility import check
        result=check(samples=100)
        self.assertTrue(result['visibility_and_moves_compatible'])
        self.assertTrue(result['encoding_compatible'])
        self.assertTrue(result['termination']['native_done'])
        self.assertFalse(result['termination']['misty_terminal'])

    def test_selected_move_uses_rust_belief_and_search_and_fog_only_labels(self):
        from misty_native import Native
        native=Native();game=native.lib.game_create()
        with tempfile.TemporaryDirectory() as temp:
            args=argparse.Namespace(stockfish=ROOT.parents[1]/'.deps/Stockfish-sf_8/src/stockfish',
                profile='v1.6',budget=.1,belief_cap=100000,seed=73,max_sessions=1,
                telemetry=Path(temp)/'telemetry.jsonl',labels=Path(temp)/'labels.jsonl')
            service=Sessions(args);legal=native.moves(game,1)
            wire=','.join(str(a)+':'+u for u,a in legal.items())
            answer=service.request(f'test 1 1 0 -1 - - {native.view(game,1)} {wire}'.encode())
            self.assertIn(int(answer),legal.values())
            report=json.loads(args.telemetry.read_text())
            self.assertTrue(report['rust']);self.assertTrue(report['rust_tree'])
            label=json.loads(args.labels.read_text())
            self.assertNotIn('board_targets',label);self.assertNotIn('fen',label)
            self.assertEqual(len(label['observation']),899)
            for session in service.sessions.values():session['strategy']._engine.close()
            service.output.close();service.labels.close()
        native.lib.bridge_free(game)


if __name__=='__main__':unittest.main()
