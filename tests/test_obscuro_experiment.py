import json
from pathlib import Path
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
NODE=ROOT.parents[1]/'.deps/node/bin/node'
sys.path.insert(0,str(ROOT/'scripts'))

class ObscuroContractTests(unittest.TestCase):
    def probe(self,rows):
        result=subprocess.run([str(NODE),str(ROOT/'scripts/obscuro_probe.mjs')],
          input=''.join(json.dumps(r)+'\n' for r in rows),capture_output=True,text=True,check=True)
        return [json.loads(l) for l in result.stdout.splitlines()]

    def test_native_visibility_and_legal_actions(self):
        from check_obscuro_compatibility import check
        result=check(100)
        self.assertTrue(result['compatible'],str(result['mismatches'][:3]))

    def test_native_king_exposure_ends_the_hypothetical_game(self):
        row=self.probe([dict(fen='4k3/8/8/8/8/8/8/r4K2 b - - 1 1')])[0]
        self.assertEqual(row['result'],dict(outcome='win',winnerId='black',reason='native-king-exposure'))

    def test_hidden_board_fields_and_inactive_requests_are_rejected(self):
        base=dict(command='choose',color=1,ply=0,view='?'*64,own_ply=-1,legal=[dict(uci='e2e4',action=877)])
        rows=[dict(command='validate',request=base)]
        for key in ('fen','actual_board','board_targets','opponent_move'):
            rows.append(dict(command='validate',request={**base,key:'forbidden'}))
        rows.append(dict(command='validate',request={**base,'ply':1}))
        result=self.probe(rows);self.assertTrue(result[0]['valid'])
        self.assertTrue(all('error' in r for r in result[1:]))

    def test_pawn_double_push_cannot_cross_an_unseen_blocker(self):
        row=self.probe([dict(fen='4k3/8/8/8/6R1/7b/7P/4K3 w - - 0 1')])[0]
        self.assertNotIn('h2h4',row['moves']);self.assertNotIn('h2h3',row['moves'])
        self.assertEqual(row['views']['white'][23],'?')

    def test_actual_position_survives_full_recurrent_belief_history(self):
        result=subprocess.run([str(NODE),str(ROOT/'tests/obscuro_belief_history.mjs')],capture_output=True,text=True,check=True)
        data=json.loads(result.stdout.splitlines()[-1]);self.assertEqual(data['observed_plies'],8)
        self.assertEqual(data['truth_survived'],8)

if __name__=='__main__':unittest.main()
