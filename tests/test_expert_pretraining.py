import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import chess
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import pretrain_darkchess_expert as expert


class ExpertTests(unittest.TestCase):
    def test_san_uses_native_moves_and_reports_ambiguity(self):
        board=chess.Board()
        native={m.uci():i for i,m in enumerate(board.pseudo_legal_moves)}
        self.assertEqual(expert.resolve_move(board,'e4',native).uci(),'e2e4')
        self.assertEqual(expert.resolve_move(board,'Nf3',native).uci(),'g1f3')
        self.assertEqual(expert.resolve_move(board,'N  1f3',native).uci(),'g1f3')
        with self.assertRaises(ValueError):expert.resolve_move(board,'Qh5',native)
        board=chess.Board('4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1')
        self.assertEqual(expert.resolve_move(board,'0-0',{'e1g1':1}).uci(),'e1g1')

    def test_rated_human_targets_exclude_weak_opponent_and_keep_match_folds(self):
        class Engine:
            def play(self,board,limit,root_moves):return SimpleNamespace(move=root_moves[0])
            def quit(self):pass
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);games=[]
            for i in range(5):
                games.append(dict(gameId=str(i),variant='Fog of War',white='strong',black='weak',
                    players=[dict(username='strong',rating=2300),dict(username='weak',rating=1500)],
                    moves=['e4','e5','Nf3','Nc6','Bc4','Bc5','R']))
            source=p/'games.json';source.write_text(json.dumps(dict(games=games)))
            binary=p/'engine';binary.write_bytes(b'engine');network=p/'net';network.write_bytes(b'network')
            args=SimpleNamespace(folder=p/'dataset',corpus=source,engine=binary,network=network,
                                 minimum_rating=2200,nodes=1,seed=73)
            with patch.object(chess.engine.SimpleEngine,'popen_uci',return_value=Engine()):expert.prepare(args)
            manifest=json.loads((p/'dataset/manifest.json').read_text())
            self.assertEqual(len(manifest['sequences']),5)
            self.assertEqual({r['player'] for r in manifest['sequences']},{'strong'})
            self.assertEqual(manifest['statistics']['unsupported_moves'],0)
            self.assertEqual(manifest['statistics']['recorded_terminations'],5)
            self.assertEqual({r['split'] for r in manifest['sequences']},{'train','validation'})
            rows=expert.load_sequences(manifest['sequences'][:2])
            data=expert.padded_batch(rows,'cpu')
            self.assertTrue((data['human'][1::2]==expert.IGNORE).all())
            self.assertEqual(data['observations'].shape[-1],899)
            args.folder=p/'both-seats';args.label_both_colors=True
            with patch.object(chess.engine.SimpleEngine,'popen_uci',return_value=Engine()):expert.prepare(args)
            manifest=json.loads((args.folder/'manifest.json').read_text())
            weak=[r for r in manifest['sequences'] if r['player']=='weak']
            self.assertEqual(len(weak),5)
            data=expert.load_sequences(weak)
            self.assertTrue(all((s['human']==expert.IGNORE).all() for s in data))
            self.assertTrue(all((s['teacher']!=expert.IGNORE).any() for s in data))

    def test_mixed_loss_weights_teacher_and_human_equally(self):
        logits=torch.zeros(1,1,expert.ACTIONS,requires_grad=True)
        logits.data[0,0,4]=2
        data=dict(human=torch.tensor([[3]]),teacher=torch.tensor([[4]]),
                  legal=torch.ones(1,1,expert.ACTIONS,dtype=torch.bool))
        mixed=expert.losses(logits,None,data,'mixed')[0]
        a=expert.losses(logits,None,data,'human')[0];b=expert.losses(logits,None,data,'teacher')[0]
        torch.testing.assert_close(mixed,.5*a+.5*b)

    def test_evaluation_metrics_match_independent_masked_counts_with_padding(self):
        torch.set_num_threads(1);torch.manual_seed(18)
        model=expert.Student(hidden=8,layers=2,reconstruction=True)
        sequences=[]
        for length in (5,2,35):
            legal=torch.zeros(length,expert.ACTIONS,dtype=torch.bool);legal[:,[2,3,4672]]=True
            teacher=torch.tensor([2,3]*18)[:length];teacher[1::3]=expert.IGNORE
            human=teacher.clone();human[::2]=expert.IGNORE
            board=torch.randint(0,7,(length,64));board[:,::3]=expert.IGNORE
            sequences.append(dict(observations=torch.randn(length,899),legal=legal,teacher=teacher,
                                  human=human,board_targets=board))
        result=expert.evaluate(model,sequences,2,'cpu')
        sums=dict(human_ce=0.,teacher_ce=0.,human_correct=0,teacher_correct=0,human_n=0,teacher_n=0,
                  reconstruction_ce=0.,hidden_n=0,pieces=0,piece_correct=0,occupancy_correct=0)
        with torch.no_grad():
            for seq in sequences:
                logits,_,head=model(seq['observations'].unsqueeze(1))
                logits=logits[:,0].masked_fill(~seq['legal'],-1e9);head=head[:,0]
                for key in ('human','teacher'):
                    valid=seq[key]!=expert.IGNORE;n=int(valid.sum())
                    sums[key+'_n']+=n
                    if n:
                        sums[key+'_ce']+=float(expert.F.cross_entropy(logits[valid],seq[key][valid],reduction='sum'))
                        sums[key+'_correct']+=int((logits.argmax(-1)[valid]==seq[key][valid]).sum())
                hidden=seq['board_targets']!=expert.IGNORE;truth=seq['board_targets'][hidden]
                sums['hidden_n']+=int(hidden.sum());sums['pieces']+=int((truth>0).sum())
                sums['reconstruction_ce']+=float(expert.F.cross_entropy(head[hidden],truth,reduction='sum'))
                sums['piece_correct']+=int(((truth>0)&(head.argmax(-1)[hidden]==truth)).sum())
                sums['occupancy_correct']+=int((((1-head.softmax(-1)[...,0])[hidden]>=.5)==(truth>0)).sum())
        for key in ('human','teacher'):
            self.assertAlmostEqual(result[key+'_ce'],sums[key+'_ce']/sums[key+'_n'],places=5)
            self.assertEqual(result[key+'_accuracy'],sums[key+'_correct']/sums[key+'_n'])
        for metric,total,count in (('reconstruction_ce','reconstruction_ce','hidden_n'),
                                   ('hidden_piece_recall','piece_correct','pieces'),
                                   ('occupancy_accuracy','occupancy_correct','hidden_n')):
            self.assertAlmostEqual(result[metric],sums[total]/sums[count],places=5)
        for seq in sequences:
            seq['teacher'].fill_(expert.IGNORE);seq['human'].fill_(expert.IGNORE)
            seq['board_targets'].fill_(expert.IGNORE)
        empty=expert.evaluate(model,sequences,2,'cpu')
        self.assertTrue(all(value==0 for value in empty.values()))
        sequences[0]['teacher'][0]=4
        with self.assertRaisesRegex(ValueError,'legal-action'):
            expert.evaluate(model,sequences,2,'cpu')


if __name__=='__main__':unittest.main()
