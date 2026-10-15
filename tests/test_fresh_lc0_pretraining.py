import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import pretrain_darkchess_fresh_lc0 as fresh


class FreshLc0Tests(unittest.TestCase):
    def test_stockfish_teacher_uses_native_uci_without_lc0_arguments(self):
        args=SimpleNamespace(engine=Path('/stockfish'),teacher='stockfish')
        self.assertEqual(fresh.teacher_command(args),['/stockfish'])

    def test_gpu_teacher_uses_one_position_buffers_and_same_policy_mode(self):
        args=SimpleNamespace(engine=Path('/cpu/lc0'),network=Path('/net.pb.gz'))
        command=fresh.teacher_command(args)
        self.assertEqual(command[0],'/cpu/lc0');self.assertIn('--backend=eigen',command)
        args.accelerated_engine=Path('/gpu/lc0');args.teacher_backend='cuda'
        command=fresh.teacher_command(args)
        self.assertEqual(command[:2],['/gpu/lc0','policyhead'])
        self.assertIn('--backend=cuda',command)
        self.assertIn('--backend-opts=max_batch=1,min_batch=1',command)

    def test_durable_context_exclusion_and_validation_regeneration(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);cache=folder/'old.jsonl'
            cache.write_text(json.dumps(dict(history='e2e4',fen='old'))+'\n')
            ledger=fresh.Ledger(folder/'contexts.jsonl',cache)
            self.assertFalse(ledger.reserve(fresh.context_key('e2e4','old'),'train'))
            self.assertTrue(ledger.reserve('new','train'))
            self.assertFalse(ledger.reserve('new','train'))
            self.assertTrue(ledger.reserve('heldout','validation:0'))
            self.assertTrue(ledger.reserve('heldout','validation:0'))
            self.assertFalse(ledger.reserve('heldout','validation:1'))
            self.assertFalse(ledger.reserve('heldout','train'))
            ledger.commit();ledger.close()
            with (folder/'contexts.jsonl').open('ab') as stream:stream.write(b'partial')
            ledger=fresh.Ledger(folder/'contexts.jsonl',cache)
            self.assertFalse(ledger.reserve('new','train'))
            ledger.close()
        self.assertNotEqual(fresh.context_key('a','same fen'),fresh.context_key('b','same fen'))

    def test_duplicate_games_keep_burn_in_but_no_policy_or_board_targets(self):
        class Engine:
            def play(self,board,*args,**kwargs):
                # Stable legal rollout for this test, independent of Lc0 install.
                return SimpleNamespace(move=sorted(board.legal_moves,key=lambda m:m.uci())[0])
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);cache=folder/'old.jsonl';cache.write_text('')
            ledger=fresh.Ledger(folder/'seen.jsonl',cache)
            native=fresh.Native()
            a,stats=fresh.generate_game(native,Engine(),ledger,11,0,'train',12)
            b,duplicate=fresh.generate_game(native,Engine(),ledger,11,0,'train',12)
            self.assertGreater(stats['fresh'],0);self.assertEqual(duplicate['fresh'],0)
            for original,repeated in zip(a,b):
                torch.testing.assert_close(original['observations'],repeated['observations'])
                self.assertEqual(repeated['observations'].shape[-1],899)
                self.assertTrue((repeated['teacher']==fresh.IGNORE).all())
                self.assertTrue((repeated['human']==fresh.IGNORE).all())
                self.assertTrue((repeated['board_targets']==fresh.IGNORE).all())
            ledger.close()

    def test_teacher_only_update_trains_recurrent_board_head_and_rejects_experts(self):
        torch.set_num_threads(1);torch.manual_seed(13)
        model=fresh.Student(hidden=8,layers=2,reconstruction=True)
        data=dict(observations=torch.randn(4,2,899),teacher=torch.tensor([[2,3]]*4),
            human=torch.full((4,2),fresh.IGNORE),legal=torch.ones(4,2,fresh.ACTIONS,dtype=torch.bool),
            board_targets=torch.full((4,2,64),2))
        optimizer=torch.optim.Adam(model.parameters(),lr=.0006)
        before=model.projections[0].weight.detach().clone()
        state,n,ce,aux=fresh.teacher_update(model,optimizer,data,None,.1)
        self.assertEqual(n,8);self.assertGreater(aux,0)
        self.assertFalse(torch.equal(before,model.projections[0].weight))
        self.assertGreater(float(model.reconstruction.weight.grad.abs().sum()),0)
        self.assertEqual(state.shape,(2,2,8))
        with torch.no_grad():
            _,full,_=model(torch.cat([data['observations'],data['observations']]))
            _,first,_=model(data['observations'])
            _,carried,_=model(data['observations'],first)
        torch.testing.assert_close(full,carried)
        data['human'][0,0]=2
        with self.assertRaisesRegex(ValueError,'evaluation-only'):
            fresh.teacher_update(model,optimizer,data,state,.1)

    def test_expert_guard_tracks_accuracy_and_confidence_separately(self):
        reference=dict(human_accuracy=.32,human_ce=2.5)
        self.assertFalse(fresh.expert_bad(reference,dict(human_accuracy=.315,human_ce=2.55)))
        self.assertTrue(fresh.expert_bad(reference,dict(human_accuracy=.299,human_ce=2.5)))
        self.assertTrue(fresh.expert_bad(reference,dict(human_accuracy=.33,human_ce=2.76)))

    def test_guard_stops_after_two_drops_and_returns_safe_weights(self):
        self.run_guard(False)

    def test_continue_until_target_crosses_time_limit_but_expert_guard_pauses_it(self):
        self.run_guard(True)

    def run_guard(self, persistent):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);source=folder/'start.bin'
            fresh.Student(hidden=8,layers=2,reconstruction=True).save_native(source)
            for name in ('engine','network','old.jsonl'):(folder/name).write_text('' if name.endswith('jsonl') else name)
            expert_folder=folder/'experts';expert_folder.mkdir()
            (expert_folder/'manifest.json').write_text(json.dumps(dict(sequences=[dict(split='validation',human_labels=1)])))
            seq=dict(observations=torch.randn(4,899),teacher=torch.tensor([2,3,2,3]),
                human=torch.full((4,),fresh.IGNORE),legal=torch.ones(4,fresh.ACTIONS,dtype=torch.bool),
                board_targets=torch.full((4,64),2))
            experts=[{**seq,'human':torch.tensor([2,3,2,3])}]
            expert_checks=[0]
            def metric(model, sequences, *unused):
                result=dict(teacher_ce=2.,teacher_accuracy=.2,teacher_n=4)
                if sequences is experts:
                    expert_checks[0]+=1
                    # Reference, initial check, then two consecutive regressions.
                    result.update(human_ce=2.,human_accuracy=.32 if expert_checks[0]<=2 else .28)
                return result
            args=SimpleNamespace(weights=source,experts=expert_folder,previous_cache=folder/'old.jsonl',
                engine=folder/'engine',network=folder/'network',folder=folder/'run',device='cpu',
                seed=1,seconds=1 if persistent else 100,batch_games=1,max_plies=4,validation_games=1,validate_labels=1,
                learning_rate=.0006,final_learning_rate=.0001,reconstruction_lambda=.1,
                expert_accuracy_drop=.02,expert_ce_increase=.1,expert_patience=2,target_accuracy=.8,
                continue_until_target=persistent)
            student=fresh.Student
            engine=SimpleNamespace(quit=lambda:None)
            clock=[0.]
            def game(*args,**kwargs):
                clock[0]+=2
                return [seq],dict(fresh=4,queries=4)
            with patch.object(fresh.chess.engine.SimpleEngine,'popen_uci',return_value=engine),\
                 patch.object(fresh,'load_sequences',return_value=experts),\
                 patch.object(fresh,'Student',side_effect=lambda **kw:student(hidden=8,layers=2,**kw)),\
                 patch.object(fresh,'score',side_effect=metric),\
                 patch.object(fresh,'generate_game',side_effect=game),\
                 patch.object(fresh.time,'monotonic',side_effect=lambda:clock[0]),\
                 patch('builtins.print'):
                fresh.train(args)
            result=json.loads((args.folder/'result.json').read_text())
            self.assertEqual(result['stop_reason'],'expert_consistency_guard')
            self.assertEqual(result['updates'],2)
            self.assertEqual(result['best_update'],0)
            self.assertEqual(result['sha256'],fresh.digest(source))
            self.assertEqual(result['head_sha256'],fresh.digest(Path(str(source)+'.recon')))
            self.assertFalse(result['target_reached'])
            self.assertEqual(result['status'],'paused' if persistent else 'complete')
            if persistent:self.assertGreater(result['elapsed_seconds'],args.seconds)
            progress=json.loads((args.folder/'progress.json').read_text())
            for elapsed in progress['phase_seconds'].values():
                self.assertGreaterEqual(elapsed,0)
                self.assertLessEqual(elapsed,progress['elapsed_seconds'])

    def test_target_returns_qualifying_model_even_when_old_checkpoint_has_lower_ce(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);source=folder/'start.bin'
            fresh.Student(hidden=8,layers=2,reconstruction=True).save_native(source)
            for name in ('engine','network','old.jsonl'):(folder/name).write_text('' if name.endswith('jsonl') else name)
            experts_folder=folder/'experts';experts_folder.mkdir()
            (experts_folder/'manifest.json').write_text(json.dumps(dict(sequences=[dict(split='validation',human_labels=1)])))
            seq=dict(observations=torch.randn(4,899),teacher=torch.tensor([2,3,2,3]),
                human=torch.full((4,),fresh.IGNORE),legal=torch.ones(4,fresh.ACTIONS,dtype=torch.bool),
                board_targets=torch.full((4,64),2))
            experts=[{**seq,'human':torch.tensor([2,3,2,3])}];checks=[0]
            def metric(model,sequences,*unused):
                if sequences is experts:return dict(human_accuracy=.32,human_ce=2.)
                checks[0]+=1
                return dict(teacher_ce=1. if checks[0]==1 else 2.,
                    teacher_accuracy=.2 if checks[0]==1 else .65,teacher_n=4)
            args=SimpleNamespace(weights=source,experts=experts_folder,previous_cache=folder/'old.jsonl',
                engine=folder/'engine',network=folder/'network',folder=folder/'run',device='cpu',
                seed=1,seconds=100,batch_games=1,max_plies=4,validation_games=1,validate_labels=1,
                learning_rate=.0006,final_learning_rate=.0001,reconstruction_lambda=.1,
                expert_accuracy_drop=.02,expert_ce_increase=.1,expert_patience=2,target_accuracy=.6,
                continue_until_target=True)
            student=fresh.Student
            with patch.object(fresh.chess.engine.SimpleEngine,'popen_uci',return_value=SimpleNamespace(quit=lambda:None)),\
                 patch.object(fresh,'load_sequences',return_value=experts),\
                 patch.object(fresh,'Student',side_effect=lambda **kw:student(hidden=8,layers=2,**kw)),\
                 patch.object(fresh,'score',side_effect=metric),\
                 patch.object(fresh,'generate_game',return_value=([seq],dict(fresh=4,queries=4))),\
                 patch('builtins.print'):
                fresh.train(args)
            result=json.loads((args.folder/'result.json').read_text())
            self.assertEqual(result['status'],'complete');self.assertTrue(result['target_reached'])
            self.assertEqual(result['best_update'],0);self.assertEqual(result['updates'],1)
            self.assertEqual(Path(result['weights']).name,'qualified.bin')
            self.assertNotEqual(result['sha256'],fresh.digest(args.folder/'best.bin'))
            self.assertGreaterEqual(result['selected_validation']['teacher']['teacher_accuracy'],.6)
            self.assertGreaterEqual(result['selected_validation']['fresh_pretraining_accuracy'],.6)


if __name__=='__main__':unittest.main()
