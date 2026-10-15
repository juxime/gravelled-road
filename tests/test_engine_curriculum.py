import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import darkchess_engine_curriculum as curriculum


def report(games,wins):
    white=wins//2;black=wins-white
    return dict(games=games,wins=wins,draws=0,losses=games-wins,
        white=[white,0,games//2-white],black=[black,0,games//2-black],invalids=0,engine_errors=0)


class EngineCurriculumTests(unittest.TestCase):
    def fixture(self,folder):
        settings=dict(adaptive=True,level=0,move_probability=.1,share=.1,increment=.1,
            threshold=.9,probe_games=128,confirmation_games=512,history=[],
            curriculum_file=str(folder/'engine-curriculum.txt'),depth=1,nodes=64,skill=0)
        state=dict(seed=73,pool=['unchanged-neural-opponents'],version=10,engine_opponent=settings)
        (folder/'registry.json').write_text(json.dumps(state))
        weights=folder/'policy.bin';weights.write_bytes(b'policy00')
        worker=dict(method='baseline',seed=73,checks=4,total_steps=100)
        return state,worker,weights

    def test_gate_requires_balanced_valid_complete_games_and_counts_draws_as_nonwins(self):
        self.assertTrue(curriculum.passes(report(128,116),128,.9))
        self.assertFalse(curriculum.passes(report(128,115),128,.9))
        for key,value in [('engine_errors',1),('invalids',1),('games',126),('white',[116,0,0])]:
            row=report(128,116);row[key]=value
            self.assertFalse(curriculum.passes(row,128,.9))
        self.assertFalse(curriculum.passes({},128,.9))

    def test_any_learner_success_advances_shared_advice_once_without_changing_neural_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state,worker,weights=self.fixture(folder)
            with patch.object(curriculum,'evaluate',side_effect=[report(128,116),report(512,462)]) as evaluate:
                result=curriculum.check(folder,worker,state,weights)
            self.assertEqual(result['status'],'advanced')
            self.assertNotEqual(evaluate.call_args_list[0].args[-1],evaluate.call_args_list[1].args[-1])
            updated=json.loads((folder/'registry.json').read_text());settings=updated['engine_opponent']
            self.assertEqual(settings['move_probability'],.2);self.assertEqual(settings['share'],.1)
            self.assertEqual(updated['pool'],state['pool']);self.assertEqual(updated['version'],10)
            self.assertEqual((folder/'engine-curriculum.txt').read_text(),'1 0.10000000 0.20000000\n')
            # A second learner qualifying against the old level cannot double-advance.
            worker['method']='reconstruction'
            with patch.object(curriculum,'evaluate',side_effect=[report(128,116),report(512,462)]):
                result=curriculum.check(folder,worker,state,weights)
            self.assertEqual(result['status'],'level_already_changed')
            self.assertEqual(json.loads((folder/'registry.json').read_text())['engine_opponent']['level'],1)

    def test_failed_probe_skips_confirmation_and_failed_confirmation_cannot_advance(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state,worker,weights=self.fixture(folder)
            with patch.object(curriculum,'evaluate',return_value=report(128,100)) as evaluate:
                self.assertEqual(curriculum.check(folder,worker,state,weights)['status'],'not_qualified')
            self.assertEqual(evaluate.call_count,1)
            with patch.object(curriculum,'evaluate',side_effect=[report(128,116),report(512,450)]):
                self.assertEqual(curriculum.check(folder,worker,state,weights)['status'],'not_qualified')
            self.assertEqual(json.loads((folder/'registry.json').read_text())['engine_opponent']['level'],0)

    def test_engine_failure_preserves_training_and_disabled_or_maximum_does_no_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state,worker,weights=self.fixture(folder)
            with patch.object(curriculum,'evaluate',side_effect=ValueError('failed')):
                self.assertEqual(curriculum.check(folder,worker,state,weights)['status'],'evaluation_failed')
            state['engine_opponent']['move_probability']=1
            with patch.object(curriculum,'evaluate') as evaluate:
                self.assertIsNone(curriculum.check(folder,worker,state,weights));evaluate.assert_not_called()

    def test_sixty_percent_qualification_freezes_latest_baseline_and_restarts_at_ten(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state,worker,weights=self.fixture(folder)
            settings=state['engine_opponent']
            settings.update(cycle_enabled=True,cycle=0,move_probability=.6,skill_increment=2)
            (folder/'workers/baseline').mkdir(parents=True)
            (folder/'workers/baseline/worker.json').write_text(json.dumps(dict(latest_weights=str(weights),total_steps=321)))
            (folder/'registry.json').write_text(json.dumps(state))
            with patch.object(curriculum,'evaluate',side_effect=[report(128,116),report(512,462)]),\
                 patch('darkchess_shared_league.publish') as publish:
                result=curriculum.check(folder,worker,state,weights)
            self.assertEqual(result['status'],'cycle_restarted')
            updated=json.loads((folder/'registry.json').read_text())
            active=updated['engine_opponent']
            self.assertEqual((active['cycle'],active['skill'],active['move_probability']),(1,2,.1))
            self.assertEqual(active['foundation']['steps'],321)
            self.assertEqual(Path(active['foundation']['weights']).read_bytes(),weights.read_bytes())
            self.assertEqual(updated['pool'],state['pool'])
            self.assertEqual((folder/'engine-curriculum.txt').read_text(),'1 0.10000000 0.10000000 2 1\n')
            publish.assert_called_once()
            self.assertTrue((folder/'workers/baseline/RESTART_ENGINE').exists())
            # A stale concurrent confirmation cannot create another cycle.
            with patch.object(curriculum,'evaluate',side_effect=[report(128,116),report(512,462)]),\
                 patch('darkchess_shared_league.publish'):
                self.assertEqual(curriculum.check(folder,worker,state,weights)['status'],'level_already_changed')

    def test_cycle_caps_at_sixty_and_preserves_foundation_until_next_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state,worker,weights=self.fixture(folder)
            state['engine_opponent'].update(cycle_enabled=True,cycle=1,move_probability=.55,skill=2,
                foundation={'id':'old'})
            (folder/'registry.json').write_text(json.dumps(state))
            with patch.object(curriculum,'evaluate',side_effect=[report(128,116),report(512,462)]),\
                 patch('darkchess_shared_league.publish'):
                curriculum.check(folder,worker,state,weights)
            active=json.loads((folder/'registry.json').read_text())['engine_opponent']
            self.assertEqual(active['move_probability'],.6)
            self.assertEqual(active['foundation'],{'id':'old'})
            self.assertEqual(active['skill'],2)

    def test_evaluation_freezes_difficulty_even_if_training_has_hot_reload_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state,worker,weights=self.fixture(folder);settings=state['engine_opponent']
            for name in ('engine','evaluator'):
                path=folder/name;path.write_bytes(name.encode())
                settings[name]=str(path);settings[name+'_sha256']=curriculum.digest(path)
            with patch.dict(curriculum.os.environ,DARKCHESS_ENGINE_CURRICULUM_FILE='live-settings'),\
                 patch.object(curriculum.subprocess,'run') as run:
                run.return_value.stdout=json.dumps(report(128,116))
                curriculum.evaluate(settings,weights,128,73)
            environment=run.call_args.kwargs['env']
            self.assertNotIn('DARKCHESS_ENGINE_CURRICULUM_FILE',environment)
            self.assertEqual(environment['DARKCHESS_ENGINE_MOVE_PROBABILITY'],'0.1')


if __name__=='__main__':unittest.main()
