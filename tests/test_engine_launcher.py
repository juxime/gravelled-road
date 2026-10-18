import hashlib,json
from pathlib import Path
import sys,tempfile,unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import train_darkchess_engine as launch


class EngineLauncherTests(unittest.TestCase):
    def test_disabled_ppo_slot_exits_before_engine_or_gpu_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);worker=folder/'workers/branching';worker.mkdir(parents=True)
            (folder/'registry.json').write_text(json.dumps(dict(ppo_enabled_workers=['reconstruction'])))
            with patch.object(sys,'argv',['launcher','train','--selfplay.checkpoint_callback_state='+str(worker)]),patch.object(launch.os,'execve') as execute:
                launch.main()
            execute.assert_not_called()
            self.assertTrue((worker/'STOP').exists())

    def test_only_opponent_curriculum_overrides_original_ppo_arguments(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);worker=folder/'workers/baseline';worker.mkdir(parents=True)
            settings=dict(id='stockfish8',share=.05,nodes=64,depth=1,skill=0,move_probability=.1)
            for name in ('engine','trainer'):
                p=folder/name;p.write_bytes(name.encode());settings[name]=str(p)
                settings[name+'_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
            (folder/'registry.json').write_text(json.dumps(dict(engine_opponent=settings)))
            (worker/'worker.json').write_text('{}')
            args=['train','--selfplay.checkpoint_callback_state='+str(worker),
                '--train.learning_rate=0.0006','--train.reconstruction_lambda=0.1',
                '--env.random_opponent_percent=0','--env.bot_policy=1']
            with patch.object(sys,'argv',['launcher',*args]),patch.object(launch.os,'chdir'),patch.object(launch.os,'execve') as execute:
                launch.main()
            binary,command,environment=execute.call_args.args
            self.assertEqual(binary,settings['trainer']);self.assertEqual(command[1:1+len(args)],args)
            self.assertEqual(command[-5:],['--env.random_opponent_percent=0.05','--env.bot_policy=3','--env.engine_move_probability=0.1','--env.engine_skill=0','--env.engine_neural_fallback=0'])
            self.assertEqual(environment['DARKCHESS_ENGINE'],settings['engine'])
            Path(settings['engine']).write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):launch.configuration(args)

    def test_saved_exploration_overrides_an_old_manager_at_the_exec_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);worker=folder/'workers/reconstruction';worker.mkdir(parents=True)
            settings=dict(id='stockfish8',share=.4,opening_share=.1,opening_moves=15,
                nodes=64,depth=1,skill=0,move_probability=.4,cycle_enabled=True,foundation={'id':'fixed'})
            for name in ('engine','trainer'):
                p=folder/name;p.write_bytes(name.encode());settings[name]=str(p)
                settings[name+'_sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
            (folder/'registry.json').write_text(json.dumps(dict(engine_opponent=settings)))
            (worker/'worker.json').write_text(json.dumps(dict(entropy_coefficient=.001)))
            args=['train','--selfplay.checkpoint_callback_state='+str(worker),
                '--train.entropy_schedule=power_law','--train.learning_rate=0.0009',
                '--train.reconstruction_lambda=0.1']
            with patch.object(sys,'argv',['launcher',*args]),patch.object(launch.os,'chdir'),patch.object(launch.os,'execve') as execute:
                launch.main()
            command=execute.call_args.args[1]
            effective=dict(arg[2:].split('=',1) for arg in command[2:])
            self.assertEqual(effective['train.entropy_schedule'],'constant')
            self.assertEqual(effective['train.ent_coef'],'0.001')
            self.assertEqual(effective['train.anneal_ent_coef'],'0')
            self.assertEqual(effective['vec.engine_sparring_share'],'0.4')
            self.assertEqual(effective['vec.engine_opening_share'],'0.1')
            self.assertEqual(effective['train.learning_rate'],'0.0009')
            self.assertEqual(effective['train.reconstruction_lambda'],'0.1')
            runtime=json.loads((worker/'engine-runtime.json').read_text())
            self.assertEqual(runtime['entropy_coefficient'],.001)


if __name__=='__main__':unittest.main()
