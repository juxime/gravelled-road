import concurrent.futures
import configparser
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import darkchess_shared_league as shared
import darkchess_shared_resumer as resumer
from evaluate_darkchess_paragons import atomic_json,digest


class SharedLeagueTests(unittest.TestCase):
    def test_mandatory_baseline_uses_one_older_slot_across_seeds_and_promotions(self):
        archive=[dict(id=f'b{i}',method='branching' if i==0 else 'reconstruction') for i in range(20)]
        anchor=dict(id='baseline_final',method='baseline',mandatory_pool_member=True,exclude_from_recent=True)
        archive.append(anchor)
        for generation in range(5):
            for seed in range(12):
                pool=shared.select_pool(archive,seed)
                recent=list(reversed([b for b in archive if not b.get('exclude_from_recent')][-4:]))
                self.assertEqual(pool[:4],recent)
                self.assertEqual(len({b['id'] for b in pool}),8)
                self.assertIn(anchor,pool[4:])
                self.assertEqual({b['method'] for b in pool},set(shared.METHODS))
            archive.append(dict(id=f'new{generation}',method='reconstruction'))

    def test_promotion_keeps_mandatory_baseline_and_publishes_exactly_eight_slots(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state=self.fixture(folder)
            anchor=dict(id='baseline_final',method='baseline',weights=str(folder/'anchor.bin'),
                sha256='anchor',mandatory_pool_member=True,exclude_from_recent=True)
            state['archive'].append(anchor)
            state['pool']=[b['id'] for b in shared.select_pool(state['archive'],state['pool_seed'])]
            atomic_json(folder/'registry.json',state)
            weights=folder/'new.bin';weights.write_bytes(b'new reconstruction')
            probe,confirmation=self.reports(weights,state)
            shared.commit_promotion(folder,state,self.worker('reconstruction'),weights,probe,confirmation)
            current=shared.load(folder);self.assertIn(anchor['id'],current['pool'])
            self.assertEqual(len(current['pool']),8)
            ini=configparser.ConfigParser();ini.read(folder/'training_pool.ini')
            slots=[s for s in ini.sections() if s.startswith('opponent.')]
            self.assertEqual(len(slots),8)
            self.assertEqual({ini[s]['bot_id'] for s in slots},set(current['pool']))

    def test_immutable_transition_copy_can_be_retried_after_interrupted_handoff(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);source=folder/'source.bin';target=folder/'saved.bin'
            source.write_bytes(b'weights');Path(str(source)+'.recon').write_bytes(b'head')
            expected=shared.snapshot_file(source,target)
            self.assertEqual(shared.snapshot_file(source,target),expected)
            source.write_bytes(b'different')
            with self.assertRaisesRegex(ValueError,'different weights'):shared.snapshot_file(source,target)

    def test_completed_offline_phase_stays_held_when_ppo_slot_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state=self.fixture(folder)
            state['ppo_enabled_workers']=['reconstruction'];atomic_json(folder/'registry.json',state)
            directory=folder/'workers/branching';directory.mkdir(parents=True)
            old=folder/'old.bin';old.write_bytes(b'old checkpoint')
            source=folder/'pretrained.bin';source.write_bytes(b'pretrained weights')
            Path(str(source)+'.recon').write_bytes(b'head')
            result=folder/'result.json'
            atomic_json(result,dict(status='complete',weights=str(source),sha256=digest(source),updates=2))
            plan=dict(id='held',result=str(result),entropy_epoch=2)
            worker=self.worker('branching');worker.update(latest_weights=str(old),pretraining=plan,pool_version=0,trainer='native')
            atomic_json(directory/'worker.json',worker);(directory/'STOP').write_text('pretraining:held\n')
            shared.complete_pretraining(folder,'branching',plan)
            self.assertTrue((directory/'STOP').exists())
            saved=json.loads((directory/'worker.json').read_text())
            self.assertEqual(saved['pretraining']['status'],'complete')
            self.assertEqual(Path(saved['latest_weights']).read_bytes(),source.read_bytes())

    def test_engine_foundation_follows_latest_frozen_reconstruction_only(self):
        state=dict(engine_opponent=dict(follow_frozen_method='reconstruction'),archive=[
            dict(id='r1',method='reconstruction',weights='r1.bin',sha256='r1'),
            dict(id='r2',method='reconstruction',weights='r2.bin',sha256='r2'),
            dict(id='b3',method='baseline',weights='b3.bin',sha256='b3')])
        shared.refresh_sparring_foundation(state)
        self.assertEqual(state['engine_opponent']['foundation']['id'],'r2')
        state['archive'].append(dict(id='r4',method='reconstruction',weights='r4.bin',sha256='r4'))
        shared.refresh_sparring_foundation(state)
        self.assertEqual(state['engine_opponent']['foundation']['id'],'r4')

    def test_pretraining_failure_records_actual_pid_and_exit_code(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);self.fixture(folder);directory=folder/'workers/branching';directory.mkdir(parents=True)
            plan=dict(id='fresh',result=str(folder/'missing.json'),command=['fake-trainer'],cwd=str(folder))
            worker=self.worker('branching');worker.update(pretraining=plan,status='ready')
            atomic_json(directory/'worker.json',worker)
            process=SimpleNamespace(pid=1234,wait=lambda:-9)
            with patch.object(shared.subprocess,'Popen',return_value=process):
                with self.assertRaises(shared.subprocess.CalledProcessError):
                    shared.complete_pretraining(folder,'branching',plan)
            saved=json.loads((directory/'worker.json').read_text())
            self.assertEqual(saved['pid'],1234);self.assertEqual(saved['pretraining_pid'],1234)
            self.assertEqual(saved['status'],'pretraining_failed');self.assertEqual(saved['pretraining_returncode'],-9)

    def test_accuracy_handoff_requires_both_scores_and_expert_consistency(self):
        plan=dict(minimum_teacher_accuracy=.6,minimum_fresh_labels=2048)
        result=dict(status='complete',target_reached=True,stop_reason='target_accuracy',
            expert_reference=dict(human_accuracy=.3,human_ce=3.),selected_validation=dict(
                teacher=dict(teacher_accuracy=.61),fresh_pretraining_accuracy=.62,
                fresh_pretraining_n=2100,expert_consistent=True,expert=dict(human_accuracy=.3,human_ce=3.)))
        self.assertTrue(shared.pretraining_handoff_passes(result,plan))
        for key,value in [('teacher',dict(teacher_accuracy=.59)),('fresh_pretraining_accuracy',.59),
                ('fresh_pretraining_n',100),('expert_consistent',False),('expert',dict(human_accuracy=.25,human_ce=3.))]:
            changed=copy.deepcopy(result);changed['selected_validation'][key]=value
            self.assertFalse(shared.pretraining_handoff_passes(changed,plan))
        for key,value in [('status','paused'),('stop_reason','time_limit'),('target_reached',False)]:
            self.assertFalse(shared.pretraining_handoff_passes({**result,key:value},plan))

    def test_expert_stop_holds_learner_without_returning_to_ppo(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);self.fixture(folder);directory=folder/'workers/branching';directory.mkdir(parents=True)
            result=folder/'result.json';atomic_json(result,dict(status='paused',stop_reason='expert_consistency_guard'))
            plan=dict(id='gated',result=str(result),minimum_teacher_accuracy=.6)
            worker=self.worker('branching');worker.update(pretraining=plan,status='pretraining')
            atomic_json(directory/'worker.json',worker);(directory/'STOP').write_text('pretraining:gated\n')
            self.assertFalse(shared.complete_pretraining(folder,'branching',plan))
            held=json.loads((directory/'worker.json').read_text())
            self.assertEqual(held['status'],'pretraining_paused')
            self.assertEqual(held['latest_weights'],worker['latest_weights'])
            self.assertEqual(held['total_steps'],worker['total_steps'])
            self.assertTrue((directory/'STOP').exists())

    def test_fresh_pretraining_continuation_preserves_ppo_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);self.fixture(folder)
            directory=folder/'workers/branching';directory.mkdir(parents=True)
            old=folder/'old.bin';old.write_bytes(b'latest PPO weights')
            Path(str(old)+'.recon').write_bytes(b'old head')
            source=folder/'pretrained.bin';source.write_bytes(b'fresh teacher weights')
            Path(str(source)+'.recon').write_bytes(b'new head')
            result=folder/'result.json'
            atomic_json(result,dict(status='complete',weights=str(source),sha256=digest(source),updates=20))
            plan=dict(id='fresh-test',result=str(result),entropy_epoch=999,preserve_worker_history=True)
            worker=self.worker('branching');worker.update(latest_weights=str(old),pretraining=plan,
                pool_version=0,trainer='native',algorithm='reconstruction',variant='pretrained_reconstruction',
                reconstruction_lambda=.1,entropy_schedule_epoch=4320,total_steps=12582912,runs=1,
                last_evaluation={'stale':True},checkpoints_since_evaluation=2)
            atomic_json(directory/'worker.json',worker);(directory/'STOP').write_text('pretraining:fresh-test\n')
            shared.complete_pretraining(folder,'branching',plan)
            replacement=json.loads((directory/'worker.json').read_text())
            for key in ('total_steps','runs','entropy_schedule_epoch','algorithm','variant','reconstruction_lambda'):
                self.assertEqual(replacement[key],worker[key])
            self.assertEqual(Path(replacement['latest_weights']).read_bytes(),b'fresh teacher weights')
            self.assertIsNone(replacement['last_evaluation'])
            self.assertEqual(replacement['checkpoints_since_evaluation'],0)
            self.assertFalse((directory/'STOP').exists())

    def test_completed_pretraining_replaces_only_paused_slot_and_preserves_backup(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state=self.fixture(folder)
            directory=folder/'workers/branching';directory.mkdir(parents=True)
            old=folder/'old.bin';old.write_bytes(b'original branch')
            source=folder/'pretrained.bin';source.write_bytes(b'new reconstruction')
            Path(str(source)+'.recon').write_bytes(b'head')
            result=folder/'result.json'
            atomic_json(result,dict(status='complete',weights=str(source),sha256=digest(source),updates=200))
            plan=dict(id='expert-test',result=str(result),entropy_epoch=123,command=['must-not-run'],cwd=str(folder))
            worker=self.worker('branching');worker.update(latest_weights=str(old),pretraining=plan,pool_version=0,trainer='native')
            atomic_json(directory/'worker.json',worker);(directory/'STOP').write_text('pretraining:expert-test\n')
            with patch.object(shared.subprocess,'run') as run:
                shared.complete_pretraining(folder,'branching',plan)
            run.assert_not_called()
            replacement=json.loads((directory/'worker.json').read_text())
            self.assertEqual(replacement['algorithm'],'reconstruction')
            self.assertEqual(replacement['reconstruction_lambda'],.1)
            self.assertEqual(replacement['entropy_schedule_epoch'],123)
            self.assertEqual(replacement['total_steps'],0)
            self.assertFalse((directory/'STOP').exists())
            self.assertEqual((Path(replacement['replacement_backup'])/'paused-branching.bin').read_bytes(),b'original branch')
            self.assertEqual(Path(replacement['latest_weights']).read_bytes(),b'new reconstruction')
            self.assertEqual(shared.load(folder)['pool'],state['pool'])

    def test_pretrained_reconstruction_reuses_slot_without_branching(self):
        worker=self.worker('branching')
        worker.update(algorithm='reconstruction',variant='pretrained_reconstruction',reconstruction_lambda=.1)
        options=shared.training_options(Path('/tmp/tuning'),worker,dict(hidden=512,layers=4),131072)
        self.assertEqual(options['auxiliary.board_reconstruction'],1)
        self.assertEqual(options['branching.enabled'],0)
        self.assertEqual(options['train.reconstruction_lambda'],.1)
        self.assertEqual(options['base.run_id'],'pretrained_reconstruction_000001')
        self.assertEqual(options['selfplay.checkpoint_callback_state'],Path('/tmp/tuning/workers/branching'))
        self.assertEqual(options['base.reset_every_horizon'],0)

    def test_replacement_counts_as_its_slot_in_pool_coverage(self):
        archive=[dict(id=str(i),method='baseline') for i in range(8)]
        archive[0].update(method='branching')
        archive[-1].update(method='pretrained_reconstruction',slot='branching')
        selected=shared.select_pool(archive,73)
        self.assertEqual(len(selected),8)
        self.assertIn(archive[-1],selected[:4])

    def test_learning_rate_and_entropy_phase_are_explicit_on_resume(self):
        worker=self.worker('baseline')
        worker['entropy_schedule_epoch']=19920
        options=shared.training_options(Path('/tmp/tuning'),worker,
            dict(hidden=512,layers=4,learning_rate=.0006),131072)
        self.assertEqual(options['train.learning_rate'],.0006)
        self.assertEqual(options['train.beta_epoch_offset'],19920)
        self.assertEqual(options['train.beta0'],.02)
        self.assertEqual(options['train.beta_alpha'],.5)
        self.assertEqual(options['base.reset_every_horizon'],0)

    def test_explicit_entropy_coefficient_survives_resume_and_rejects_invalid_values(self):
        worker=self.worker('reconstruction');worker.update(entropy_coefficient=.001,entropy_schedule_epoch=115152)
        options=shared.training_options(Path('/tmp/tuning'),worker,dict(hidden=512,layers=4),131072)
        self.assertEqual(options['train.entropy_schedule'],'constant')
        self.assertEqual(options['train.ent_coef'],.001)
        self.assertEqual(options['train.anneal_ent_coef'],0)
        self.assertEqual(options['train.beta_epoch_offset'],115152)
        self.assertEqual(options['base.reset_every_horizon'],0)
        for invalid in (-.001,float('nan'),float('inf'),True,'0.001'):
            worker['entropy_coefficient']=invalid
            with self.assertRaisesRegex(ValueError,'finite and nonnegative'):
                shared.training_options(Path('/tmp/tuning'),worker,dict(hidden=512,layers=4),131072)

    def test_requested_restart_saves_weights_and_entropy_phase_without_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state,directory=self.checkpoint_fixture(folder)
            worker=json.loads((directory/'worker.json').read_text())
            worker.update(restart_requested='learning_rate',run_entropy_epoch_offset=100,
                          rollout_steps=10)
            atomic_json(directory/'worker.json',worker)
            weights=folder/'checkpoints/darkchess/baseline_000001/0000000000000020.bin'
            weights.parent.mkdir(parents=True);weights.write_bytes(b'safe checkpoint')
            with patch.object(shared.league,'evaluate') as evaluate:
                self.assertEqual(shared.checkpoint(SimpleNamespace(state=directory,weights=weights,step=20)),3)
            evaluate.assert_not_called()
            worker=json.loads((directory/'worker.json').read_text())
            self.assertEqual(worker['latest_weights'],str(weights.resolve()))
            self.assertEqual(worker['entropy_schedule_epoch'],102)
            self.assertNotIn('restart_requested',worker)
            self.assertEqual(worker['status'],'restarting')

    def test_cpu_plan_keeps_smt_siblings_together_and_workers_disjoint(self):
        available=set(range(16))
        topology={cpu:(0,cpu%8) for cpu in available}
        plan=shared.worker_cpu_affinities(available,2,topology)
        self.assertEqual(plan,dict(baseline=[0,1,8,9],reconstruction=[2,3,10,11],branching=[4,5,12,13]))
        assigned=[]
        for cpus in plan.values():
            self.assertEqual(len({topology[cpu] for cpu in cpus}),2)
            for cpu in cpus:self.assertIn(cpu^8,cpus)
            assigned+=cpus
        self.assertEqual(len(assigned),len(set(assigned)))
        self.assertEqual(available-set(assigned),{6,7,14,15})

    def test_narrow_slurm_step_cannot_silently_reintroduce_cpu_overlap(self):
        available={0,1,8,9}
        topology={cpu:(0,cpu%8) for cpu in available}
        with self.assertRaisesRegex(ValueError,'6 physical CPU cores'):
            shared.worker_cpu_affinities(available,2,topology)

    def test_two_active_workers_fit_four_physical_cores(self):
        available=set(range(8));topology={cpu:(0,cpu%4) for cpu in available}
        plan=shared.worker_cpu_affinities(available,2,topology,
                                        methods=('reconstruction','branching'))
        self.assertEqual(plan,dict(reconstruction=[0,1,4,5],branching=[2,3,6,7]))
        for methods in ((),('reconstruction','reconstruction'),('unknown',)):
            with self.assertRaisesRegex(ValueError,'distinct known workers'):
                shared.worker_cpu_affinities(available,2,topology,methods=methods)

    def test_worker_affinity_is_applied_and_recorded(self):
        plan=dict(baseline=[0,8],reconstruction=[1,9],branching=[2,10])
        with patch.object(shared,'worker_cpu_affinities',return_value=plan),\
             patch.object(shared.os,'sched_getaffinity',side_effect=[set(range(16)),{1,9}]),\
             patch.object(shared.os,'sched_setaffinity') as bind:
            placement=shared.bind_worker_cpu({'cpu_cores_per_worker':1},'reconstruction')
        bind.assert_called_once_with(0,[1,9])
        self.assertEqual(placement['affinity'],[1,9]);self.assertEqual(placement['cores_per_worker'],1)
        with patch.object(shared.os,'sched_setaffinity') as bind:
            self.assertIsNone(shared.bind_worker_cpu({},'baseline'));bind.assert_not_called()

    def test_resumer_launches_full_allocation_before_worker_binding(self):
        command=resumer.training_step_command('123',Path('/tmp/example-state'))
        self.assertIn('--cpus-per-task=8',command);self.assertIn('--cpu-bind=none',command)
        self.assertIn('--overlap',command);self.assertIn('--gres=gpu:1',command)
        self.assertIn('--jobid=123',command);self.assertEqual(command[-1],'/tmp/example-state')

    def test_one_failed_learner_restarts_without_terminating_healthy_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);self.fixture(folder)
            for method in shared.METHODS:(folder/'workers'/method).mkdir(parents=True)
            tick=[0];launched=[]
            class Process:
                def __init__(self,method,fail):self.method=method;self.fail=fail;self.terminated=False
                def poll(self):return 1 if self.fail else None if tick[0]<3 else 0
                def terminate(self):self.terminated=True
                def wait(self,timeout=None):return 0
            def launch(command,**kwargs):
                method=command[command.index('--worker')+1]
                process=Process(method,method=='branching' and not any(p.method=='branching' for p in launched))
                launched.append(process);return process
            with patch.object(shared.subprocess,'Popen',side_effect=launch),patch.object(shared.time,'sleep',side_effect=lambda _:tick.__setitem__(0,tick[0]+1)):
                shared.run_group(SimpleNamespace(state=folder,steps=524288))
            self.assertEqual([p.method for p in launched],['baseline','reconstruction','branching','branching'])
            self.assertTrue(all(not p.terminated for p in launched))

    def fixture(self,folder):
        archive=[]
        for index in range(12):
            path=folder/f'old_{index}.bin';path.write_bytes(f'old {index}'.encode())
            archive.append(dict(id=f'b{index:04d}',weights=str(path),sha256=digest(path),method='baseline'))
        state=dict(archive=archive,pool_seed=73,pool=[b['id'] for b in shared.select_pool(archive,73)],
                   version=0,seed=73,total_steps=0,threshold=.9,hidden=512,layers=4)
        atomic_json(folder/'registry.json',state)
        return state

    def test_sparring_foundation_is_extra_to_the_same_eight_neural_opponents(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state=self.fixture(folder)
            state['engine_opponent']=dict(cycle_enabled=True,foundation=dict(id='baseline-cycle0001',weights='/frozen-baseline.bin'))
            shared.publish(folder,state)
            config=configparser.ConfigParser();config.read(folder/'training_pool.ini')
            self.assertEqual(config['opponent.slot8']['weights'],'/frozen-baseline.bin')
            self.assertEqual({config[f'opponent.slot{i}']['bot_id'] for i in range(8)},set(state['pool']))

    def test_engine_layout_transition_resumes_at_the_latest_saved_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state,directory=self.checkpoint_fixture(folder)
            weights=folder/'baseline_000001/latest.bin';weights.parent.mkdir();weights.write_bytes(b'policy')
            (directory/'RESTART_ENGINE').write_text('new-layout')
            with patch.object(shared.league,'evaluate') as evaluate:
                self.assertEqual(shared.checkpoint(SimpleNamespace(state=directory,weights=weights,step=20)),3)
            evaluate.assert_not_called()
            worker=json.loads((directory/'worker.json').read_text())
            self.assertEqual(worker['latest_weights'],str(weights.resolve()))
            self.assertEqual(worker['status'],'restarting')
            self.assertFalse((directory/'RESTART_ENGINE').exists())

    def reports(self,path,state):
        rows=[dict(name=name,wins=90,draws=0,losses=10,invalids=0,
                   white=[45,0,5],black=[45,0,5]) for name in state['pool']]
        report=dict(games_per_opponent=100,opponents=rows,sha256=digest(path),pool_id='same_pool',seed=73)
        return report,dict(report,seed=74)

    def worker(self,method):
        return dict(method=method,total_steps=100,reconstruction_lambda=int(method=='reconstruction'),
                    latest_weights='/checkpoint.bin',seed=73,runs=1)

    def checkpoint_fixture(self,folder):
        state=self.fixture(folder)
        state.update(checks=0,probe_games=256,confirmation_games=1024,
                     evaluator=str(folder/'evaluator'),evaluation_every_checkpoints=4)
        atomic_json(folder/'registry.json',state)
        for method in shared.METHODS:
            directory=folder/'workers'/method;directory.mkdir(parents=True)
            worker=self.worker(method)
            worker.update(shared_state=str(folder),checks=0,total_steps=0,run_base_steps=0,
                          run_id=method+'_000001',status='training',
                          evaluation_metrics=str(folder/(method+'.eval.jsonl')),
                          last_evaluation={'previous_result':True})
            atomic_json(directory/'worker.json',worker)
        return state,folder/'workers/baseline'

    def failed_probe(self,folder,state,weights,*args):
        # Recovery metadata must be durable before expensive qualification starts.
        worker=json.loads((folder/'workers/baseline/worker.json').read_text())
        self.assertEqual(worker['latest_weights'],str(weights.resolve()))
        return dict(games_per_opponent=256,sha256=digest(weights),pool_id='fixture',seed=73,
                    opponents=[dict(name=ident,wins=128,draws=0,losses=128,invalids=0,
                                    white=[64,0,64],black=[64,0,64]) for ident in state['pool']])

    def test_every_fourth_checkpoint_evaluates_across_resume_and_prunes_every_save(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state,directory=self.checkpoint_fixture(folder)
            state['version']=7;atomic_json(folder/'registry.json',state)
            with patch.object(shared.league,'evaluate',side_effect=self.failed_probe) as evaluate:
                for index in range(1,5):
                    worker=json.loads((directory/'worker.json').read_text())
                    if index==3:
                        # A process restart must preserve the cadence counter.
                        worker.update(run_id='baseline_000002',run_base_steps=worker['total_steps'])
                        atomic_json(directory/'worker.json',worker)
                    local_step=index*10-worker['run_base_steps']
                    weights=folder/'checkpoints/darkchess'/worker['run_id']/f'{local_step:016d}.bin'
                    weights.parent.mkdir(parents=True,exist_ok=True);weights.write_bytes(str(index).encode())
                    head=Path(str(weights)+'.recon');head.write_bytes(b'prediction head')
                    os.utime(weights,(index,index))
                    self.assertEqual(shared.checkpoint(SimpleNamespace(state=directory,weights=weights,step=local_step)),0)
                    saved=json.loads((directory/'worker.json').read_text())
                    self.assertEqual(saved['total_steps'],index*10)
                    self.assertEqual(saved['checks'],index)
                    self.assertEqual(saved['checkpoints_since_evaluation'],index%4)
                    self.assertEqual(saved['pool_version'],7)
                    self.assertEqual(evaluate.call_count,int(index==4))
                    self.assertTrue(weights.exists() and head.exists())
                    self.assertEqual(len(list((folder/'checkpoints/darkchess').glob('baseline_*/*.bin'))),min(index,2))
                    config=configparser.ConfigParser(interpolation=None);config.read(folder/'training_pool.ini')
                    self.assertEqual(config['shared']['version'],'7')
                    if index<4:
                        self.assertEqual(saved['last_evaluation'],{'previous_result':True})
                        self.assertFalse((folder/'baseline.eval.jsonl').exists())
            self.assertEqual(saved['last_evaluation_checkpoint'],4)
            self.assertEqual(len((folder/'baseline.eval.jsonl').read_text().splitlines()),1)
            self.assertEqual(shared.load(folder)['checks'],4)
            self.assertEqual(len(shared.load(folder)['archive']),12)

    def test_stop_still_saves_and_stops_at_the_next_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state,directory=self.checkpoint_fixture(folder)
            weights=folder/'checkpoints/darkchess/baseline_000001/0000000000000010.bin'
            weights.parent.mkdir(parents=True);weights.write_bytes(b'safe')
            (directory/'STOP').touch()
            with patch.object(shared.league,'evaluate') as evaluate:
                self.assertEqual(shared.checkpoint(SimpleNamespace(state=directory,weights=weights,step=10)),3)
            evaluate.assert_not_called()
            saved=json.loads((directory/'worker.json').read_text())
            self.assertEqual(saved['status'],'stopped')
            self.assertEqual(saved['latest_weights'],str(weights.resolve()))
            self.assertEqual(saved['total_steps'],10)

    def test_existing_state_without_cadence_setting_keeps_legacy_evaluation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state,directory=self.checkpoint_fixture(folder)
            del state['evaluation_every_checkpoints'];atomic_json(folder/'registry.json',state)
            weights=folder/'checkpoints/darkchess/baseline_000001/0000000000000010.bin'
            weights.parent.mkdir(parents=True);weights.write_bytes(b'legacy')
            with patch.object(shared.league,'evaluate',side_effect=self.failed_probe) as evaluate:
                self.assertEqual(shared.checkpoint(SimpleNamespace(state=directory,weights=weights,step=10)),0)
            self.assertEqual(evaluate.call_count,1)

    def test_all_methods_share_only_neural_pool_and_differ_in_the_intended_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state=self.fixture(folder);shared.publish(folder,state)
            config=configparser.ConfigParser(interpolation=None);config.read(folder/'training_pool.ini')
            self.assertEqual(len([s for s in config.sections() if s.startswith('opponent.')]),8)
            self.assertTrue(all(config[s]['weights']!='uniform_random' for s in config if s.startswith('opponent.')))
            paths=[]
            for method in shared.METHODS:
                options=shared.training_options(folder,self.worker(method),state,524288)
                paths.append(options['selfplay.external_pool'])
                self.assertEqual(options['env.random_opponent_percent'],0)
                self.assertEqual(options['env.num_bots'],0)
                self.assertEqual(options['env.visible_king_safety'],0)
                self.assertEqual(options['auxiliary.board_reconstruction'],int(method=='reconstruction'))
                self.assertEqual(options['train.reconstruction_lambda'],int(method=='reconstruction'))
                self.assertEqual(options['branching.enabled'],int(method=='branching'))
                self.assertEqual(options['auxiliary.head_load'],'auto')
            self.assertEqual(len(set(paths)),1)

    def test_recent_and_random_older_pool_preserves_method_coverage(self):
        archive=[dict(id=f'b{i}',method='reconstruction' if i==0 else 'branching' if i==1 else 'baseline')
                 for i in range(20)]
        pool=shared.select_pool(archive,73)
        self.assertEqual(pool[:4],list(reversed(archive[-4:])))
        self.assertEqual(len({b['id'] for b in pool}),8)
        self.assertEqual({b['method'] for b in pool},set(shared.METHODS))
        self.assertEqual(pool,shared.select_pool(archive,73))
        self.assertNotEqual(pool,shared.select_pool(archive,74))

    def test_distinct_setup_moves_are_opt_in_for_the_branching_learner(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state=self.fixture(folder)
            for method in shared.METHODS:
                worker=self.worker(method)
                self.assertNotIn('branching.distinct_first_moves',
                    shared.training_options(folder,worker,state,524288))
                worker['distinct_first_moves']=True
                options=shared.training_options(folder,worker,state,524288)
                self.assertEqual(options.get('branching.distinct_first_moves',0),int(method=='branching'))

    def test_snapshot_sampling_overrides_apply_only_to_branching(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state=self.fixture(folder)
            settings=dict(initial_probability=.2,middle_probability=.8*2/3,
                          end_probability=.8/3,capture_probability=1,max_captures_per_stage=5,max_captures_per_game=5,
                          capacity_per_stage=4096,restore_capacity=16384,capture_interval_min=2,capture_interval_max=4)
            for method in shared.METHODS:
                worker=self.worker(method);worker['branching_options']=settings
                options=shared.training_options(folder,worker,state,524288)
                self.assertAlmostEqual(options['branching.initial_probability'],.2 if method=='branching' else .4)
                self.assertAlmostEqual(sum(options['branching.'+p+'_probability'] for p in ['initial','middle','end']),1)
                self.assertEqual(options.get('branching.max_captures_per_stage'),5 if method=='branching' else None)
                self.assertEqual(options.get('branching.max_captures_per_game'),5 if method=='branching' else None)
                self.assertEqual(options.get('branching.capacity_per_stage'),4096 if method=='branching' else None)
                self.assertEqual(options.get('branching.capture_interval_min'),2 if method=='branching' else None)
                self.assertEqual(options.get('branching.capture_interval_max'),4 if method=='branching' else None)

    def test_promotion_preserves_head_tags_and_updates_shared_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state=self.fixture(folder)
            state['engine_opponent']=dict(cycle_enabled=True,follow_frozen_method='reconstruction')
            atomic_json(folder/'registry.json',state)
            weights=folder/'aux.bin';weights.write_bytes(b'aux policy')
            Path(str(weights)+'.recon').write_bytes(b'aux head')
            report,confirmation=self.reports(weights,state)
            result=shared.commit_promotion(folder,state,self.worker('reconstruction'),weights,report,confirmation)
            latest=shared.load(folder)
            self.assertEqual(latest['engine_opponent']['foundation']['id'],result)
            ini=configparser.ConfigParser();ini.read(folder/'training_pool.ini')
            self.assertEqual(ini['opponent.slot8']['bot_id'],result)
            self.assertEqual(result,'b0012');self.assertEqual(latest['version'],1)
            bot=latest['archive'][-1]
            self.assertEqual(bot['method'],'reconstruction')
            self.assertEqual(Path(bot['weights']+'.recon').read_bytes(),b'aux head')
            self.assertEqual(Path(bot['weights']).stat().st_mode&0o222,0)
            config=configparser.ConfigParser(interpolation=None);config.read(folder/'training_pool.ini')
            self.assertEqual(config['opponent.slot0']['bot_id'],'b0012')
            self.assertEqual(config['shared']['version'],'1')
            newer=folder/'branch.bin';newer.write_bytes(b'branch policy')
            probe,confirm=self.reports(newer,state)
            self.assertEqual(shared.commit_promotion(folder,state,self.worker('branching'),newer,probe,confirm),'pool_changed')
            self.assertEqual(shared.load(folder)['version'],1)

    def test_promotion_hashes_candidate_once_when_checking_the_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state=self.fixture(folder)
            weights=folder/'candidate.bin';weights.write_bytes(b'new candidate')
            probe,confirmation=self.reports(weights,state)
            with patch.object(shared,'digest',wraps=digest) as hash_file:
                shared.commit_promotion(folder,state,self.worker('baseline'),weights,probe,confirmation)
            # The lower-level freeze independently verifies the saved artifact;
            # the archive membership scan needs only one candidate hash.
            candidate_calls=[call for call in hash_file.call_args_list if call.args==(weights,)]
            self.assertEqual(len(candidate_calls),1)

    def test_simultaneous_qualifications_cannot_promote_against_a_stale_pool(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state=self.fixture(folder)
            def attempt(method):
                weights=folder/(method+'.bin');weights.write_bytes(method.encode())
                report,confirm=self.reports(weights,state)
                return shared.commit_promotion(folder,state,self.worker(method),weights,report,confirm)
            with concurrent.futures.ThreadPoolExecutor(2) as executor:
                results=list(executor.map(attempt,['baseline','branching']))
            self.assertEqual(sorted(results),['b0012','pool_changed'])
            latest=shared.load(folder)
            self.assertEqual(latest['version'],1)
            self.assertEqual(len(latest['archive']),13)

    def test_failed_confirmation_never_enters_the_archive(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state=self.fixture(folder)
            weights=folder/'weak.bin';weights.write_bytes(b'weak')
            report,confirm=self.reports(weights,state)
            confirm=copy.deepcopy(confirm);confirm['opponents'][0].update(wins=88,losses=12,white=[44,0,6],black=[44,0,6])
            with self.assertRaises(ValueError):
                shared.commit_promotion(folder,state,self.worker('baseline'),weights,report,confirm)
            self.assertEqual(shared.load(folder)['version'],0)

    def test_uncommitted_copy_after_preemption_cannot_block_new_promotions(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);state=self.fixture(folder)
            pending=folder/'archive/b0012.bin';pending.parent.mkdir()
            pending.write_bytes(b'interrupted promotion')
            weights=folder/'candidate.bin';weights.write_bytes(b'qualified policy')
            report,confirm=self.reports(weights,state)
            shared.commit_promotion(folder,state,self.worker('branching'),weights,report,confirm)
            self.assertEqual(pending.read_bytes(),b'qualified policy')
            self.assertEqual(next((folder/'orphans').glob('*.bin')).read_bytes(),b'interrupted promotion')


if __name__=='__main__':unittest.main()
