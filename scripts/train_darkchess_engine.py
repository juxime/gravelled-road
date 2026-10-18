#!/orcd/home/002/jumeng/gravel-road/.venv/bin/python
"""Launch the pinned native trainer with this league's fixed engine curriculum.

Existing managers can opt in by changing only worker.trainer at a saved
checkpoint. Their architecture, observation, PPO and checkpoint arguments pass
through unchanged. The eight neural promotion opponents remain unchanged.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import sys


def configuration(arguments):
    callback=next((a.split('=',1)[1] for a in arguments if a.startswith('--selfplay.checkpoint_callback_state=')),None)
    if callback is None:raise ValueError('Engine curriculum requires a shared worker checkpoint state')
    state=Path(callback).resolve().parents[1]
    settings=json.loads((state/'registry.json').read_text())['engine_opponent']
    if not 0<=settings['share']<=.4:raise ValueError('Engine share must be in [0, .4]')
    if not 0<=settings['move_probability']<=1:raise ValueError('Invalid engine move probability')
    for key in ('engine','trainer'):
        if hashlib.sha256(Path(settings[key]).read_bytes()).hexdigest()!=settings[key+'_sha256']:
            raise ValueError('Pinned engine curriculum file changed: '+key)
    return settings


def main():
    args=sys.argv[1:]
    callback=next(a.split('=',1)[1] for a in args if a.startswith('--selfplay.checkpoint_callback_state='))
    worker=Path(callback).resolve()
    state=json.loads((worker.parents[1]/'registry.json').read_text())
    # Also guards already-running managers that were started before a user
    # disabled a PPO slot. Offline pretraining never invokes this launcher.
    if 'ppo_enabled_workers' in state and worker.name not in state['ppo_enabled_workers']:
        (worker/'STOP').write_text('PPO paused by user; offline pretraining remains separate.\n')
        print(json.dumps(dict(event='ppo_disabled',worker=worker.name)),flush=True)
        return
    settings=configuration(args)
    learner=json.loads((worker/'worker.json').read_text())
    coefficient=learner.get('entropy_coefficient')
    if coefficient is not None:
        if isinstance(coefficient,bool) or not isinstance(coefficient,(int,float)) or not math.isfinite(coefficient) or coefficient<0:
            raise ValueError('entropy_coefficient must be finite and nonnegative')
        # Existing managers may still hold the older power-law launch options.
        # Apply the saved per-learner setting at the final exec boundary too.
        args+=['--train.entropy_schedule=constant','--train.ent_coef='+str(coefficient),
               '--train.anneal_ent_coef=0']
    environment=dict(os.environ,DARKCHESS_ENGINE=settings['engine'],
        DARKCHESS_ENGINE_NODES=str(settings['nodes']),DARKCHESS_ENGINE_DEPTH=str(settings['depth']),
        DARKCHESS_ENGINE_SKILL=str(settings['skill']))
    environment['DARKCHESS_ENGINE_CACHE']=str(int(settings.get('cache_positions',False)))
    if settings.get('curriculum_file'):
        environment['DARKCHESS_ENGINE_CURRICULUM_FILE']=settings['curriculum_file']
    args+=['--env.random_opponent_percent='+str(settings['share']),'--env.bot_policy=3',
           '--env.engine_move_probability='+str(settings['move_probability']),
           '--env.engine_skill='+str(settings['skill']),
           '--env.engine_neural_fallback='+str(int(bool(settings.get('foundation'))))]
    if settings.get('cycle_enabled') and settings.get('foundation'):
        args+=['--vec.num_policies=10','--vec.engine_sparring_share='+str(settings['share'])]
        args+=['--vec.engine_opening_share='+str(settings.get('opening_share',0))]
        args+=['--vec.engine_opening_moves='+str(settings.get('opening_moves',5))]
    print(json.dumps(dict(event='fixed_engine_curriculum',opponent=settings['id'],
        game_share=settings['share'],opening_share=settings.get('opening_share',0),
        depth=settings['depth'],nodes=settings['nodes'],skill=settings['skill'],
        engine_move_probability=settings['move_probability'],fallback=settings.get('fallback','native fog tactical bot'),
        information='full board for engine; native fog observations for learner')),flush=True)
    callback=next(a.split('=',1)[1] for a in args if a.startswith('--selfplay.checkpoint_callback_state='))
    runtime=Path(callback)/'engine-runtime.json'
    temporary=runtime.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(pid=os.getpid(),policies=10 if settings.get('foundation') else 9,
        trainer_sha256=settings['trainer_sha256'],cycle=settings.get('cycle',0),
        entropy_coefficient=coefficient))+'\n')
    temporary.replace(runtime)
    os.chdir(Path(__file__).resolve().parents[1])
    os.execve(settings['trainer'],[settings['trainer'],*args],environment)


if __name__=='__main__':main()
