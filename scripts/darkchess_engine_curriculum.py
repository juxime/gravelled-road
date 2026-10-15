"""Color-balanced qualification for the shared, fixed engine sparring ladder."""
import copy
import json
import os
from pathlib import Path
import subprocess

import darkchess_checkpoint_league as league
from evaluate_darkchess_paragons import atomic_json,digest


def publish_parameters(settings):
    path=Path(settings['curriculum_file'])
    temporary=path.with_suffix('.tmp')
    temporary.write_text(f"{settings['level']} {settings['share']:.8f} {settings['move_probability']:.8f}\n")
    os.replace(temporary,path)


def passes(report, games, threshold):
    try:
        totals=[report[k] for k in ('wins','draws','losses')]
        white,black=report['white'],report['black']
        return (report['games']==games and games%2==0
            and len(white)==len(black)==3
            and all(isinstance(n,int) and n>=0 for n in totals+white+black)
            and sum(totals)==games and sum(white)==sum(black)==games//2
            and [a+b for a,b in zip(white,black)]==totals
            and report['invalids']==0 and report['engine_errors']==0
            and totals[0]/games>=threshold)
    except (KeyError,TypeError,ValueError):
        return False


def evaluate(settings,weights,games,seed):
    for key in ('engine','evaluator'):
        if digest(settings[key])!=settings[key+'_sha256']:
            raise ValueError('Engine curriculum executable changed: '+key)
    environment=dict(os.environ,DARKCHESS_ENGINE=settings['engine'],
        DARKCHESS_ENGINE_NODES=str(settings['nodes']),DARKCHESS_ENGINE_DEPTH=str(settings['depth']),
        DARKCHESS_ENGINE_SKILL=str(settings['skill']),
        DARKCHESS_ENGINE_MOVE_PROBABILITY=str(settings['move_probability']))
    # Evaluation fixes its opponent snapshot even if another learner advances it.
    environment.pop('DARKCHESS_ENGINE_CURRICULUM_FILE',None)
    result=subprocess.run([settings['evaluator'],str(weights),str(games),str(seed),'3'],
        env=environment,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=60,check=True)
    return json.loads(result.stdout.splitlines()[-1])


def check(folder,worker,state,weights):
    settings=copy.deepcopy(state.get('engine_opponent',{}))
    if not settings.get('adaptive') or settings['move_probability']>=1:
        return None
    level=settings['level'];threshold=settings.get('threshold',.9)
    seed=(state['seed']+worker['checks']*10007+level*1000003+worker['seed'])%1999000000+1
    directory=folder/'engine_evaluations'/f"{worker['method']}-{worker['checks']:06d}-level{level}"
    directory.mkdir(parents=True,exist_ok=True)
    result=dict(at=league.now(),method=worker['method'],steps=worker['total_steps'],level=level,
        move_probability=settings['move_probability'],weights=str(weights),sha256=digest(weights),
        seed=seed,status='not_qualified')
    try:
        probe=evaluate(settings,weights,settings['probe_games'],seed)
        result['probe']=probe
        if passes(probe,settings['probe_games'],threshold):
            confirmation=evaluate(settings,weights,settings['confirmation_games'],seed+1000003)
            result['confirmation']=confirmation
            if passes(confirmation,settings['confirmation_games'],threshold):
                result['status']='qualified'
    except (subprocess.SubprocessError,OSError,ValueError) as error:
        # Preserve PPO and its checkpoint if this optional sparring check fails.
        result.update(status='evaluation_failed',error=type(error).__name__)
    atomic_json(directory/'report.json',result)
    with league.locked(folder):
        current=json.loads((folder/'registry.json').read_text())
        active=current['engine_opponent']
        # Compare and swap: concurrent successes at one level advance it once.
        identity=('level','move_probability','engine_sha256','evaluator_sha256','depth','nodes','skill')
        same=all(active.get(k)==settings.get(k) for k in identity)
        if result['status']=='qualified' and same:
            next_probability=round(min(1,active['move_probability']+active.get('increment',.1)),8)
            active['history'].append(dict(at=league.now(),qualified_by=worker['method'],
                from_level=level,to_level=level+1,from_probability=settings['move_probability'],
                to_probability=next_probability,report=str(directory/'report.json'),sha256=result['sha256']))
            active.update(level=level+1,move_probability=next_probability)
            result.update(status='advanced',next_move_probability=next_probability)
        elif result['status']=='qualified':
            result['status']='level_already_changed'
        active.setdefault('last_evaluations',{})[worker['method']]={**result,'report':str(directory/'report.json')}
        current['updated_at']=league.now()
        atomic_json(folder/'registry.json',current)
        # Reconcile the file on every check, including after an interrupted commit.
        publish_parameters(active)
    atomic_json(directory/'report.json',result)
    worker['last_engine_evaluation']={k:result[k] for k in
        ('at','level','move_probability','status','method')}
    worker['last_engine_evaluation']['report']=str(directory/'report.json')
    print(json.dumps(dict(event='engine_curriculum_check',**worker['last_engine_evaluation'])),flush=True)
    return result
