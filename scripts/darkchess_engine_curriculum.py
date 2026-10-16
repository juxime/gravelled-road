"""Color-balanced qualification for the shared, fixed engine sparring ladder."""
import copy
import json
import os
from pathlib import Path
import subprocess
import shutil

import darkchess_checkpoint_league as league
from evaluate_darkchess_paragons import atomic_json,digest


def publish_parameters(settings):
    path=Path(settings['curriculum_file'])
    temporary=path.with_suffix('.tmp')
    row=f"{settings['level']} {settings['share']:.8f} {settings['move_probability']:.8f}"
    if settings.get('cycle_enabled'):
        row+=f" {settings['skill']} {int(bool(settings.get('foundation')))}"
        if settings.get('opening_moves'):
            row+=f" {settings['opening_moves']}"
    temporary.write_text(row+'\n')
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
        DARKCHESS_ENGINE_CACHE='0',
        DARKCHESS_ENGINE_OPENING_MOVES=str(settings.get('evaluation_opening_moves',0)),
        DARKCHESS_ENGINE_MOVE_PROBABILITY=str(settings['move_probability']))
    # Evaluation fixes its opponent snapshot even if another learner advances it.
    environment.pop('DARKCHESS_ENGINE_CURRICULUM_FILE',None)
    command=[settings['evaluator'],str(weights),str(games),str(seed),'3']
    if settings.get('foundation'):
        foundation=settings['foundation']
        if digest(foundation['weights'])!=foundation['sha256']:
            raise ValueError('Frozen baseline foundation changed')
        command.append(foundation['weights'])
    result=subprocess.run(command,
        env=environment,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,timeout=60,check=True)
    return json.loads(result.stdout.splitlines()[-1])


def qualify_opening(settings,worker,weights,seed):
    """Qualify the opening variant independently of mixed advice or pool wins."""
    if not settings.get('opening_adaptive') or not settings.get('opening_share'):return None
    moves=settings.get('opening_moves',5)
    result=dict(status='not_qualified',moves=moves,level=settings.get('opening_level',0),
        foundation=settings.get('foundation'),threshold=settings.get('opening_threshold',.9))
    if not settings.get('foundation'):
        return {**result,'status':'missing_frozen_foundation'}
    fixed={**settings,'move_probability':0,'evaluation_opening_moves':moves}
    probe_games=settings.get('opening_probe_games',128)
    confirmation_games=settings.get('opening_confirmation_games',512)
    try:
        result['probe']=evaluate(fixed,weights,probe_games,seed)
        if result['probe'].get('opening_moves')!=moves:
            raise ValueError('Evaluator did not apply the requested opening length')
        if passes(result['probe'],probe_games,result['threshold']):
            result['confirmation']=evaluate(fixed,weights,confirmation_games,(seed+1000003)%1999000000+1)
            if result['confirmation'].get('opening_moves')!=moves:
                raise ValueError('Confirmation did not apply the requested opening length')
            if passes(result['confirmation'],confirmation_games,result['threshold']):
                result['status']='qualified'
    except (subprocess.SubprocessError,OSError,ValueError) as error:
        result.update(status='evaluation_failed',error=type(error).__name__)
    return result


def advance_opening(current,settings,result,worker,report_path):
    """A stale result cannot advance a different prefix or frozen opponent."""
    opening=result.get('opening')
    if not opening:return
    active=current['engine_opponent']
    identity=('opening_level','opening_moves','opening_threshold','opening_adaptive','foundation','skill','cycle',
              'engine_sha256','evaluator_sha256','depth','nodes')
    if opening['status']=='qualified':
        if not all(active.get(k)==settings.get(k) for k in identity):
            opening['status']='difficulty_already_changed'
        else:
            before=active.get('opening_moves',5)
            after=min(10000,before+active.get('opening_increment',2))
            if after==before:
                opening['status']='maximum_opening_strength'
            else:
                if active.get('follow_frozen_method'):
                    import darkchess_shared_league as shared
                    shared.refresh_sparring_foundation(current)
                active.setdefault('opening_history',[]).append(dict(at=league.now(),
                    qualified_by=worker['method'],from_moves=before,to_moves=after,
                    foundation=active['foundation'],sha256=result['sha256'],report=str(report_path)))
                active['opening_moves']=after
                active['opening_level']=active.get('opening_level',0)+1
                opening.update(status='advanced',next_moves=after)
                print(json.dumps(dict(event='opening_curriculum_advanced',method=worker['method'],
                    from_moves=before,to_moves=after,foundation=active['foundation']['id'])),flush=True)
    active.setdefault('opening_last_evaluations',{})[worker['method']]={**opening,
        'at':result['at'],'steps':worker['total_steps'],'report':str(report_path)}


def freeze_latest_baseline(folder,cycle):
    """Copy a completed baseline checkpoint; never wait on a worker lock here."""
    directory=folder/'engine_foundations'
    directory.mkdir(exist_ok=True)
    destination=directory/f'cycle{cycle:04d}.bin'
    temporary=destination.with_suffix('.tmp')
    for attempt in range(3):
        baseline=json.loads((folder/'workers/baseline/worker.json').read_text())
        source=Path(baseline['latest_weights'])
        try:
            # Opening pins the inode even if checkpoint retention unlinks it.
            with source.open('rb') as reader,temporary.open('wb') as writer:
                shutil.copyfileobj(reader,writer)
            break
        except FileNotFoundError:
            if attempt==2:raise
    if not temporary.stat().st_size or temporary.stat().st_size%4:
        raise ValueError('Invalid baseline foundation checkpoint')
    temporary.chmod(0o444)
    temporary.replace(destination)
    return dict(id=f'baseline-cycle{cycle:04d}',weights=str(destination),
        sha256=digest(destination),source=str(source),steps=baseline['total_steps'],at=league.now())


def advance(folder,active,worker,settings,result,report_path):
    ceiling=active.get('cycle_ceiling',.6) if active.get('cycle_enabled') else 1
    reset=active.get('cycle_enabled') and active['move_probability']>=ceiling-1e-7
    extra={}
    if reset:
        next_skill=min(20,active['skill']+active.get('skill_increment',2))
        if next_skill<=active['skill']:
            result['status']='maximum_engine_strength'
            return
        cycle=active.get('cycle',0)+1
        if active.get('follow_frozen_method'):
            import darkchess_shared_league as shared
            current=json.loads((folder/'registry.json').read_text())
            shared.refresh_sparring_foundation(current)
            foundation=current['engine_opponent']['foundation']
        else:
            foundation=freeze_latest_baseline(folder,cycle)
        extra=dict(cycle=cycle,skill=next_skill,foundation=foundation,
            fallback='frozen fog-of-war bot '+foundation['id'])
        probability=active.get('cycle_restart_probability',.1)
    else:
        probability=round(min(ceiling,active['move_probability']+active.get('increment',.1)),8)
    active['history'].append(dict(at=league.now(),qualified_by=worker['method'],
        from_level=settings['level'],to_level=settings['level']+1,
        from_probability=settings['move_probability'],to_probability=probability,
        from_cycle=active.get('cycle',0),to_cycle=extra.get('cycle',active.get('cycle',0)),
        from_skill=active.get('skill',0),to_skill=extra.get('skill',active.get('skill',0)),
        foundation=extra.get('foundation',active.get('foundation')),
        report=str(report_path),sha256=result['sha256']))
    active.update(level=settings['level']+1,move_probability=probability,**extra)
    result.update(status='cycle_restarted' if reset else 'advanced',
        next_move_probability=probability,cycle=active.get('cycle',0),skill=active.get('skill',0))


def check(folder,worker,state,weights):
    settings=copy.deepcopy(state.get('engine_opponent',{}))
    mixed_enabled=settings.get('adaptive') and (settings['move_probability']<1 or settings.get('cycle_enabled'))
    opening_enabled=settings.get('opening_adaptive') and settings.get('opening_share',0)>0
    if not mixed_enabled and not opening_enabled:
        return None
    level=settings['level'];threshold=settings.get('threshold',.9)
    seed=(state['seed']+worker['checks']*10007+level*1000003+worker['seed'])%1999000000+1
    directory=folder/'engine_evaluations'/f"{worker['method']}-{worker['checks']:06d}-level{level}"
    directory.mkdir(parents=True,exist_ok=True)
    result=dict(at=league.now(),method=worker['method'],steps=worker['total_steps'],level=level,
        move_probability=settings['move_probability'],cycle=settings.get('cycle',0),skill=settings.get('skill',0),
        foundation=settings.get('foundation'),weights=str(weights),sha256=digest(weights),
        seed=seed,status='not_qualified')
    try:
        cadence=settings.get('pure_probe_every_checks',0)
        previous=settings.get('pure_evaluations',{}).get(worker['method'],{})
        if cadence and (not previous or worker['checks']-previous.get('checks',0)>=cadence):
            pure={**settings,'move_probability':1,'foundation':None}
            result['pure_stockfish']=evaluate(pure,weights,settings.get('pure_probe_games',128),seed+2000003)
        if mixed_enabled:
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
    opening=qualify_opening(settings,worker,weights,(seed+3000003)%1999000000+1)
    if opening is not None:result['opening']=opening
    atomic_json(directory/'report.json',result)
    with league.locked(folder):
        current=json.loads((folder/'registry.json').read_text())
        active=current['engine_opponent']
        # Compare and swap: concurrent successes at one level advance it once.
        identity=('level','move_probability','engine_sha256','evaluator_sha256','depth','nodes','skill','cycle','foundation')
        same=all(active.get(k)==settings.get(k) for k in identity)
        if result['status']=='qualified' and same:
            try:
                advance(folder,active,worker,settings,result,directory/'report.json')
            except (OSError,ValueError) as error:
                result.update(status='transition_failed',error=type(error).__name__)
        elif result['status']=='qualified':
            result['status']='level_already_changed'
        advance_opening(current,settings,result,worker,directory/'report.json')
        active.setdefault('last_evaluations',{})[worker['method']]={**result,'report':str(directory/'report.json')}
        if result.get('pure_stockfish'):
            active.setdefault('pure_evaluations',{})[worker['method']]={
                **result['pure_stockfish'],'at':result['at'],'steps':worker['total_steps'],
                'checks':worker['checks'],
                'depth':settings['depth'],'nodes':settings['nodes'],'skill':settings['skill']}
        current['updated_at']=league.now()
        atomic_json(folder/'registry.json',current)
        if active.get('cycle_enabled'):
            import darkchess_shared_league as shared
            shared.publish(folder,current)
            if active.get('foundation'):
                # The first neural fallback needs the new fixed inference layout.
                # Files avoid taking worker locks while holding the registry lock.
                for method in shared.METHODS:
                    if method not in current.get('ppo_enabled_workers',shared.METHODS):continue
                    worker_folder=folder/'workers'/method
                    if worker_folder.is_dir():
                        learner=json.loads((worker_folder/'worker.json').read_text())
                        pending=learner.get('pretraining')
                        if pending and pending.get('status')!='complete':continue
                        runtime_path=worker_folder/'engine-runtime.json'
                        runtime=json.loads(runtime_path.read_text()) if runtime_path.is_file() else {}
                        if runtime.get('policies')==10:continue
                        (worker_folder/'RESTART_ENGINE').write_text('enable_frozen_baseline_sparring\n')
        # Reconcile the file on every check, including after an interrupted commit.
        publish_parameters(active)
    atomic_json(directory/'report.json',result)
    worker['last_engine_evaluation']={k:result[k] for k in
        ('at','level','move_probability','status','method')}
    worker['last_engine_evaluation']['report']=str(directory/'report.json')
    print(json.dumps(dict(event='engine_curriculum_check',**worker['last_engine_evaluation'])),flush=True)
    return result
