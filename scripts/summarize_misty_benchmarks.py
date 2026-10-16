#!/usr/bin/env python3
"""Produce the compact, auditable result without running any more games."""
import argparse
import json
from pathlib import Path
import statistics


def summarize(folder):
    rows=json.loads((folder/'results.json').read_text())['results']
    short=[r for r in rows if r['kind']=='frozen' and r['actor_steps']==131072]
    long=[r for r in rows if r['kind']=='frozen' and r['actor_steps']==786432]
    short_reference=statistics.mean(r['environment_steps_per_second'] for r in short[:2])
    long_reference=statistics.mean(r['environment_steps_per_second'] for r in long)
    result=dict(branch='codex/misty-opponent-benchmark',inputs=json.loads((folder/'inputs.json').read_text()),
        build=json.loads((folder/'build-provenance.json').read_text()),
        latency_sample_definition='32 actual blocking Misty decisions per budget; includes IPC, cold-session setup, belief updates and search/commit',
        cpu_definition='Percent of one logical CPU, summed across owned PPO/Misty/Stockfish processes; sampler interval 50 ms. Approximate, includes startup.',
        environment_step_definition='One actual game-board ply; native actor-step counter counts both seats, so divide by two.',
        short_control_environment_sps=short_reference,
        short_control_range=[min(r['environment_steps_per_second'] for r in short),max(r['environment_steps_per_second'] for r in short)],
        long_control_environment_sps=long_reference,
        synchronous=[],independent_workers=[],controls=[])
    for row in rows:
        data={k:row[k] for k in ('name','kind','budget','actor_steps','environment_steps_per_second','cpu_percent_one_core')}
        data['cpu_logical_equivalents']=row['cpu_percent_one_core']/100
        if row['kind']=='sync':
            data.update(latency=row['blocking_opponent_latency'],service=row['misty'],
                throughput_change_fraction=row['environment_steps_per_second']/short_reference-1)
            result['synchronous'].append(data)
        elif row['kind']=='async':
            directory=folder/row['name']
            metrics=[json.loads(line) for line in (directory/'metrics.jsonl').read_text().splitlines()]
            decisions=[json.loads(line) for line in (directory/'misty.jsonl').read_text().splitlines()]
            progress=sum(sum(d['at']-d['service_seconds']<=m['wall_time']<=d['at'] for m in metrics) for d in decisions)
            data.update(collector=row['collector'],latency=row['misty'],
                throughput_change_fraction=row['environment_steps_per_second']/long_reference-1,
                ppo_updates_completed_during_pending_misty_calls=progress,
                feeds_live_ppo=False,output='recurrent offline imitation sequences')
            result['independent_workers'].append(data)
        else:
            if row.get('blocking_opponent_latency'):data['latency']=row['blocking_opponent_latency']
            result['controls'].append(data)
    result.update(frozen_latency=json.loads((folder/'frozen-latency.json').read_text()),
        imitation=json.loads((folder/'imitation-smoke.json').read_text()),
        compatibility=json.loads((folder.parents[1]/'reports/misty-compatibility.json').read_text()),
        total_trial_wall_seconds=sum(r['case_wall_seconds'] for r in rows),
        total_trial_cpu_seconds=sum(r['total_cpu_seconds'] for r in rows),
        total_trial_environment_steps=sum(r['environment_steps'] for r in rows),
        limitations=[
            'Short opening-heavy pilot, small beliefs (maximum 149 in the blocking trials); does not characterize long-game p95 or memory tails.',
            '100000 belief cap for memory isolation; no measured decision reached the cap.',
            'Misty v1.6 uses existing Stockfish 8 for leaf evaluation rather than the upstream deployment Stockfish 18.',
            'Misty search terminates on king capture; native referee terminates on king exposure. No production game rules were changed.',
            'PPO throughput uses one physical CPU core plus a disjoint Misty worker core on the shared allocation/GPU. Compare matched controls, not absolute live-dashboard rates.',
            'Frozen direct latency uses the FP32 evaluation reference; PPO throughput uses the actual BF16 trainer and CUDA graphs.',
            'Independent worker is an offline collector. The existing PPO trainer does not ingest those delayed trajectories; policy-version/staleness handling would be needed.',
            'The 172-label dataset proves integration, not playing strength or useful imitation accuracy.'
        ],production_pool_changed_by_experiment=False,
        recommendation='Keep batched frozen policies and cheap Stockfish for bulk PPO. Use a low-budget independent Misty worker for limited offline imitation/evaluation, with heldout expert checks; do not put Misty on the synchronous rollout path.')
    (folder/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);args=p.parse_args()
    result=summarize(args.folder.resolve())
    print(json.dumps({k:result[k] for k in ('short_control_environment_sps','long_control_environment_sps','synchronous','independent_workers','total_trial_wall_seconds')},indent=2))
