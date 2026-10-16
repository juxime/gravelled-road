#!/usr/bin/env python3
"""Export experimental labels in the existing recurrent imitation NPZ format."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def export(source,destination):
    destination.mkdir(parents=True,exist_ok=False)
    sequences=[];total=supervised_squares=0
    for path in sorted(source.glob('*/labels.jsonl')):
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        private=path.parent/'collector.targets.jsonl'
        if private.exists():
            originals={(r['episode'],r['ply']):r for r in rows}
            rows=[json.loads(line) for line in private.read_text().splitlines()]
            for row in rows:
                if row['teacher_action']!=-100:
                    teacher=originals[(row['episode'],row['ply'])]
                    if row['teacher_action']!=teacher['teacher_action']:
                        raise ValueError('Referee/worker target mismatch')
                    if not np.allclose(row['observation'],teacher['observation'],rtol=0,atol=1e-7):
                        raise ValueError('Referee/worker observation mismatch')
        games=defaultdict(list)
        for row in rows:games[row['episode']].append(row)
        for episode,frames in sorted(games.items()):
            frames.sort(key=lambda r:r['ply'])
            if [f['ply'] for f in frames]!=list(range(len(frames))):
                raise ValueError('Missing/duplicate recurrent observation in '+str(path)+':'+episode)
            observations=np.asarray([f['observation'] for f in frames],dtype=np.float32)
            legal=np.zeros((len(frames),4673),dtype=np.bool_)
            teacher=np.asarray([f['teacher_action'] for f in frames],dtype=np.int64)
            boards=np.asarray([f.get('board_targets',[-100]*64) for f in frames],dtype=np.int64)
            for i,frame in enumerate(frames):
                legal[i,frame['legal_actions'] or [4672]]=True
                if teacher[i]!=-100 and not legal[i,teacher[i]]:raise ValueError('Illegal teacher target')
            if observations.shape!=(len(frames),899):raise ValueError('Wrong observation shape')
            count=int((teacher!=-100).sum())
            if not count:continue
            target=destination/f'sequence_{len(sequences):05d}.npz'
            np.savez_compressed(target,observations=observations,legal=legal,teacher=teacher,
                human=np.full_like(teacher,-100),board_targets=boards)
            group=path.parent.name+':'+episode
            sequences.append(dict(path=str(target.resolve()),sha256=digest(target),game=group,group=group,
                color=frames[0]['color'],frames=len(frames),labels=count,
                split='validation' if int(hashlib.sha256(group.encode()).hexdigest(),16)%5==0 else 'train'))
            total+=count;supervised_squares+=int((boards!=-100).sum())
    if len(sequences)>1:
        sequences[0]['split']='validation';sequences[-1]['split']='train'
    manifest=dict(format=1,teacher_id='misty-v1.6-rust-native-fog-pilot',teacher_labels=total,
        source=str(source.resolve()),sequences=sequences,no_full_board_in_student_inputs=True,
        expert_data_included=False,auxiliary_hidden_square_labels=supervised_squares,
        offturn_targets=-100,split='whole game; pilot only, not a strength/accuracy validation set',
        rule_note='Native game ends on king exposure; Misty search uses king-capture terminal semantics')
    (destination/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    return dict(sequences=len(sequences),teacher_labels=total,auxiliary_hidden_square_labels=supervised_squares)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('destination',type=Path)
    args=p.parse_args();print(json.dumps(export(args.source,args.destination)))
