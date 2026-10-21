"""Replay a recorded P6 trial, checking seeds, native outcomes and RNN clocks."""
import argparse
import hashlib
import json
from pathlib import Path

from misty_native import Native
from evaluate_misty_match import summarize

def verify(folder,expected):
    inputs=json.loads((folder/'inputs.json').read_text())
    for name,sha in [('reconstruction.bin',inputs['reconstruction_sha256']),('p6.bin',inputs['p6']['sha256'])]:
        assert hashlib.sha256((folder/'inputs'/name).read_bytes()).hexdigest()==sha
    rows=[json.loads(line) for line in (folder/'games.jsonl').read_text().splitlines()]
    decisions=[json.loads(line) for line in (folder/'decisions.jsonl').read_text().splitlines()]
    by_game={}
    for row in decisions:by_game.setdefault((row['pair'],row['color']),[]).append(row)
    assert len(rows)==expected and len({(r['pair'],r['reconstruction_color']) for r in rows})==expected
    seed_pairs={}
    native=Native()
    for row in rows:
        assert row['status']=='complete'
        seed_pairs.setdefault(row['pair'],set()).add(row['seed'])
        if inputs.get('seed_style')=='hashed':
            expected_seed=int.from_bytes(hashlib.sha256(f"{inputs['seed']}:{row['pair']}".encode()).digest()[:4],'little')
            assert row['seed']==expected_seed
        game=native.lib.game_create()
        try:
            for move in row['moves']:
                meta=native.metadata(game)
                assert not meta[5] and meta[0]==move['color'] and meta[3]==move['ply']
                action=native.moves(game,meta[0])[move['uci']]
                assert native.lib.game_step(game,action,10000)>=0
            meta=native.metadata(game)
            assert meta[5] and meta[6]==row['winner'] and meta[3]==row['plies']
            assert meta[6]*row['reconstruction_color']==row['result']
            observed=by_game[(row['pair'],row['reconstruction_color'])]
            assert len(observed)==row['plies']
            for index,item in enumerate(observed):
                assert item['ply']==index and item['forwards']==2*(index+1)
                assert item['active']==((1 if index%2==0 else -1)==-row['reconstruction_color'])
        finally:native.lib.bridge_free(game)
    assert all(len(seeds)==1 for seeds in seed_pairs.values())
    assert len({next(iter(seeds)) for seeds in seed_pairs.values()})==expected//2
    report=dict(replayed_games=len(rows),recorded_plies=sum(r['plies'] for r in rows),
        distinct_paired_seeds=len(seed_pairs),model_hashes_verified=True,recurrent_clocks_verified=True,
        **summarize(rows))
    (folder/'verification.json').write_text(json.dumps(report,indent=2)+'\n')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('--games',type=int,required=True)
    args=p.parse_args();print(json.dumps(verify(args.folder,args.games)))
