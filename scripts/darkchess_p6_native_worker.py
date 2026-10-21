"""The fog-only P6 JSON protocol, using the verified CPU FP32 backend."""
import ctypes as C
import hashlib
import json
import math
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
weights,metadata=sys.argv[1:]
meta=json.loads(Path(metadata).read_text())
assert hashlib.sha256(Path(weights).read_bytes()).hexdigest()==meta['sha256']
lib=C.CDLL(str(ROOT/'build/p6_runtime.so'))
lib.p6_create.argtypes=[C.c_char_p];lib.p6_create.restype=C.c_void_p
lib.p6_reset.argtypes=[C.c_void_p]
lib.p6_forward.argtypes=[C.c_void_p,C.POINTER(C.c_float),C.c_int,C.POINTER(C.c_float)]
lib.p6_observation.argtypes=[C.POINTER(C.c_float),C.c_int,C.c_int,C.c_int,C.POINTER(C.c_float)]
policy=lib.p6_create(weights.encode())
if not policy:raise RuntimeError('Unable to load P6')
logits=(C.c_float*98)();observation=(C.c_float*996)()
def send(row):print(json.dumps(row),flush=True)
def square(text):return 'abcdefgh'.index(text[0])+8*(int(text[1])-1)
def place(move):return 64+(5-move['promotion'])*8+move['to']%8 if move['promotion'] else move['to']^(0 if color==1 else 56)
def choose(actions):
    global random_state
    actions=sorted(set(actions));maximum=max(logits[a] for a in actions)
    if not all(math.isfinite(logits[a]) for a in actions):raise ValueError('Nonfinite prediction')
    probabilities=[math.exp(logits[a]-maximum) for a in actions]
    random_state=(1664525*random_state+1013904223)&0xffffffff
    target=random_state/4294967296*sum(probabilities)
    for action,p in zip(actions,probabilities):
        target-=p
        if target<0:return action
    return actions[-1]
def forward(fog,ply,selected=-1,decode=False):
    global forwards
    lib.p6_observation(fog,color,ply,selected,observation)
    lib.p6_forward(policy,observation,int(decode),logits);forwards+=1

color=0;last_ply=-1;forwards=0;random_state=1
send(dict(ready=True,sha256=meta['sha256'],hidden=2048,layers=4,observations=996,actions=97,backend='native-fp32'))
for line in sys.stdin:
    try:
        r=json.loads(line)
        if r['command']=='new_game':
            if r['color'] not in [1,-1]:raise ValueError('Invalid seat')
            color=r['color'];last_ply=-1;forwards=0;random_state=r['seed']&0xffffffff
            lib.p6_reset(policy);send(dict(ready=True));continue
        if set(r)-{'command','color','turn','ply','observation','legal'}:raise ValueError('Unexpected P6 information')
        if r['command']!='step' or r['color']!=color or r['ply']!=last_ply+1 or r['turn']!=(-1 if r['ply']%2 else 1):raise ValueError('Invalid recurrent history')
        if len(r['observation'])!=899 or not all(math.isfinite(v) for v in r['observation']):raise ValueError('Invalid fog observation')
        active=r['turn']==color
        if r['observation'][897]!=int(active) or (not active and r['legal']):raise ValueError('Invalid observation perspective')
        fog=(C.c_float*899)(*r['observation']);began=time.monotonic();action=4672
        if active:
            moves=[dict(action=m['action'],from_=square(m['uci'][:2]),to=square(m['uci'][2:4]),promotion=' pnbrqk'.index(m['uci'][4]) if len(m['uci'])==5 else 0) for m in r['legal']]
            forward(fog,r['ply'],decode=True)
            selected=choose([m['from_']^(0 if color==1 else 56) for m in moves])^(0 if color==1 else 56)
            moves=[m for m in moves if m['from_']==selected]
            forward(fog,r['ply'],selected,True);destination=choose([place(m) for m in moves])
            action=next(m['action'] for m in moves if place(m)==destination)
        else:
            forward(fog,r['ply']);forward(fog,r['ply'])
        last_ply=r['ply'];send(dict(action=action,seconds=time.monotonic()-began,forwards=forwards,active=active))
    except Exception as error:send(dict(error=str(error)))
