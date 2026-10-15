#!/usr/bin/env python3
"""Small offline live dashboard. Reads existing logs; never runs game evaluations."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time

METHODS=('baseline','reconstruction','branching')


def lines(path):
    if not path.exists():return []
    output=[]
    for line in path.read_text().splitlines():
        try:output.append(json.loads(line))
        except json.JSONDecodeError:pass  # Native writers may be midway through a line.
    return output


def snapshot(folder, include_gpu=True):
    state=json.loads((folder/'registry.json').read_text())
    workers={}
    for method in METHODS:
        directory=folder/'workers'/method
        worker=json.loads((directory/'worker.json').read_text())
        active_path=directory/'active.json'
        active=json.loads(active_path.read_text()) if active_path.exists() else {}
        path=Path(active.get('metrics',directory/'missing.jsonl'))
        if path.exists():
            with path.open('rb') as stream:
                stream.seek(max(0,path.stat().st_size-64000))
                tail=stream.read().decode(errors='replace').splitlines()
            records=[]
            for line in tail:
                try:records.append(json.loads(line))
                except json.JSONDecodeError:pass
            metrics=records[-1]['metrics'] if records else {}
        else:metrics={}
        history=[]
        history_glob=worker['variant']+'_*.eval.jsonl' if worker.get('variant') else '*.eval.jsonl'
        for path in sorted((directory/'metrics').glob(history_glob)):
            for record in lines(path):
                m=record['metrics']
                history.append({'at':record['wall_time'],'steps':m['agent_steps'],
                    'mean':m['eval/mean_win_rate'],'minimum':m['eval/minimum_win_rate'],
                    'version':m.get('eval/pool_version',m['shared/pool_version'])})
        workers[method]={'status':worker['status'],'host':worker.get('host'),
            'job':worker.get('job'),'steps':max(worker['total_steps'],worker['run_base_steps']+metrics.get('agent_steps',0)),
            'metrics':metrics,'history':history[-500:], 'last':worker.get('last_evaluation'),
            'algorithm':worker.get('algorithm',method),'variant':worker.get('variant',method),
            'displayName':worker.get('display_name')}
    gpu=''
    if include_gpu:
        try:
            result=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu',
                '--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=3)
            if result.returncode==0:gpu=result.stdout.strip().splitlines()[0]
        except (OSError,subprocess.TimeoutExpired):pass
    return {'at':time.time(),'started':state['created_at'],'version':state['version'],
        'archive_count':len(state['archive']),'workers':workers,'gpu':gpu,
        'pool':[{'id':b['id'],'method':b.get('method','baseline'),'recent':i<4}
                for i,ident in enumerate(state['pool']) for b in state['archive'] if b['id']==ident],
        'promotions':[{'id':b['id'],'method':b.get('method','baseline'),'at':b['created_at']}
                      for b in reversed(state['archive'][-8:])],
        'initial':state['selection']['best']['mean_score']}


HTML='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="15"><title>Dark Chess · Shared training</title>
<style>
:root{font:15px system-ui,sans-serif;color:#202c3e;background:#f4f6f9}*{box-sizing:border-box}body{margin:0 auto;max-width:1220px;padding:30px 24px}h1{margin:0;font-size:28px;letter-spacing:-.7px}h2{font-size:16px;margin:0 0 14px}.sub{color:#68778b;font-size:13px;line-height:1.6}.top{display:flex;justify-content:space-between;align-items:center;gap:20px;margin-bottom:23px}.pill{border:1px solid #dce3ec;border-radius:20px;padding:6px 11px;background:#fff;font-size:12px}.cards{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}.card,.panel{border:1px solid #e0e5ed;background:white;border-radius:12px;padding:20px}.card{border-top:3px solid var(--accent)}.label{font-size:12px;color:#6b7889}.value{font-size:31px;line-height:1.4;font-weight:650;letter-spacing:-1px}.row{display:flex;justify-content:space-between;gap:12px;margin:11px 0;font-size:13px}.panel{margin-top:18px}.charthead{display:flex;justify-content:space-between;align-items:center}button{font:inherit;font-size:12px;border:1px solid #d9e1eb;background:#fff;border-radius:6px;padding:6px 10px;cursor:pointer}button.on{background:#eaf0f8;border-color:#94a7c1}svg{width:100%;height:300px;overflow:visible}.lower{display:grid;grid-template-columns:1.5fr 1fr;gap:18px}.pool{display:grid;grid-template-columns:repeat(4,1fr);gap:9px}.bot{border:1px solid #e2e7ee;border-left:3px solid var(--accent);padding:10px;border-radius:7px;font-size:13px}.bot small{display:block;color:#788597;margin-top:3px}.dot{width:7px;height:7px;background:#32a67a;display:inline-block;border-radius:50%;margin-right:6px}.status{font-size:12px;color:#68778b}.bar{height:7px;background:#e7ebf2;border-radius:5px;overflow:hidden}.bar span{height:100%;background:#7891b6;display:block}table{width:100%;border-collapse:collapse;font-size:12px}td{padding:7px 0;border-bottom:1px solid #edf0f5}footer{padding:19px 2px;font-size:12px;color:#7c8999}.empty{fill:#8c98a8;font-size:13px}.legend{display:flex;gap:15px;font-size:12px;margin-bottom:12px}@media(max-width:750px){.cards,.lower{grid-template-columns:1fr}.pool{grid-template-columns:repeat(2,1fr)}.top{align-items:flex-start}.value{font-size:27px}}
</style><header class="top"><div><h1>Dark Chess <span style="color:#8794a5;font-weight:400">/ shared league</span></h1><div class="sub">Three independent networks · one opponent pool · no uniform-random opponents</div></div><div class="pill" id="hardware"></div></header>
<div class="cards" id="cards"></div>
<section class="panel"><div class="charthead"><h2>Promotion checks</h2><div><button id="minimum" class="on">Weakest opponent</button> <button id="mean">Pool average</button></div></div><div class="legend" id="legend"></div><svg id="chart" viewBox="0 0 1100 300" role="img" aria-label="Win rate against the shared opponent pool over training steps"></svg><div class="sub">Complete games from the initial position. Dashed line: 90% promotion threshold. Lines break when the pool changes; scores across different pool versions face different opponents.</div></section>
<div class="lower"><section class="panel"><h2 id="pooltitle"></h2><div class="pool" id="pool"></div><div class="sub" style="margin-top:13px">Four newest + four sampled older bots. Qualified contributions from every method feed all three learners.</div></section><section class="panel"><h2>Recent frozen bots</h2><table id="promotions"></table></section></div>
<footer id="footer"></footer><script type="application/json" id="data">__DATA__</script><script>
const D=JSON.parse(document.getElementById('data').textContent),colors={baseline:'#3678bd',reconstruction:'#be7b21',branching:'#27947b'},names={baseline:'Baseline PPO',reconstruction:'Board reconstruction',branching:'Snapshot branching'},specs={baseline:'Ordinary initial-position self-play',reconstruction:'Hidden-board prediction · λ = 1',branching:'Random starts · requested 40 / 40 / 20'};
const $=id=>document.getElementById(id),fmt=n=>n==null?'—':Intl.NumberFormat('en',{notation:'compact',maximumFractionDigits:1}).format(n),pct=n=>n==null?'—':(n*100).toFixed(1)+'%',val=(n,p=3)=>n==null?'—':Number(n).toFixed(p),date=t=>new Date(t).toLocaleString('en-US',{timeZone:'America/New_York',month:'short',day:'numeric',hour:'numeric',minute:'2-digit'});
$('hardware').textContent='node1804 · 1 GPU · '+(D.gpu?D.gpu.split(',')[0]:'L40S');
for(const [key,w] of Object.entries(D.workers)){const m=w.metrics,black=m['branch/black_transition_fraction']??m['env/black_transition_fraction'];let extra=key==='reconstruction'?`<div class="row"><span>Reconstruction loss</span><b>${val(m['aux/board_reconstruction_loss'])}</b></div><div class="row"><span>Hidden-piece recall / occupancy</span><b>${pct(m['aux/hidden_piece_recall'])} / ${pct(m['aux/occupancy_accuracy'])}</b></div>`:key==='branching'?`<div class="row"><span>Branches consumed</span><b>${fmt(m['branch/consumed'])}</b></div><div class="row"><span>Actual initial / middle / end starts</span><b>${pct(m['branch/start_initial_fraction'])} / ${pct(m['branch/start_middle_fraction'])} / ${pct(m['branch/start_end_fraction'])}</b></div>`:`<div class="row"><span>Policy loss</span><b>${val(m['loss/policy'])}</b></div><div class="row"><span>Completed games / sec</span><b>${fmt(m['games/per_second'])}</b></div>`;
$('cards').insertAdjacentHTML('beforeend',`<article class="card" style="--accent:${colors[key]}"><div style="display:flex;justify-content:space-between"><h2>${names[key]}</h2><span class="status"><i class="dot" style="background:${w.status==='training'?'#32a67a':'#d69b31'}"></i>${w.status}</span></div><div class="sub">${specs[key]}</div><div class="value">${fmt(w.steps)} <span style="font-size:12px;color:#8490a0;font-weight:400;letter-spacing:0">agent steps</span></div><div class="row"><span>Steps / sec</span><b>${fmt(m.SPS)}</b></div><div class="row"><span>Last weakest-opponent win rate</span><b>${pct(w.last?Math.min(...Object.values(w.last.win_rates)):null)}</b></div>${extra}<div class="row"><span>Black transition exposure</span><b>${pct(black)}</b></div><div class="bar"><span style="width:${(black??.5)*100}%"></span></div></article>`)}
$('legend').innerHTML=Object.keys(names).map(k=>`<span style="color:${colors[k]}">● ${names[k]}</span>`).join('');
$('pooltitle').textContent=`Shared pool · version ${D.version} · ${D.archive_count} frozen bots`;
$('pool').innerHTML=D.pool.map(b=>`<div class="bot" style="--accent:${colors[b.method]}"><b>${b.id}</b><small>${names[b.method]} · ${b.recent?'recent':'older'}</small></div>`).join('');
$('promotions').innerHTML=D.promotions.map(b=>`<tr><td><b>${b.id}</b></td><td style="color:${colors[b.method]}">${names[b.method]}</td><td>${date(b.at)}</td></tr>`).join('');
$('footer').textContent=`Updated ${date(D.at*1000)} Eastern · refreshes every 15 seconds · reads existing logs; no extra games · initial checkpoint pool score ${(D.initial*100).toFixed(1)}%.`;
function draw(metric){const svg=$('chart'),W=1100,H=300,L=48,R=15,T=15,B=35;let all=Object.values(D.workers).flatMap(w=>w.history),maximum=Math.max(1,...all.map(p=>p.steps/1e6));let x=n=>L+(n/1e6)/maximum*(W-L-R),y=n=>T+(1-n)*(H-T-B);let out='';for(let i=0;i<=4;i++){let p=i*.25;out+=`<line x1="${L}" y1="${y(p)}" x2="${W-R}" y2="${y(p)}" stroke="#e8edf4"/><text x="${L-8}" y="${y(p)+4}" text-anchor="end" fill="#7b889a" font-size="11">${i*25}%</text>`}out+=`<line x1="${L}" y1="${y(.9)}" x2="${W-R}" y2="${y(.9)}" stroke="#c39340" stroke-dasharray="5 5"/>`;for(let i=0;i<=4;i++){let n=maximum*i/4;out+=`<text x="${x(n*1e6)}" y="${H-12}" text-anchor="middle" fill="#7b889a" font-size="11">${n.toFixed(1)}M</text>`}for(const [key,w] of Object.entries(D.workers)){let previous=null;for(const p of w.history){if(previous&&previous.version===p.version)out+=`<line x1="${x(previous.steps)}" y1="${y(previous[metric])}" x2="${x(p.steps)}" y2="${y(p[metric])}" stroke="${colors[key]}" stroke-width="2"/>`;out+=`<circle cx="${x(p.steps)}" cy="${y(p[metric])}" r="4" fill="${colors[key]}"><title>${names[key]} · ${pct(p[metric])} · pool v${p.version} · ${fmt(p.steps)} steps</title></circle>`;previous=p}}if(!all.length)out+=`<text x="550" y="145" text-anchor="middle" class="empty">Waiting for the first saved promotion check. Training progress above updates between checks.</text>`;svg.innerHTML=out;for(const k of ['mean','minimum'])$(k).classList.toggle('on',k===metric)}
for(const k of ['mean','minimum'])$(k).onclick=()=>draw(k);draw('minimum');
</script></html>'''


def render(data):
    return HTML.replace('__DATA__',json.dumps(data,allow_nan=False).replace('<','\\u003c'))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--state',type=Path,required=True)
    p.add_argument('--output',type=Path)
    p.add_argument('--watch',action='store_true')
    p.add_argument('--interval',type=float,default=15)
    args=p.parse_args();folder=args.state.resolve()
    with (folder/'dashboard.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        while True:
            data=snapshot(folder);html=render(data)
            paths=[folder/'dashboard.html']
            if args.output:paths.append(args.output)
            for path in paths:
                path.parent.mkdir(parents=True,exist_ok=True)
                temp=path.with_suffix('.tmp.html');temp.write_text(html);temp.replace(path)
            if not args.watch:break
            time.sleep(max(5,args.interval))


if __name__=='__main__':main()
