#!/usr/bin/env python3
"""Record a game and create a portable observed / predicted / true-board replay."""
import argparse
import json
from pathlib import Path
import struct
import subprocess

ROOT = Path(__file__).resolve().parents[1]

HTML = r'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Darkchess · Board reconstruction replay</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f1;color:#243b30;font:14px system-ui,sans-serif}.wrap{max-width:1240px;margin:auto;padding:30px 25px}h1{font-size:27px;letter-spacing:-1px;margin:0 0 8px}p{color:#788679;line-height:1.65;font-size:12px}header{display:flex;justify-content:space-between;gap:20px;align-items:center}.tag{font:11px monospace;background:#e4ede2;border-radius:5px;padding:9px;color:#5e7c5c;white-space:nowrap}.boards{display:grid;grid-template-columns:repeat(3,1fr);gap:22px;margin-top:27px}.panel{background:white;border:1px solid #dce4d8;border-radius:9px;padding:18px}h2{font-size:14px;margin:0 0 5px}.caption{font-size:10px;color:#8f9e8e;margin-bottom:16px;min-height:16px}.board{display:grid;grid-template-columns:repeat(8,1fr);border-radius:5px;overflow:hidden}.sq{position:relative;aspect-ratio:1;display:flex;align-items:center;justify-content:center;font:clamp(19px,3.4vw,42px) Georgia,serif;background:#edf0de;border:0;color:#26382d;line-height:1;cursor:pointer;padding:0}.sq.dark{background:#b8c9a8}.sq.unknown{background:#516b5d;color:#d6e3d1;font:22px monospace}.sq.enemy{color:#a54839}.sq.selected{box-shadow:inset 0 0 0 3px #437cbd;z-index:1}.sq.wrong{outline:2px solid #c16e55;outline-offset:-3px}.sq .prob{position:absolute;bottom:2px;right:3px;font:8px monospace;color:#59724e}.sq .coord{position:absolute;top:2px;left:3px;font:7px monospace;opacity:.6}.controls{margin:25px 0 18px;background:white;padding:18px;border:1px solid #dce4d8;border-radius:8px;display:flex;gap:13px;align-items:center}button{font:inherit;border:1px solid #d7e1d3;background:#fff;border-radius:4px;padding:7px 12px;color:#3f6542;cursor:pointer}button:focus-visible{outline:3px solid #73a19b;outline-offset:2px}input[type=range]{flex:1;min-width:60px;accent-color:#428366}.readout{font:11px monospace;white-space:nowrap}.detail{display:grid;grid-template-columns:1fr 1fr;gap:22px}.stats{display:flex;gap:24px;flex-wrap:wrap}.stats strong{display:block;font:23px monospace;color:#386b47;margin-bottom:5px}.stats span{font-size:10px;color:#81937b}.bars{display:grid;gap:6px}.bar{display:grid;grid-template-columns:65px 1fr 50px;gap:9px;align-items:center;font:10px monospace}.track{height:7px;background:#edf1e8;border-radius:4px;overflow:hidden}.fill{height:100%;background:#73a77e}.muted{font-size:11px;color:#8a9a83}.legend{display:flex;justify-content:space-between;gap:20px;margin:15px 0;font-size:10px;color:#82937d}label{font-size:11px;color:#708467}footer{font-size:10px;line-height:1.7;color:#8a9b83;margin-top:23px}@media(max-width:760px){.wrap{padding:22px 15px}.boards{gap:10px}.panel{padding:10px}.sq{font-size:clamp(12px,4.6vw,32px)}h2{font-size:11px}.caption{font-size:8px;min-height:24px}.sq .prob{font-size:6px}.sq .coord{display:none}.detail{grid-template-columns:1fr}.controls{gap:7px;padding:10px}.readout{font-size:9px}button{padding:6px 8px;font-size:11px}.tag{display:none}h1{font-size:23px}.sq.unknown{font-size:14px}}
</style><main class="wrap"><header><div><h1>What the network believes.</h1><p>One recorded game. The agent sees the observed board; actual pieces are used only for supervision and this replay.</p></div><div class="tag" id="summary"></div></header>
<div class="boards"><section class="panel"><h2>Observed</h2><div class="caption">The policy’s actual partial observation</div><div class="board" id="observed"></div></section><section class="panel"><h2>Predicted</h2><div class="caption">Visible pieces + hidden-square class predictions</div><div class="board" id="predicted"></div></section><section class="panel"><h2>Actual · supervision only</h2><div class="caption">Full state, excluded from all policy inputs</div><div class="board" id="actual"></div></section></div>
<div class="legend"><span>Click any square to inspect its seven probabilities.</span><label><input type="checkbox" id="mistakes"> Highlight hidden-square prediction errors</label></div>
<div class="controls"><button id="back" aria-label="Previous ply">←</button><button id="play">▶ Play</button><button id="next" aria-label="Next ply">→</button><input id="slider" type="range" min="0" value="0" aria-label="Recorded ply"><span class="readout" id="position"></span></div>
<div class="detail"><section class="panel"><h2 id="prob-title">Selected square</h2><p id="prob-info"></p><div class="bars" id="bars"></div></section><section class="panel"><h2>Hidden squares in this frame</h2><p>Cross-entropy and metrics use only squares marked “?” in the observation.</p><div class="stats"><div><strong id="ce"></strong><span>cross-entropy</span></div><div><strong id="recall"></strong><span>exact piece recall</span></div><div><strong id="occupancy"></strong><span>occupancy accuracy</span></div></div><p id="counts"></p></section></div>
<footer>Each frame is captured before its action. Both players’ recurrent memories advance on every ply. Boards use the learner’s input orientation (black ranks flipped); uppercase symbols represent own pieces. Occupancy uses P(enemy) ≥ 0.5; exact-piece recall requires the correct seven-way class. Probabilities represent uncertainty, rather than a guaranteed reconstruction.</footer></main>
<script>const game=__GAME_DATA__;
const glyph={P:'♙',N:'♘',B:'♗',R:'♖',Q:'♕',K:'♔',p:'♟',n:'♞',b:'♝',r:'♜',q:'♛',k:'♚','-':'','?':'?'};const classes=['empty','pawn','knight','bishop','rook','queen','king'],symbols='-pnbrqk';let frame=0,selected=Math.max(0,game.frames[0].observed.indexOf('?')),timer=null;
const el=id=>document.getElementById(id),pct=n=>(n*100).toFixed(1)+'%';const coord=s=>'abcdefgh'[s%8]+(Math.floor(s/8)+1);el('slider').max=game.frames.length-1;el('summary').textContent=game.color+' · '+game.frame_count+' plies · '+({1:'win',0:'draw','-1':'loss'}[game.outcome]);
function render(){let f=game.frames[frame],loss=0,hidden=0,pieces=0,recall=0,accuracy=0;for(let s=0;s<64;s++)if(f.observed[s]==='?'){let p=f.probabilities[s],target=symbols.indexOf(f.actual[s]),prediction=p.indexOf(Math.max(...p));if(target<0)throw Error('Hidden own piece in recording');hidden++;loss-=Math.log(Math.max(p[target],1e-30));if(target>0){pieces++;recall+=prediction===target}accuracy+=((1-p[0]>=.5)===(target>0))}
for(let kind of ['observed','predicted','actual']){el(kind).replaceChildren();for(let rank=7;rank>=0;rank--)for(let file=0;file<8;file++){let s=rank*8+file,p=f.probabilities[s],hiddenSquare=f.observed[s]==='?',prediction=symbols[p.indexOf(Math.max(...p))],symbol=kind==='observed'?f.observed[s]:kind==='actual'?f.actual[s]:hiddenSquare?prediction:f.observed[s];let b=document.createElement('button');b.className='sq'+((rank+file)%2===0?' dark':'')+(symbol==='?'?' unknown':'')+('pnbrqk'.includes(symbol)&&symbol!=='-'?' enemy':'')+(s===selected?' selected':'');if(el('mistakes').checked&&hiddenSquare&&prediction!==f.actual[s]&&kind!=='observed')b.className+=' wrong';b.title=coord(s)+' · '+(kind==='predicted'&&hiddenSquare?classes[p.indexOf(Math.max(...p))]+' '+pct(Math.max(...p)):symbol);b.setAttribute('aria-label',b.title);b.appendChild(document.createTextNode(glyph[symbol]||''));let c=document.createElement('span');c.className='coord';c.textContent=coord(s);b.appendChild(c);if(kind==='predicted'&&hiddenSquare){let v=document.createElement('span');v.className='prob';v.textContent=Math.round((1-p[0])*100)+'%';v.title='Enemy occupancy probability';b.appendChild(v)}b.onclick=()=>{selected=s;render()};el(kind).appendChild(b)}}
el('position').textContent='Ply '+f.ply+' / '+(game.frame_count-1)+' · '+(f.learnerTurn?'learner':'opponent')+' '+f.move;el('slider').value=frame;el('prob-title').textContent=coord(selected)+' · '+(f.observed[selected]==='?'?'hidden':'visible · excluded from loss');el('prob-info').textContent='Actual: '+(f.actual[selected]==='-'?'empty':f.actual[selected])+' · P(enemy) '+pct(1-f.probabilities[selected][0]);el('bars').replaceChildren();f.probabilities[selected].forEach((p,c)=>{let row=document.createElement('div');row.className='bar';let name=document.createElement('span');name.textContent=classes[c];let track=document.createElement('div');track.className='track';let fill=document.createElement('div');fill.className='fill';fill.style.width=(p*100)+'%';track.appendChild(fill);let value=document.createElement('span');value.textContent=pct(p);row.append(name,track,value);el('bars').appendChild(row)});el('ce').textContent=hidden?(loss/hidden).toFixed(3):'n/a';el('recall').textContent=pieces?pct(recall/pieces):'n/a';el('occupancy').textContent=hidden?pct(accuracy/hidden):'n/a';el('counts').textContent=hidden+' hidden squares · '+pieces+' hidden enemy pieces. Predicted-square corner numbers show P(enemy).'}
function stop(){clearInterval(timer);timer=null;el('play').textContent='▶ Play'}function jump(n){frame=Math.max(0,Math.min(game.frames.length-1,n));render()}el('back').onclick=()=>{stop();jump(frame-1)};el('next').onclick=()=>{stop();jump(frame+1)};el('slider').oninput=e=>{stop();jump(+e.target.value)};el('mistakes').onchange=render;el('play').onclick=()=>{if(timer){stop();return}if(frame===game.frames.length-1)frame=0;timer=setInterval(()=>{if(frame===game.frames.length-1){stop();return}jump(frame+1)},700);el('play').textContent='Ⅱ Pause'};document.addEventListener('keydown',e=>{if(e.key==='ArrowLeft'){stop();jump(frame-1)}if(e.key==='ArrowRight'){stop();jump(frame+1)}});render();
</script></html>'''


def render(game):
    if game.get("format") != 1 or not game.get("frames"):
        raise ValueError("Recording has no frames")
    if game["frame_count"] != len(game["frames"]):
        raise ValueError("Incomplete recording")
    for frame in game["frames"]:
        if len(frame["observed"]) != 64 or len(frame["actual"]) != 64 or len(frame["probabilities"]) != 64:
            raise ValueError("Invalid recorded board")
        for p in frame["probabilities"]:
            if len(p) != 7 or not all(0 <= x <= 1 for x in p) or abs(sum(p) - 1) > 0.00001:
                raise ValueError("Invalid class probabilities")
    # Prevent recording strings from terminating the inline script element.
    return HTML.replace("__GAME_DATA__", json.dumps(game, allow_nan=False).replace("<", "\\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--head", type=Path)
    parser.add_argument("--opponent", default="uniform_random")
    parser.add_argument("--opponent-hidden", type=int)
    parser.add_argument("--opponent-layers", type=int)
    parser.add_argument("--seed", type=int, default=20261014)
    parser.add_argument("--color", choices=["white", "black"], default="white")
    parser.add_argument("--visible-king-safety", action="store_true")
    parser.add_argument("--max-plies", type=int, default=10000)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/board-reconstruction-replay.html")
    args = parser.parse_args()
    weights = args.weights.resolve()
    head = args.head.resolve() if args.head else Path(str(weights) + ".recon")
    with head.open("rb") as stream:
        magic, version, hidden, outputs = struct.unpack("<4I", stream.read(16))
    if magic != 0x44435231 or version != 1 or outputs != 448:
        parser.error("Invalid reconstruction sidecar")
    tail = weights.stat().st_size // 4 - hidden * (899 + 4674)
    if tail <= 0 or tail % (3 * hidden * hidden):
        parser.error("Policy checkpoint does not match the reconstruction head")
    layers = tail // (3 * hidden * hidden)
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    recording = output.with_suffix(".json")
    opponent = args.opponent if args.opponent == "uniform_random" else str(Path(args.opponent).resolve())
    command = [str(ROOT / "build/evaluate_darkchess_gpu"), "record", str(weights), str(head), str(hidden),
               str(layers), opponent, str(args.opponent_hidden or hidden), str(args.opponent_layers or layers),
               str(args.seed), args.color, str(args.max_plies), str(recording)]
    if args.visible_king_safety:
        command.append("1")
    subprocess.run(command, check=True, cwd=ROOT)
    game = json.loads(recording.read_text())
    output.write_text(render(game))
    print(output)


if __name__ == "__main__":
    main()
