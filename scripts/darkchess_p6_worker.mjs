import fs from 'node:fs';
import {createHash} from 'node:crypto';
import readline from 'node:readline';
import {P6Policy} from '../vendor/p6-browser-runtime/p6-policy.mjs';

const [weightsPath,metadataPath]=process.argv.slice(2);
const meta=JSON.parse(fs.readFileSync(metadataPath));
const bytes=fs.readFileSync(weightsPath);
const sha=createHash('sha256').update(bytes).digest('hex');
if(sha!==meta.sha256)throw Error('P6 checkpoint checksum mismatch');
const policy=new P6Policy(bytes.buffer.slice(bytes.byteOffset,bytes.byteOffset+bytes.length),meta);
let color=0,lastPly=-1,state=1;
const send=value=>process.stdout.write(JSON.stringify(value)+'\n');
const square=s=>'abcdefgh'.indexOf(s[0])+8*(Number(s[1])-1);
function random(){state=(Math.imul(state,1664525)+1013904223)>>>0;return state/4294967296;}
send({ready:true,sha256:sha,hidden:meta.hidden,layers:meta.layers,observations:996,actions:97});
for await(const line of readline.createInterface({input:process.stdin})){
  try{
    const r=JSON.parse(line);
    if(r.command==='new_game'){
      if(![1,-1].includes(r.color))throw Error('Invalid seat');
      color=r.color;lastPly=-1;state=r.seed>>>0;policy.reset();send({ready:true});continue;
    }
    const allowed=new Set(['command','color','turn','ply','observation','legal']);
    if(Object.keys(r).some(k=>!allowed.has(k)))throw Error('Unexpected information in P6 request');
    if(r.command!=='step'||r.color!==color||r.ply!==lastPly+1||r.turn!==(r.ply%2?-1:1))throw Error('Incomplete recurrent history');
    if(!Array.isArray(r.observation)||r.observation.length!==899||r.observation.some(v=>!Number.isFinite(v)))throw Error('Invalid fog observation');
    if(r.observation[897]!==Number(r.turn===color)||!Array.isArray(r.legal))throw Error('Observation perspective mismatch');
    if(r.turn!==color&&r.legal.length)throw Error('Opponent move information is forbidden');
    const moves=r.legal.map(m=>({from:square(m.uci.slice(0,2)),to:square(m.uci.slice(2,4)),promotion:m.uci.length===5?' pnbrqk'.indexOf(m.uci[4]):0,action:m.action}));
    const game={ply:r.ply,turn:r.turn,done:false,moves:()=>moves,observe:c=>{
      if(c!==color)throw Error('Perspective changed');return new Float32Array(r.observation);
    }};
    const started=performance.now();
    let move=null;
    if(r.turn===color)move=policy.move(game,color,random);else policy.observeInactive(game,color);
    lastPly=r.ply;
    send({action:move?.action??4672,seconds:(performance.now()-started)/1000,forwards:policy.forwards,active:r.turn===color});
  }catch(error){send({error:error.message});}
}
