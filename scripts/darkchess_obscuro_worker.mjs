import fs from 'node:fs';
import readline from 'node:readline';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {FogSession,upstream} from './obscuro_adapter.mjs';

const root=path.resolve(path.dirname(fileURLToPath(import.meta.url)),'..');
const settings=JSON.parse(fs.readFileSync(path.join(root,'config/obscuro_experiment.json'),'utf8'));
if(process.env.OBSCURO_SEARCH_MS)settings.search_ms=Number(process.env.OBSCURO_SEARCH_MS);
if(process.env.OBSCURO_WORLDS)settings.worlds=Number(process.env.OBSCURO_WORLDS);
if(process.env.OBSCURO_DEPTH)settings.stockfish_depth=Number(process.env.OBSCURO_DEPTH);
const cache=process.env.OBSCURO_CACHE_DIR??path.join(root,'logs/obscuro-cache');fs.mkdirSync(cache,{recursive:true});upstream.setCacheDir(cache);
upstream.setOverrides({chess:{EXACT_BELIEF_CAP:settings.belief_cap}});
let session;
const cpu=()=>process.cpuUsage();
const send=x=>process.stdout.write(JSON.stringify(x)+'\n');
console.log=(...args)=>console.error(...args);
try{
  if(!await upstream.available())throw Error('Vendored Stockfish 18 evaluator is unavailable');
  send({ready:true,settings,stockfish:'18 lite single-thread WASM'});
  for await(const line of readline.createInterface({input:process.stdin,crlfDelay:Infinity})){
    try{
      const r=JSON.parse(line);
      if(r.command==='new_game'){
        if(Object.keys(r).some(k=>!['command','color','seed'].includes(k)))throw Error('Unexpected initialization input');
        session=new FogSession(r.color,settings,r.seed);send({new_game:true});continue;
      }
      if(r.command==='quit'){send({quit:true});break;}
      if(!session)throw Error('Initialize a game first');
      const start=cpu(),result=await session.choose(r),used=process.cpuUsage(start);
      send({...result,cpu_seconds:(used.user+used.system)/1e6});
    }catch(error){send({error:error.message});}
  }
}finally{await upstream.quit();}
