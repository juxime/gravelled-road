// Differential tests use public fixture positions. This program never chooses
// agent moves and is separate from the fog-only opponent process.
import readline from 'node:readline';
import {upstream,NativeFogChess,actionUci,square,validateRequest} from './obscuro_adapter.mjs';
for await(const line of readline.createInterface({input:process.stdin,crlfDelay:Infinity})){
  try{
    const r=JSON.parse(line);
    if(r.command==='validate'){validateRequest(r.request);console.log(JSON.stringify({valid:true}));continue;}
    const f=upstream.fromFEN(r.fen),fields=r.fen.split(' ');
    const state=NativeFogChess.createInitialState(undefined,{...f,turnNumber:Number(fields[5]),fogOfWar:true});
    const views={};
    for(const color of ['white','black']){
      const obs=NativeFogChess.getVisibleState(state,color),visible=new Set(obs.visibleSquares);
      const sym={pawn:'p',knight:'n',bishop:'b',rook:'r',queen:'q',king:'k'};
      views[color]=Array.from({length:64},(_,i)=>{const sq=square(i),p=obs.board[sq];
        return !visible.has(sq)?'?':!p?'-':p.ownerId==='white'?sym[p.type].toUpperCase():sym[p.type];}).join('');
    }
    const obs=NativeFogChess.getVisibleState(state,f.toMove);
    console.log(JSON.stringify({views,moves:NativeFogChess.getLegalActions(obs,f.toMove).map(actionUci),result:NativeFogChess.getResult(state)}));
  }catch(error){console.log(JSON.stringify({error:error.message}));}
}
