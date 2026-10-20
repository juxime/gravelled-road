// Full boards here are public test fixtures used only to produce fog views.
import assert from 'node:assert/strict';
import {upstream,NativeFogChess,actionUci,source} from '../scripts/obscuro_adapter.mjs';
import {pathToFileURL} from 'node:url';
const {fromBoardObject}=await import(pathToFileURL(source+'/src/exactBelief.js'));
let state=NativeFogChess.createInitialState();let survived=0;
for(const uci of ['e2e4','e7e5','f1c4','g8f6','d2d3','b8c6','g1f3','f8c5']){
  const color=state.activePlayers[0],obs=NativeFogChess.getVisibleState(state,color);
  NativeFogChess.sampleWorlds(obs,color,1,()=>.41);
  const exact=upstream.getExactBelief(obs,color);assert(exact.exact);
  const truth=fromBoardObject(state.board,state.gameSpecific.castlingRights,state.gameSpecific.enPassantTarget);
  // The filter sees only obs; the ground-truth fixture is checked afterwards.
  let found=false;
  for(let i=0;i<exact.size;i++){
    const p=exact.positionsAt([i])[0],candidate=fromBoardObject(p.board,p.cr,p.ep);
    if(candidate.every((v,k)=>v===truth[k])){found=true;break;}
  }
  assert(found,'The real position was excluded by the fog-only history');survived++;
  const action=NativeFogChess.getLegalActions(obs,color).find(a=>actionUci(a)===uci);assert(action);
  NativeFogChess.onActionCommitted(obs,color,action);
  state=NativeFogChess.applyActions(state,[{playerId:color,action}]);
  NativeFogChess.onActionObserved(NativeFogChess.getVisibleState(state,color),color);
}
console.log(JSON.stringify({observed_plies:8,truth_survived:survived}));
