import {fileURLToPath, pathToFileURL} from 'node:url';
import path from 'node:path';
import fs from 'node:fs';
import {createHash} from 'node:crypto';

const here=path.dirname(fileURLToPath(import.meta.url));
export const source=path.resolve(here,'../../../.deps/obscuro-native');
const pins=JSON.parse(fs.readFileSync(path.resolve(here,'../config/obscuro_experiment.json'),'utf8'));
for(const [name,expected] of Object.entries(pins.runtime_sha256??{})){
  const actual=createHash('sha256').update(fs.readFileSync(path.join(source,name))).digest('hex');
  if(actual!==expected)throw Error('Obscuro runtime pin mismatch: '+name);
}
export const upstream=await import(pathToFileURL(path.join(source,'src/index.js')));
const {FogChess,boardToUnits,isKingInCheck,initialBoard,applyMoveToBoard}=upstream;
const types={p:'pawn',n:'knight',b:'bishop',r:'rook',q:'queen',k:'king'};
const letters={pawn:'p',knight:'n',bishop:'b',rook:'r',queen:'q',king:'k'};
export const square=i=>'abcdefgh'[i%8]+(1+(i>>3));
const opposite=c=>c==='white'?'black':'white';
const committed=new WeakSet();

export function actionUci(a){return a.from+a.to+(a.payload?.promote?letters[a.payload.promote]:'');}

// All boards passed to this definition are inferred search worlds, never the
// referee's board. The native environment loses immediately on self-exposure.
export const NativeFogChess={...FogChess,
  onActionCommitted(observation,player,action){
    if(committed.has(observation))throw Error('An own move was committed twice');
    committed.add(observation);FogChess.onActionCommitted(observation,player,action);
  },
  getResult(state){
    const last=opposite(state.activePlayers[0]);
    if(isKingInCheck(state.board,last))
      return {outcome:'win',winnerId:opposite(last),reason:'native-king-exposure'};
    return FogChess.getResult(state);
  },
};
upstream.setGame(NativeFogChess);

export function validateRequest(r){
  const allowed=new Set(['command','color','ply','view','own_ply','own_move','own_view','legal']);
  if(Object.keys(r).some(k=>!allowed.has(k)))throw Error('Unexpected decision input: hidden state is forbidden');
  if(r.command!=='choose'||![1,-1].includes(r.color)||!Number.isInteger(r.ply)||r.ply<0)
    throw Error('Invalid decision metadata');
  if(r.ply%2!==(r.color===-1?1:0))throw Error('Opponent requested on its inactive ply');
  for(const view of [r.view,...(r.own_ply>=0?[r.own_view]:[])])
    if(typeof view!=='string'||!/^[?\-PNBRQKpnbrqk]{64}$/.test(view))throw Error('Invalid fog view');
  if(!Array.isArray(r.legal)||!r.legal.length||r.legal.some(x=>!Number.isInteger(x.action)||x.action<0||x.action>=4672||!/^[a-h][1-8][a-h][1-8][qrbn]?$/.test(x.uci)))
    throw Error('Invalid native action mask');
}

export function seeded(seed){let s=seed>>>0;return ()=>{s=(s+0x6d2b79f5)>>>0;let t=Math.imul(s^(s>>>15),1|s);t^=t+Math.imul(t^(t>>>7),61|t);return ((t^(t>>>14))>>>0)/4294967296;};}

export class FogSession{
  constructor(color,settings,seed){
    this.color=color===1?'white':'black';this.settings=settings;this.players=[{id:'white'},{id:'black'}];
    this.known=initialBoard();this.taken=new Set();this.lastOwn=-1;this.pending=null;this.serial=0;
    this.rights={white:{kingSide:true,queenSide:true},black:{kingSide:true,queenSide:true}};
    this.rng=seeded(seed);
    this.agent=new upstream.ChessObscuroAgent({rng:this.rng,particles:settings.worlds,
      timeBudgetMs:settings.search_ms,sfDepth:settings.stockfish_depth,maxRounds:100,
      maxInfosets:6000,expandPerRound:24,cfrPerRound:10,finalCfr:100});
  }
  observation(view,ply,legal=[]){
    const board={},visibleSquares=[],used=new Set();
    // Piece identities are inferred from public setup and visible history.
    // No hidden physical-piece ID crosses the referee/process boundary.
    for(let i=0;i<64;i++){
      const ch=view[i],sq=square(i);if(ch==='?')continue;visibleSquares.push(sq);if(ch==='-')continue;
      const ownerId=ch===ch.toUpperCase()?'white':'black',type=types[ch.toLowerCase()];
      let p=this.known[sq];
      if(!p||p.ownerId!==ownerId||p.type!==type||used.has(p.id)||this.taken.has(p.id)){
        p=Object.values(this.known).find(p=>p&&p.ownerId===ownerId&&p.type===type&&!used.has(p.id)&&!this.taken.has(p.id)&&
          (ownerId===this.color||!Object.values(board).some(b=>b.id===p.id)));
        p=p??{id:ownerId[0]+'observed'+(++this.serial),ownerId,type};
      }
      board[sq]={...p,position:sq,alive:true};used.add(p.id);
    }
    for(const [sq,p] of Object.entries(this.known)){
      if(!p)continue;
      if(p.ownerId===this.color||visibleSquares.includes(sq)||used.has(p.id))delete this.known[sq];
    }
    Object.assign(this.known,board);
    const myRank=this.color==='white'?'1':'8',king=board['e'+myRank];
    if(!king||king.ownerId!==this.color||king.type!=='king')this.rights[this.color]={kingSide:false,queenSide:false};
    for(const [side,file] of [['kingSide','h'],['queenSide','a']]){
      const p=board[file+myRank];if(!p||p.ownerId!==this.color||p.type!=='rook')this.rights[this.color][side]=false;
    }
    let enPassantTarget=null;
    for(const {uci} of legal){const p=board[uci.slice(0,2)];
      if(p?.type==='pawn'&&uci[0]!==uci[2]&&!board[uci.slice(2,4)])enPassantTarget=uci.slice(2,4);}
    return {gameName:'Chess',players:this.players,turnNumber:Math.floor(ply/2)+1,
      activePlayers:[ply%2?'black':'white'],currentPhase:'action',board,units:boardToUnits(board),
      visibleSquares,viewerId:this.color,lastActions:null,
      gameSpecific:{fogOfWar:true,difficulty:100,aiTimeMs:null,inCheck:false,
        castlingRights:structuredClone(this.rights),enPassantTarget,halfMoveClock:0}};
  }
  async choose(r){
    validateRequest(r);
    if((r.color===1?'white':'black')!==this.color)throw Error('Perspective changed during the game');
    if(r.ply!==(this.pending?this.pending.ply+2:(r.color===1?0:1)))throw Error('Incomplete or repeated observation history');
    const began=performance.now();
    if(r.own_ply>=0&&r.own_ply>this.lastOwn){
      if(!this.pending||this.pending.uci!==r.own_move)throw Error('Own action history mismatch');
      const after=this.observation(r.own_view,r.own_ply);
      NativeFogChess.onActionObserved(after,this.color);this.lastOwn=r.own_ply;
    }
    const obs=this.observation(r.view,r.ply,r.legal);
    const generated=NativeFogChess.getLegalActions(obs,this.color);
    const byUci=new Map(generated.map(a=>[actionUci(a),a]));
    const missing=r.legal.filter(x=>!byUci.has(x.uci));
    if(missing.length)throw Error('Legal-action adapter mismatch: '+missing.map(x=>x.uci).join(','));
    const actions=r.legal.map(x=>byUci.get(x.uci));
    // Even a forced move must advance both belief trackers. Upstream's early
    // return for a singleton action otherwise skips this history update.
    NativeFogChess.sampleWorlds(obs,this.color,1,this.rng);
    const exact=upstream.getExactBelief(obs,this.color);
    upstream.resetLeafEvalStats();
    const action=await this.agent.chooseAction(obs,actions);
    if(!action)throw Error('Obscuro produced no action');
    if(!committed.has(obs))NativeFogChess.onActionCommitted(obs,this.color,action);
    const uci=actionUci(action),chosen=r.legal.find(x=>x.uci===uci);if(!chosen)throw Error('Obscuro chose outside native mask');
    if(action.isCapture&&obs.board[action.to])this.taken.add(obs.board[action.to].id);
    this.known=applyMoveToBoard(this.known,action);
    const applied=FogChess.applyActions(obs,[{playerId:this.color,action}]);this.rights=applied.gameSpecific.castlingRights;
    this.pending={uci,ply:r.ply};
    return {action:chosen.action,uci,seconds:(performance.now()-began)/1000,
      belief_size:exact.size??0,exact:!!exact.exact,sampled:!!exact.sampled,
      leaf_stats:upstream.getLeafEvalStats(),search_worlds:this.agent.lastAnalysis?.worlds??null};
  }
}
