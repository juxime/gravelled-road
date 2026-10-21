// FP32 browser inference for the pinned upstream architecture-1 checkpoint.
// Layout: encoder, decoder, then (3H x H matrix, H RMSNorm weights) per layer.
const f = Math.fround;
const sigmoid = x => {
  const z = f(Math.exp(f(-Math.abs(x))));
  return x >= 0 ? f(1 / f(1 + z)) : f(z / f(1 + z));
};
const lerp = (a,b,w) => {
  const diff=f(b-a);
  return Math.abs(w)<.5 ? f(a+f(w*diff)) : f(b-f(diff*f(1-w)));
};

function linear(w,offset,x,out) {
  const size=x.length;
  for(let row=0;row<out.length;row++) {
    let sum=0,at=offset+row*size;
    for(let i=0;i<size;i++) sum=f(sum+f(x[i]*w[at+i]));
    out[row]=sum;
  }
}

export function observePick(game,color,selected=-1) {
  if(selected>=0 && game.turn!==color) throw Error('Inactive seats cannot see a selected square.');
  const obs=new Float32Array(996);
  obs.set(game.observe(color));
  if(selected>=0) {
    obs[899]=1;
    obs[900+(selected^(color===1?0:56))]=1;
  }
  for(let k=0;k<16;k++) {
    const period=f(4*f(Math.pow(4096,f(k/15))));
    const phase=f(f(f(6.283185307179586)*game.ply)/period);
    obs[964+2*k]=Math.sin(phase);obs[965+2*k]=Math.cos(phase);
  }
  return obs;
}

export function placeAction(move,color) {
  return move.promotion ? 64+(5-move.promotion)*8+move.to%8 : move.to^(color===1?0:56);
}

export class P6Policy {
  constructor(buffer,meta) {
    if(meta.arch_variant!==1||meta.policy_format!==3||meta.observations!==996||meta.actions!==97)
      throw Error('Unsupported Gravel Road checkpoint.');
    this.weights=new Float32Array(buffer);this.H=meta.hidden;this.L=meta.layers;
    const H=this.H,align=n=>(n+3)&~3;
    let at=0;this.encoder=at;at=align(at+996*H);this.decoder=at;at=align(at+98*H);
    this.recurrent=[];this.norm=[];
    for(let l=0;l<this.L;l++) {
      this.recurrent.push(at);at=align(at+3*H*H);this.norm.push(at);at=align(at+H);
    }
    if(this.weights.length!==at||buffer.byteLength!==meta.bytes) throw Error('P6 checkpoint size mismatch.');
    this.state=new Float32Array(H*this.L);this.encoded=new Float32Array(H);
    this.output=new Float32Array(H);this.normalized=new Float32Array(H);
    this.combined=new Float32Array(3*H);this.logits=new Float32Array(98);this.forwards=0;
  }
  reset(){this.state.fill(0);this.forwards=0;}
  forward(obs,decode=true) {
    if(obs.length!==996) throw Error('Invalid P6 observation.');
    linear(this.weights,this.encoder,obs,this.encoded);
    let x=this.encoded;const H=this.H;
    for(let l=0;l<this.L;l++) {
      let ss=0;for(let h=0;h<H;h++) ss=f(ss+f(x[h]*x[h]));
      const inverse=f(1/Math.sqrt(f(f(ss/H)+f(1e-5))));
      for(let h=0;h<H;h++)this.normalized[h]=f(f(x[h]*inverse)*this.weights[this.norm[l]+h]);
      linear(this.weights,this.recurrent[l],this.normalized,this.combined);
      for(let h=0;h<H;h++) {
        const v=this.combined[h],z=sigmoid(this.combined[H+h]),s=sigmoid(this.combined[2*H+h]);
        const candidate=v>=0?f(v+.5):sigmoid(v),next=lerp(this.state[l*H+h],candidate,z);
        this.state[l*H+h]=next;
        this.output[h]=f(f(s*next)+f(f(1-s)*x[h]));
      }
      x=this.output;
    }
    if(decode)linear(this.weights,this.decoder,x,this.logits);
    this.forwards++;return this.logits;
  }
  choose(actions,random=Math.random) {
    const legal=[...new Set(actions)].sort((a,b)=>a-b);
    if(!legal.length||legal.some(a=>a<0||a>=96))throw Error('Invalid P6 action mask.');
    let maximum=-Infinity;
    for(const a of legal){if(!Number.isFinite(this.logits[a]))throw Error('P6 produced a nonfinite prediction.');maximum=Math.max(maximum,this.logits[a]);}
    const probs=legal.map(a=>Math.exp(this.logits[a]-maximum));
    let draw=random()*probs.reduce((a,b)=>a+b,0);
    for(let i=0;i<legal.length;i++){draw-=probs[i];if(draw<0)return legal[i];}
    return legal.at(-1);
  }
  move(game,color,random=Math.random) {
    if(game.turn!==color||game.done)throw Error('P6 requested on an inactive turn.');
    const moves=game.moves();
    this.forward(observePick(game,color));
    const pick=this.choose(moves.map(m=>m.from^(color===1?0:56)),random);
    const selected=pick^(color===1?0:56),placements=moves.filter(m=>m.from===selected);
    this.forward(observePick(game,color,selected));
    const place=this.choose(placements.map(m=>placeAction(m,color)),random);
    const move=placements.find(m=>placeAction(m,color)===place);
    if(!move)throw Error('P6 selected an unavailable move.');return move;
  }
  observeInactive(game,color) {
    if(game.turn===color)throw Error('Expected an inactive observation.');
    // Native pick/place advances both recurrent seats at both decisions.
    const obs=observePick(game,color);this.forward(obs,false);this.forward(obs,false);
  }
}
