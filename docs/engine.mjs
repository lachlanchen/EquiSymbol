// CPU inference on the actual half-precision safetensors. Accumulation uses JS numbers.
const C = 256;
const encoder = new TextEncoder(), decoder = new TextDecoder();

export function tensors(bytes) {
  const data = new DataView(bytes);
  const n = Number(data.getBigUint64(0, true));
  const header = JSON.parse(decoder.decode(new Uint8Array(bytes,8,n)));
  const half = new Float32Array(65536);
  for (let b=0;b<65536;b++) {
    const e=(b>>10)&31, fraction=b&1023;
    half[b]=(b&32768?-1:1)*(e===0?fraction*2**-24:e===31?(fraction?NaN:Infinity):(1+fraction/1024)*2**(e-15));
  }
  const weights={};
  for (const [name,item] of Object.entries(header)) {
    if (name==="__metadata__") continue;
    if (item.dtype!=="F16") throw Error("Unexpected tensor precision");
    const [a,b]=item.data_offsets;
    const len=item.shape.reduce((x,y)=>x*y,1);
    if(b-a!==len*2) throw Error("Corrupt tensor");
    const out=new Float32Array(len);
    for(let i=0;i<len;i++) out[i]=half[data.getUint16(8+n+a+2*i,true)];
    weights[name]=out;
  }
  return weights;
}

function linear(x,w,b=null){
  const cols=x.length, rows=w.length/cols, y=new Float32Array(rows);
  for(let i=0;i<rows;i++){
    let sum=b?b[i]:0;
    for(let j=0,k=i*cols;j<cols;j+=4,k+=4)
      sum+=x[j]*w[k]+x[j+1]*w[k+1]+x[j+2]*w[k+2]+x[j+3]*w[k+3];
    y[i]=sum;
  }
  return y;
}
function norm(x,w,b){
  let mean=0,v=0;
  for(const a of x) mean+=a;
  mean/=x.length;
  for(const a of x) v+=(a-mean)**2;
  const scale=1/Math.sqrt(v/x.length+1e-5);
  return x.map((a,i)=>(a-mean)*scale*w[i]+b[i]);
}
function softmax(x){
  let max=-Infinity,total=0;
  for(const a of x)max=Math.max(max,a);
  const out=x.map(a=>Math.exp(a-max));
  for(const a of out)total+=a;
  return out.map(a=>a/total);
}
function gelu(x){
  const z=Math.abs(x)/Math.SQRT2;
  const t=1/(1+.3275911*z);
  const erf=1-(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t*Math.exp(-z*z);
  return .5*x*(1+Math.sign(x)*erf);
}

export class StoryEngine {
  constructor(bytes,codec,arm='radial'){
    if (!['radial','common-exit','tenfold'].includes(arm)) throw Error('Unsupported model layout');
    this.micro=arm==='tenfold';
    this.common=arm==='radial'?0:1024;
    this.width=this.micro?192:384;
    this.rank=this.micro?32:64;
    const D=this.width;
    this.w=tensors(bytes);
    this.layout=codec.layout;
    this.words=codec.words;
    this.ids=new Map(this.words.map((s,i)=>[s,i+257]));
    this.address=new Uint16Array(8192);
    this.layout.forEach((id,i)=>this.address[id]=i);
    this.emb=new Map();
    this.layers=Array.from({length:this.micro?6:8},(_,i)=>{
      const name="blocks."+(this.micro?i%2:i)+".", w=this.w;
      return {ln:w[name+"ln.weight"],lb:w[name+"ln.bias"],qkv:w[name+"qkv.weight"],qb:w[name+"qkv.bias"],
        proj:w[name+"proj.weight"],pb:w[name+"proj.bias"],ln2:w[name+"ln2.weight"],lb2:w[name+"ln2.bias"],
        up:w[name+"ff.0.weight"],ub:w[name+"ff.0.bias"],down:w[name+"ff.2.weight"],db:w[name+"ff.2.bias"],
        keys:new Float32Array(C*D),values:new Float32Array(C*D)};
    });
  }
  encode(s){
    const ids=[];
    for(const [word] of s.matchAll(/ ?[A-Za-z]+| ?[0-9]+|[\s\S]/gu)){
      const id=this.ids.get(word);
      if(id!==undefined) ids.push(id);
      else ids.push(...encoder.encode(word));
    }
    return ids;
  }
  decode(ids){
    const bytes=[];
    for(const i of ids) {
      if(i<256)bytes.push(i);
      else if(i>256)bytes.push(...encoder.encode(this.words[i-257]));
    }
    return decoder.decode(new Uint8Array(bytes));
  }
  embedding(id){
    if(this.emb.has(id))return this.emb.get(id);
    const w=this.w, a=this.address[id], D=this.width, R=this.rank;
    if(a<this.common){
      const direct=w["root.weight"].subarray(a*D,(a+1)*D);
      this.emb.set(id,direct);
      return direct;
    }
    const tail=a-this.common, group=this.common+(tail>>5), slot=tail%32;
    const u=w.code.subarray(tail*R,(tail+1)*R).map((v,j)=>v+w.slot[slot*R+j]);
    const x=linear(u,w["proj.weight"]).map((v,j)=>v+w["root.weight"][group*D+j]);
    this.emb.set(id,x);
    return x;
  }
  forward(id,pos){
    if(pos>=C)throw Error("Context too long");
    const w=this.w, D=this.width, H=D/64;
    let x=this.embedding(id).map((v,j)=>v+w["pos.weight"][pos*D+j]);
    for(const [level,l] of this.layers.entries()){
      if(this.micro){
        for(let j=0;j<D;j++)x[j]+=w["depth.weight"][level*D+j];
      }
      const z=linear(norm(x,l.ln,l.lb),l.qkv,l.qb);
      l.keys.set(z.subarray(D,2*D),pos*D); l.values.set(z.subarray(2*D),pos*D);
      const att=new Float32Array(D);
      for(let h=0;h<H;h++){
        const shift=h*64, dots=new Float32Array(pos+1);
        for(let t=0;t<=pos;t++){
          let sum=0;
          for(let j=0;j<64;j++)sum+=z[shift+j]*l.keys[t*D+shift+j];
          dots[t]=sum/8;
        }
        const p=softmax(dots);
        for(let j=0;j<64;j++){
          let sum=0;
          for(let t=0;t<=pos;t++)sum+=p[t]*l.values[t*D+shift+j];
          att[shift+j]=sum;
        }
      }
      const out=linear(att,l.proj,l.pb);
      for(let j=0;j<D;j++)x[j]+=out[j];
      const up=linear(norm(x,l.ln2,l.lb2),l.up,l.ub);
      for(let j=0;j<up.length;j++)up[j]=gelu(up[j]);
      const down=linear(up,l.down,l.db);
      for(let j=0;j<D;j++)x[j]+=down[j];
    }
    return norm(x,w["norm.weight"],w["norm.bias"]);
  }
  distribution(x){
    const D=this.width,R=this.rank;
    const w=this.w,scores=linear(x,w["root.weight"],w.root_bias),q=new Float32Array(R);
    if(this.common) for(let i=this.common;i<scores.length;i++)scores[i]+=Math.log(32);
    const exits=softmax(scores),root=new Float32Array(256);
    for(let j=0;j<R;j++){
      let sum=0;
      for(let i=0;i<D;i++)sum+=x[i]*w["proj.weight"][i*R+j];
      q[j]=sum;
    }
    const shared=linear(q,w.slot), local=linear(q,w.code,w.local_bias),prob=new Float32Array(8192);
    for(let a=0;a<this.common;a++){
      prob[this.layout[a]]=exits[a];
      root[a>>5]+=exits[a];
    }
    for(let g=0;g<(8192-this.common)/32;g++){
      const l=local.subarray(g*32,g*32+32);
      for(let s=0;s<32;s++)l[s]+=shared[s];
      const p=softmax(l);
      const mass=exits[this.common+g];
      root[(this.common>>5)+g]=mass;
      for(let s=0;s<32;s++)prob[this.layout[this.common+g*32+s]]=mass*p[s];
    }
    return {root,prob};
  }
}

export function sampler(seed){
  let state=(seed>>>0)||1;
  return ()=>{state^=state<<13;state^=state>>>17;state^=state<<5;return (state>>>0)/4294967296;};
}
export function choose(prob,temperature,rng){
  const sorted=Array.from(prob.keys()).sort((a,b)=>prob[b]-prob[a]||a-b).slice(0,40);
  const weights=sorted.map(id=>(prob[id]/prob[sorted[0]])**(1/temperature));
  let draw=rng()*weights.reduce((a,b)=>a+b,0);
  for(let i=0;i<sorted.length;i++){draw-=weights[i];if(draw<0)return sorted[i];}
  return sorted[sorted.length-1];
}
