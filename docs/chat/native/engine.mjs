import {Codec} from "./codec.mjs";

const D=512, V=6400, groups=100, slots=64, patches=240, context=512;

function erf(x) {
  const a=Math.abs(x), t=1/(1+.3275911*a);
  const r=(((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t;
  return Math.sign(x)*(1-r*Math.exp(-a*a));
}

function softmax(x) {
  let maximum=-Infinity, total=0;
  for (const v of x) maximum=Math.max(maximum,v);
  const y=Float64Array.from(x,v=>Math.exp(v-maximum));
  for (const v of y) total+=v;
  for (let i=0;i<y.length;i++) y[i]/=total;
  return y;
}

export class NativeEngine {
  static async load(wasm, weights, tokenizer, release) {
    const {instance}=await WebAssembly.instantiate(wasm,{env:{exp:Math.exp,erf}});
    return new NativeEngine(instance.exports,weights,tokenizer,release);
  }
  constructor(k, bytes, tokenizer, release) {
    this.codec=new Codec(tokenizer);
    this.k=k;
    this.release=release;
    const n=Number(new DataView(bytes).getBigUint64(0,true));
    const header=JSON.parse(new TextDecoder().decode(new Uint8Array(bytes,8,n)));
    if (header.__metadata__.model!=="EquiSymbol Native Glyph LM" ||
        header.__metadata__.initialization!=="random" || Number(header.__metadata__.step)!==release.step)
      throw Error("Checkpoint metadata mismatch");
    const memory=k.memory;
    memory.grow(Math.ceil((134217728-memory.buffer.byteLength)/65536));
    this.buffer=memory.buffer;
    this.cursor=Number(k.__heap_base.value);
    this.w=new Map();
    for (const [name,t] of Object.entries(header)) {
      if (name==="__metadata__") continue;
      const size=t.shape.reduce((a,b)=>a*b,1), offset=8+n+t.data_offsets[0];
      if (t.dtype==="BF16") {
        const result=this.reserve(size);
        const input=new Uint16Array(bytes,offset,size);
        const output=new Uint32Array(this.buffer,result.ptr,size);
        for (let i=0;i<size;i++) output[i]=input[i]<<16;
        this.w.set(name,result);
      } else if (t.dtype==="U8" && name==="alphabet") {
        this.alphabet=new Uint8Array(bytes,offset,size).slice();
      } else throw Error("Unsupported native tensor format");
    }
    this.rank=release.source_copy_rank||0;
    this.cache=Array.from({length:8},()=>[this.reserve((context+patches)*D),this.reserve((context+patches)*D)]);
    this.h=this.reserve(D); this.norm=this.reserve(D); this.qkv=this.reserve(3*D);
    this.attn=this.reserve(D); this.out=this.reserve(D); this.ff=this.reserve(2*D);
    this.input=this.reserve(256); this.ink=this.reserve(128);
    this.root=this.reserve(groups); this.slot=this.reserve(slots); this.query=this.reserve(32);
    this.local=this.reserve(V); this.layerNames=Array.from({length:8},(_,i)=>"layers."+i+".");
    if (this.rank) {
      this.copyKeys=this.reserve(context*this.rank); this.copyQuery=this.reserve(this.rank);
      this.gate=this.reserve(1);
    }
  }
  reserve(length) {
    const ptr=(this.cursor+15)&~15;
    this.cursor=ptr+length*4;
    return {ptr, values:new Float32Array(this.buffer,ptr,length)};
  }
  linear(input, prefix, out, cols, rows) {
    const w=this.w.get(prefix+".weight");
    this.k.linear(input.ptr,w.ptr,this.w.get(prefix+".bias")?.ptr||0,out.ptr,cols,rows);
  }
  normLayer(input,prefix,out) {
    this.k.layer_norm(input.ptr,this.w.get(prefix+".weight").ptr,this.w.get(prefix+".bias").ptr,out.ptr);
  }
  transform(pos) {
    const k=this.k, h=this.h;
    for (let i=0;i<8;i++) {
      const p=this.layerNames[i];
      this.normLayer(h,p+"ln",this.norm);
      this.linear(this.norm,p+"qkv",this.qkv,D,3*D);
      k.attention(this.qkv.ptr,this.cache[i][0].ptr,this.cache[i][1].ptr,pos,this.attn.ptr);
      this.linear(this.attn,p+"proj",this.out,D,D);
      k.residual(h.ptr,this.out.ptr);
      this.normLayer(h,p+"ln2",this.norm);
      this.linear(this.norm,p+"ff.0",this.ff,D,2*D);
      k.gelu(this.ff.ptr);
      this.linear(this.ff,p+"ff.2",this.out,2*D,D);
      k.residual(h.ptr,this.out.ptr);
    }
    this.normLayer(h,"norm",this.norm);
  }
  textToken(id, index, visualCount) {
    const token=this.w.get("words.weight").values, pos=this.w.get("pos.weight").values;
    for (let i=0;i<128;i++) this.input.values[i]=this.alphabet[id*128+i]/255;
    this.linear(this.input,"glyph",this.h,128,D);
    for (let d=0;d<D;d++) this.h.values[d]+=Math.fround(token[id*D+d]+pos[index*D+d]);
    this.transform(index+visualCount);
  }
  visual(picture) {
    if (!picture) return;
    if (picture.length!==384*160) throw Error("Incorrect picture size");
    const pos=this.w.get("image_pos").values;
    for (let i=0;i<patches;i++) {
      const row=Math.floor(i/24)*16, col=(i%24)*16;
      for (let r=0;r<16;r++) for (let c=0;c<16;c++)
        this.input.values[16*r+c]=picture[(row+r)*384+col+c]/255;
      this.linear(this.input,"patch",this.h,256,D);
      for (let d=0;d<D;d++) this.h.values[d]+=pos[i*D+d];
      this.transform(i);
    }
  }
  probabilities() {
    const h=this.norm;
    this.linear(h,"root",this.root,D,groups);
    this.linear(h,"slot",this.slot,D,slots);
    this.linear(h,"query",this.query,D,32);
    this.k.linear(this.query.ptr,this.w.get("address").ptr,0,this.local.ptr,32,V);
    const roots=softmax(this.root.values), probabilities=new Float64Array(V);
    for (let g=0;g<groups;g++) {
      const row=this.local.values.subarray(g*slots,(g+1)*slots);
      for (let s=0;s<slots;s++) row[s]+=this.slot.values[s];
      const local=softmax(row);
      for (let s=0;s<slots;s++) probabilities[g*slots+s]=roots[g]*local[s];
    }
    if (!this.rank || this.sourceIds.length===0) return probabilities;
    this.linear(h,"copy_head.query",this.copyQuery,D,this.rank);
    this.linear(h,"copy_head.gate",this.gate,D,1);
    const gate=1/(1+Math.exp(-this.gate.values[0]));
    const scores=new Float64Array(this.sourceIds.length);
    for (let p=0;p<scores.length;p++) {
      let dot=0;
      for (let d=0;d<this.rank;d++) dot+=this.copyQuery.values[d]*this.copyKeys.values[p*this.rank+d];
      scores[p]=dot/Math.sqrt(this.rank);
    }
    const weights=softmax(scores);
    for (let i=0;i<V;i++) probabilities[i]*=1-gate;
    for (let p=0;p<weights.length;p++) probabilities[this.sourceIds[p]]+=gate*weights[p];
    return probabilities;
  }
  reply(messages, picture, limit=64, onToken=()=>{}) {
    if (!Number.isInteger(limit)||limit<1||limit>256) throw Error("Invalid response length");
    let ids=this.codec.prompt(messages);
    const prefixSize=picture?patches:0;
    const tail=this.codec.encode("assistant\n").length+2;
    this.sourceIds=[];
    const prefill=(remember)=>{
      this.visual(picture);
      for (let i=0;i<ids.length;i++) {
        this.textToken(ids[i],i,prefixSize);
        if (this.rank && remember && i<ids.length-tail && ids[i]>2) {
          const ptr=this.copyKeys.ptr+this.sourceIds.length*this.rank*4;
          this.linear(this.norm,"copy_head.key",{ptr},D,this.rank);
          this.sourceIds.push(ids[i]);
        }
      }
    };
    prefill(true);
    const output=[], ink=[], weights=[];
    let stop="limit";
    for (let i=0;i<limit;i++) {
      const probabilities=this.probabilities();
      let id=0;
      for (let v=1;v<V;v++) if (probabilities[v]>probabilities[id]) id=v;
      if (id===2) { stop="eos"; break; }
      weights.push(probabilities[id]);
      this.linear(this.norm,"ink_head",this.ink,D,128);
      ink.push(Uint8Array.from(this.ink.values,x=>255-Math.round(255/(1+Math.exp(-x)))));
      output.push(id);
      onToken(this.codec.decode(output));
      if (i+1===limit) break;
      ids.push(id);
      if (ids.length>context) { ids=ids.slice(-context); prefill(false); }
      else this.textToken(id,ids.length-1,prefixSize);
    }
    return {text:this.codec.decode(output),ids:output,ink,weights,stop};
  }
}
