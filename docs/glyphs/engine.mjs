// CPU implementation of the fitted six-field decoder, using the released tensors.
export function weights(buffer) {
  const length = Number(new DataView(buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, length)));
  const tensors = {};
  for (const [name, item] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    if (item.dtype !== "F32") throw Error("Expected float32 glyph weights");
    const [a,b] = item.data_offsets;
    tensors[name] = new Float32Array(buffer, 8+length+a, (b-a)/4);
  }
  return tensors;
}
function gelu(x) {
  const z = Math.abs(x) / Math.sqrt(2), t = 1/(1+.3275911*z);
  const tau = (((((1.061405429*t-1.453152027)*t)+1.421413741)*t-.284496736)*t+.254829592)*t;
  const erf = 1-tau*Math.exp(-z*z);
  return x*.5*(1+Math.sign(x)*erf);
}
function dense(x,w,b) {
  const out = new Float32Array(b.length);
  for (let j=0; j<out.length; j++) {
    let sum=b[j], off=j*x.length;
    for (let i=0;i<x.length;i++) sum+=w[off+i]*x[i];
    out[j]=sum;
  }
  return out;
}
function normalized(x, scale, bias) {
  const avg=x.reduce((s,v)=>s+v,0)/x.length;
  const std=Math.sqrt(x.reduce((s,v)=>s+(v-avg)**2,0)/x.length+1e-5);
  return x.map((v,i)=>gelu((v-avg)/std*scale[i]+bias[i]));
}
function convolution(x,w,b,k,activate) {
  const width=16, area=256, inputs=x.length/area, pad=k>>1;
  const out=new Float32Array(area*b.length);
  for (let o=0;o<b.length;o++) {
    const start=o*area;
    out.fill(b[o],start,start+area);
    for(let c=0;c<inputs;c++) for(let a=0;a<k;a++) for(let d=0;d<k;d++) {
      const weight=w[((o*inputs+c)*k+a)*k+d], dy=a-pad, dx=d-pad;
      for(let y=Math.max(0,-dy); y<Math.min(width,width-dy); y++) {
        const line=y*width, offset=c*area+(y+dy)*width+dx;
        for(let j=Math.max(0,-dx);j<Math.min(width,width-dx);j++) {
          out[start+line+j]+=x[offset+j]*weight;
        }
      }
    }
  }
  return activate?out.map(gelu):out;
}
export function draw(bank, ink) {
  if (ink.length!==1024) throw Error("Expected a 32 by 32 modern glyph");
  const param=(prefix,suffix="weight")=>bank[prefix+"."+suffix];
  const linear=(x,k)=>dense(x,param(k),param(k,"bias"));
  const norm=(x,k)=>normalized(x,param(k),param(k,"bias"));
  const conv=(x,k,n,a)=>convolution(x,param(k),param(k,"bias"),n,a);
  const x=Float32Array.from(ink,v=>v/255);
  const h=norm(linear(norm(linear(x,"encoder.1"),"encoder.2"),"encoder.4"),"encoder.5");
  const n=h.length, stage=param("stages"), results=[];
  for(let s=0;s<6;s++) {
    const shifted=h.map((v,i)=>v*(1+stage[s*2*n+i])+stage[s*2*n+n+i]);
    const projected=linear(shifted,"project"), combined=new Float32Array(projected.length+1024);
    combined.set(projected);
    for(let y=0;y<32;y++) for(let j=0;j<32;j++)
      combined[projected.length+((y%2)*2+j%2)*256+(y>>1)*16+(j>>1)]=x[y*32+j];
    const fields=conv(conv(conv(combined,"refine.0",3,true),"refine.2",3,true),"out",1,false);
    const bits=new Uint8Array(1024);
    for (let i=0;i<256;i++) {
      let high=-Infinity, code=0;
      for(let m=0;m<16;m++) {
        let score=0;
        for(let q=0;q<6;q++) score+=fields[q*256+i]*bank.basis[m*6+q];
        if(score>high){ high=score; code=m; }
      }
      for(let q=0;q<4;q++) bits[(2*(i>>4)+(q>>1))*32+2*(i%16)+q%2]=(code>>q)&1;
    }
    results.push(bits);
  }
  return results;
}
