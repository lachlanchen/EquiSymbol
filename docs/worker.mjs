import {StoryEngine,sampler,choose} from "./engine.mjs";
let engine, draft, active=0;
const edition=new URL(import.meta.url).searchParams.get("model");
const recordReader=edition==="records";
const yieldFrame=()=>new Promise(resolve=>setTimeout(resolve,0));
async function asset(name,pin){
  const micro=edition==="micro";
  const url=new URL((recordReader?"./records/model/":micro?"./micro/model/":"./model/")+name,import.meta.url);
  if(pin)url.searchParams.set("version",pin);
  const r=await fetch(url,{cache:pin?"default":"no-cache"});
  if(!r.ok)throw Error("Model download failed ("+r.status+")");
  return r.arrayBuffer();
}
async function verified(name,pin){
  const bytes=await asset(name,pin);
  const hash=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",bytes)),v=>v.toString(16).padStart(2,"0")).join("");
  if(hash!==pin)throw Error("Checkpoint digest mismatch; reload this page");
  return bytes;
}
onmessage=async({data})=>{
  if(data.action==="stop"){active++;return;}
  const id=++active;
  try{
    if(!engine){
      postMessage({type:"loading"});
      const manifest=JSON.parse(new TextDecoder().decode(await asset("release.json")));
      const [weights,dict]=await Promise.all([verified("story.safetensors",manifest.files["story.safetensors"]),verified("codec.json",manifest.files["codec.json"])]);
      engine=new StoryEngine(weights,JSON.parse(new TextDecoder().decode(dict)),manifest.arm);
      postMessage({type:"ready",step:manifest.step,params:manifest.parameters,weights:manifest.files["story.safetensors"]});
    }
    if(id!==active)return;
    if(data.action==="start"){
      const prompt=engine.encode(data.prompt);
      if(recordReader && prompt.length>247)throw Error("Maximum 247 prompt tokens");
      if(!recordReader && prompt.length>128)throw Error("开头最多 128 个词元 / Maximum 128 prompt tokens");
      draft={prompt:[256,...prompt],out:[],temperature:Number(data.temperature),rng:sampler(data.seed)};
    }
    if(!draft)throw Error("Start a story before continuing it");
    const {out,temperature,rng}=draft;
    // Keep the original token IDs. The last 144 positions leave room for 112 new steps.
    const history=[...draft.prompt,...out].slice(recordReader?-248:-144);
    let hidden,reason="limit";
    for(let pos=0;pos<history.length;pos++){
      if(id!==active)return;
      hidden=engine.forward(history[pos],pos);
      if(pos%8===0)await yieldFrame();
    }
    for(let i=0;i<(recordReader?8:112);i++){
      if(id!==active)return;
      const {root,prob}=engine.distribution(hidden),token=recordReader?prob.indexOf(Math.max(...prob)):choose(prob,temperature,rng);
      if(token===256){reason="eos";break;}
      out.push(token);
      postMessage({type:"token",text:engine.decode(out),count:out.length,root:Array.from(root),group:engine.address[token]>>5});
      hidden=engine.forward(token,history.length+i);
      await yieldFrame();
    }
    postMessage({type:"done",reason,count:out.length});
    if(reason==="eos")draft=null;
  }catch(err){postMessage({type:"error",message:String(err.message||err)});}
};
