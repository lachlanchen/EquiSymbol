import {weights,draw} from "./engine.mjs";
let loaded;
async function load(){
  const [r,b]=await Promise.all([fetch("./release.json"),fetch("./model.safetensors")]);
  if(!r.ok||!b.ok) throw Error("未能加载模型权重");
  const manifest=await r.json(), buf=await b.arrayBuffer();
  if (globalThis.crypto?.subtle){
    const hash=Array.from(new Uint8Array(await crypto.subtle.digest("SHA-256",buf)),v=>v.toString(16).padStart(2,"0")).join("");
    if(hash!==manifest.model) throw Error("权重校验失败");
  }
  return weights(buf);
}
onmessage=async ({data})=>{
  try {
    loaded??=load().catch(e=>{loaded=null;throw e});
    const bank=await loaded, start=performance.now(), images=draw(bank,data.ink);
    postMessage({id:data.id,images,ms:performance.now()-start});
  } catch(e){postMessage({id:data.id,error:e.message})}
};
