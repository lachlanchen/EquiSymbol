import {NativeEngine} from "./engine.mjs";
import {fromFile} from "./picture.mjs";

let loaded;
async function bytes(url, sha) {
  const r=await fetch(url);
  if (!r.ok) throw Error("Download failed ("+r.status+")");
  const b=await r.arrayBuffer();
  const digest=new Uint8Array(await crypto.subtle.digest("SHA-256",b));
  if (Array.from(digest,n=>n.toString(16).padStart(2,"0")).join("")!==sha)
    throw Error("Downloaded checkpoint bytes do not match the published fingerprint");
  return b;
}
async function load() {
  const useReading = new URL(import.meta.url).searchParams.get("checkpoint") === "reading";
  const filename = useReading ? "./checkpoint-reading.json" : "./checkpoint.json";
  const r=await fetch(new URL(filename,import.meta.url),{cache:"no-cache"});
  if (!r.ok) throw Error("Missing native release");
  const manifest=await r.json();
  if (!/^[a-f0-9]{40}$/.test(manifest.revision)) throw Error("Invalid release revision");
  const root="https://raw.githubusercontent.com/lachlanchen/EquiSymbol/"+manifest.revision+"/models/native-glyph/";
  const [weights,tokens,release,wasm]=await Promise.all([
    bytes(root+"model.safetensors",manifest.files["model.safetensors"]),
    bytes(root+"tokenizer.json",manifest.files["tokenizer.json"]),
    bytes(root+"release.json",manifest.files["release.json"]),
    fetch(new URL("./kernels.wasm",import.meta.url)).then(r=>{if(!r.ok)throw Error("Missing WebAssembly kernel");return r.arrayBuffer();})
  ]);
  const reader=new TextDecoder();
  const metadata=JSON.parse(reader.decode(release));
  if (metadata.weights!==manifest.files["model.safetensors"] || metadata.step!==manifest.step)
    throw Error("Release metadata differs");
  return NativeEngine.load(wasm,weights,JSON.parse(reader.decode(tokens)),metadata);
}
onmessage=async({data})=>{
  try {
    if (!loaded) { postMessage({kind:"loading"}); loaded=load(); }
    const model=await loaded;
    const picture=data.file?await fromFile(data.file):null;
    postMessage({kind:"running",step:model.release.step,weights:model.release.weights});
    const start=performance.now();
    const result=model.reply(data.messages,picture,data.limit,text=>postMessage({kind:"token",text}));
    postMessage({kind:"done",result,ms:performance.now()-start,step:model.release.step,weights:model.release.weights});
  } catch (e) { loaded=null; postMessage({kind:"error",message:e.message}); }
};
