// Restore the public browser module in Node on the same authenticated bytes.
import fs from "node:fs";
import {performance} from "node:perf_hooks";
import {NativeEngine} from "../docs/chat/native/engine.mjs";
import {prepareGrayscale} from "../docs/chat/native/picture.mjs";
const [dir,inputs,output]=process.argv.slice(2);
const read=p=>JSON.parse(fs.readFileSync(p));
const buf=p=>new Uint8Array(fs.readFileSync(p)).buffer;
const tok=read("models/native-glyph/tokenizer.json");
const model=await NativeEngine.load(buf("docs/chat/native/kernels.wasm"),buf(dir+"/model.safetensors"),tok,read(dir+"/release.json"));
const source=read(inputs);
const results=[];
for (const row of source.rows) {
  const picture=row.gray?prepareGrayscale(Buffer.from(row.gray,"base64"),row.w,row.h):null;
  const start=performance.now();
  const a=model.reply(row.messages,picture,row.limit);
  results.push({name:row.name,prompt:model.codec.prompt(row.messages),ids:a.ids,stop:a.stop,text:a.text,
    encoding: a.weights, tile_rows: a.ink.map(x=>Buffer.from(x).toString("base64")),
    picture:picture?Buffer.from(picture).toString("base64"):null, seconds:(performance.now()-start)/1000});
}
fs.writeFileSync(output,JSON.stringify({rows:results,encodings:source.strings.map(s=>model.codec.encode(s))}));
