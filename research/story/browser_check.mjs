import {readFileSync} from "node:fs";
import {StoryEngine, sampler, choose} from "../../docs/engine.mjs";
const [dir, encoded] = process.argv.slice(2);
const weights = readFileSync(dir + "/story.safetensors");
const bytes = weights.buffer.slice(weights.byteOffset, weights.byteOffset + weights.byteLength);
const manifest = JSON.parse(readFileSync(dir + "/release.json","utf8"));
const engine = new StoryEngine(bytes, JSON.parse(readFileSync(dir + "/codec.json","utf8")), manifest.arm);
const rows = JSON.parse(encoded).map(text => {
  const tokens = engine.encode(text), rng = sampler(23);
  let x = engine.forward(256,0);
  tokens.forEach((id,i) => { x=engine.forward(id,i+1); });
  const {prob}=engine.distribution(x);
  return {tokens, decoded:engine.decode(tokens), next:Array.from(prob), sampled:choose(prob,.8,rng)};
});
process.stdout.write(JSON.stringify(rows));
