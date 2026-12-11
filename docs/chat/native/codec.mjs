// The released MiniMind ByteLevel BPE, including its three literal special tokens.
const utf8 = new TextEncoder(), text = new TextDecoder();
const split = /'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+/gu;

export class Codec {
  constructor(spec) {
    if (spec.model.type !== "BPE" || spec.pre_tokenizer.type !== "ByteLevel" ||
        spec.pre_tokenizer.add_prefix_space || spec.normalizer !== null) throw Error("Unexpected tokenizer");
    const ordinary = [];
    for (let b=0; b<256; b++)
      if ((b>=33 && b<=126) || (b>=161 && b<=172) || b>=174) ordinary.push(b);
    this.bytes = Array(256);
    for (const b of ordinary) this.bytes[b] = String.fromCharCode(b);
    let next = 256;
    for (let b=0; b<256; b++) if (!this.bytes[b]) this.bytes[b] = String.fromCharCode(next++);
    this.inverse = new Map(this.bytes.map((char,b)=>[char,b]));
    this.vocab = spec.model.vocab;
    this.words = [];
    for (const [word,id] of Object.entries(this.vocab)) this.words[id] = word;
    this.ranks = new Map(spec.model.merges.map(([left,right],i)=>[left+" "+right,i]));
    this.special = new Set(spec.added_tokens.map(row=>row.content));
    this.cache = new Map();
  }
  pieces(s) {
    if (this.cache.has(s)) return this.cache.get(s);
    let parts = Array.from(utf8.encode(s), b=>this.bytes[b]);
    while (parts.length>1) {
      let best=Infinity, left, right;
      for (let i=1; i<parts.length; i++) {
        const r=this.ranks.get(parts[i-1]+" "+parts[i]);
        if (r<best) { best=r; left=parts[i-1]; right=parts[i]; }
      }
      if (best===Infinity) break;
      const merged=[];
      for (let i=0; i<parts.length; i++) {
        if (parts[i]===left && parts[i+1]===right) { merged.push(left+right); i++; }
        else merged.push(parts[i]);
      }
      parts=merged;
    }
    const ids=parts.map(p=>this.vocab[p]);
    if (ids.some(id=>id===undefined)) throw Error("Unmapped UTF-8 byte");
    if (this.cache.size<12000) this.cache.set(s,ids);
    return ids;
  }
  encode(input) {
    const ids=[];
    for (const fragment of input.split(/(<\|endoftext\|>|<\|im_start\|>|<\|im_end\|>)/u)) {
      if (this.special.has(fragment)) ids.push(this.vocab[fragment]);
      else for (const part of fragment.match(split)||[]) ids.push(...this.pieces(part));
    }
    return ids;
  }
  prompt(messages) {
    const ids=[];
    for (const {role,content} of messages) ids.push(1,...this.encode(role+"\n"+content),2);
    return ids.concat(1,this.encode("assistant\n")).slice(-512);
  }
  decode(ids) {
    const bytes=[];
    for (const id of ids) for (const ch of this.words[id]) bytes.push(this.inverse.get(ch));
    return text.decode(new Uint8Array(bytes));
  }
}
