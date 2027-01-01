// Translate the reading layer. Only addresses recovered from their actual RGBA
// pixels can enter the segmenter or go back to the recurrent writing hand.
function penProgram(code) {
  const module = new WebAssembly.Module(
    Uint8Array.from(atob(code), (c) => c.charCodeAt(0)),
  );
  if (WebAssembly.Module.imports(module).length)
    throw Error("Unexpected writer dependency.");
  return new WebAssembly.Instance(module).exports;
}
function penTrie(records) {
  const root = new Map(),
    all = [[127], [], [], [127]];
  for (const [word, score] of records) {
    if (
      !word.length ||
      !/^[ -~]+$/.test(word) ||
      word.slice(1).includes(" ") ||
      !Number.isFinite(score)
    )
      throw Error("Invalid run.");
    const run = Array.from(word, (c) => c.charCodeAt(0));
    let p = root;
    for (const x of run) {
      if (!p.has(x)) p.set(x, new Map());
      p = p.get(x);
    }
    if (p.has(0)) throw Error("Repeated run.");
    p.set(0, [all.length, score]);
    all.push(run);
  }
  for (let x = 32; x < 127; x++)
    if (!root.get(x)?.has(0)) throw Error("Incomplete run dictionary.");
  function parse(word) {
    const optimum = [[0, 0, 0]];
    for (let i = 0; i < word.length; i++) {
      const prefix = optimum[i][0];
      if (word[i] === 127) {
        optimum[i + 1] = [prefix - 100, 3, i];
        continue;
      }
      let p = root;
      for (let j = i + 1; j <= word.length; j++) {
        p = p.get(word[j - 1]);
        if (!p) break;
        const row = p.get(0);
        if (!row) continue;
        const [idx, delta] = row,
          candidate = prefix + delta,
          old = optimum[j];
        if (
          !old ||
          candidate > old[0] ||
          (candidate === old[0] &&
            (idx < old[1] || (idx === old[1] && i > old[2])))
        )
          optimum[j] = [candidate, idx, i];
      }
    }
    const result = [];
    for (let i = word.length; i; ) {
      const [, k, start] = optimum[i];
      result.push(k);
      i = start;
    }
    return result.reverse();
  }
  function encode(marks) {
    if (
      !marks.length ||
      marks.length > 240 ||
      marks[0] === 32 ||
      marks[marks.length - 1] === 32
    )
      throw Error("Use one line of up to 240 English marks.");
    const ids = [1];
    let w = [32];
    for (const x of marks) {
      if (!Number.isInteger(x) || x < 32 || x > 127)
        throw Error("Invalid English writing address.");
      if (x === 32) {
        if (w.length === 1) throw Error("Unnormalized source run.");
        ids.push(...parse(w));
        w = [32];
      } else w.push(x);
    }
    ids.push(...parse(w), 2);
    const back = ids.flatMap((i) => all[i]).slice(1);
    if (back.length !== marks.length || back.some((v, i) => v !== marks[i]))
      throw Error("Incomplete visual run.");
    return ids;
  }
  function split(marks, many) {
    const parts = [];
    let first = 0;
    while (first < marks.length) {
      if (marks[first] === 32) {
        first++;
        continue;
      }
      if (parts.length >= 24) throw Error("Try a shorter passage.");
      const last = Math.min(marks.length, first + 240),
        cuts = [],
        choices = new Set();
      if (last === marks.length) choices.add(last);
      if (many) {
        for (let j = last; j > first; j--)
          if (marks[j] === 32) {
            cuts.push(j);
            if ([63, 33, 46].includes(marks[j - 1]) && j - first >= 32)
              choices.add(j);
          }
        for (const j of cuts) choices.add(j);
        for (let j = last; j > first; j--) choices.add(j);
      }
      let found = false;
      for (let end of choices) {
        if (marks[end - 1] === 32) end--;
        if (end <= first) continue;
        const ids = encode(marks.slice(first, end));
        if (ids.length > 96) continue;
        parts.push({ first, end, ids });
        first = end;
        found = true;
        break;
      }
      if (!found) throw Error("Too many marks for a single translation.");
    }
    if (!parts.length) throw Error("No English print in the input.");
    return parts;
  }
  return { encode, split };
}
async function penPalette(wire, names, expected, digest) {
  const letters = Array.from(names);
  if (
    letters.length !== 8286 ||
    letters.slice(0, 95).some((q, i) => q.charCodeAt(0) !== i + 32)
  )
    throw Error("Unrecognized writer alphabet.");
  const ink = new Uint8Array(letters.length * 4096);
  // Use the hash only to retrieve candidates and compare all 4,096 bytes.
  const bins = new Map();
  function hash(v) {
    let h = 2166136261;
    for (let i = 0; i < 4096; i += 4) h = Math.imul(h ^ v[i], 16777619);
    return h;
  }
  function address({ w, h, data }) {
    if (w !== 32 || h !== 32 || data.length !== 4096) return -1;
    outer: for (const k of bins.get(hash(data)) || []) {
      const m = (k - 2) * 4096;
      for (let j = 0; j < 4096; j++) if (data[j] !== ink[m + j]) continue outer;
      return k;
    }
    return -1;
  }
  function paint(k) {
    if (!Number.isInteger(k) || k < 2 || k > 8287)
      throw Error("Invalid writing address.");
    const i = (k - 2) * 4096;
    return { w: 32, h: 32, data: ink.slice(i, i + 4096) };
  }
  letters.forEach((q, i) => {
    const v = wire.cell(q);
    if (v.w !== 32 || v.h !== 32 || v.data.length !== 4096 || address(v) >= 0)
      throw Error("Ambiguous mark.");
    ink.set(v.data, i * 4096);
    const b = hash(v.data);
    if (!bins.has(b)) bins.set(b, []);
    bins.get(b).push(i + 2);
  });
  if ((await digest(ink)) !== expected)
    throw Error("Incompatible reader and writer.");
  function english(cells) {
    const marks = [];
    for (const c of cells) {
      const a = address(c);
      if (a === 2 && (!marks.length || marks.at(-1) === 32)) continue;
      marks.push(a >= 2 && a < 97 ? a + 30 : 127);
    }
    if (marks.at(-1) === 32) marks.pop();
    return marks;
  }
  return { address, paint, english };
}
async function installWriter(payload, common, spec = penSpec(), test = null) {
  const { wire, book } = common;
  async function digest(x) {
    const bytes = new Uint8Array(await crypto.subtle.digest("SHA-256", x));
    return Array.from(bytes, (y) => y.toString(16).padStart(2, "0")).join("");
  }
  if (payload.byteLength !== spec.size || (await digest(payload)) !== spec.sha)
    throw Error("Incorrect writer file.");
  const v = payload instanceof Uint8Array ? payload : new Uint8Array(payload);
  const h = new DataView(v.buffer, v.byteOffset, 16),
    utf = new TextDecoder("utf-8", { fatal: true });
  const head = h.getUint32(8, true),
    size = h.getUint32(12, true);
  if (
    utf.decode(v.subarray(0, 8)) !== "EQPEN001" ||
    head + size + 16 !== v.length
  )
    throw Error("Unknown writer format.");
  const labels = v.subarray(16, 16 + head),
    tape = v.subarray(16 + head);
  if (
    (await digest(labels)) !== spec.labels ||
    (await digest(tape)) !== spec.tape
  )
    throw Error("Incomplete model.");
  const meta = JSON.parse(utf.decode(labels));
  if (meta.letters !== spec.letters || meta.runs.length !== 31992)
    throw Error("Incorrect run vocabulary.");
  const pieces = penTrie(meta.runs);
  const api = penProgram(spec.program);
  if (size !== api.size()) throw Error("Wrong writer architecture.");
  const mem = api.memory.buffer;
  new Uint8Array(mem, api.address(0), size).set(tape);
  if (!api.bind(size)) throw Error("Incomplete layers.");
  const alphabet = await penPalette(wire, meta.names, spec.letters, digest);
  const ids = new Int32Array(mem, api.address(1), 96);
  if (test) test({ api, pieces, alphabet });
  async function write(page, options = {}) {
    const { many = true, replace, progress } = options;
    const start = performance.now(),
      marks = alphabet.english(page.reading);
    if (!marks.some((x) => x !== 32 && x !== 127))
      throw Error("The writer needs readable English print.");
    const cuts = pieces.split(marks, many),
      out = [],
      parts = [],
      decisions = [],
      history = [];
    let encoder = 0,
      decoder = 0;
    for (const span of cuts) {
      const base = out.length,
        begin = performance.now();
      ids.set(span.ids);
      if (api.read(span.ids.length) !== span.ids.length)
        throw Error("Invalid input sequence.");
      const middle = performance.now();
      encoder += middle - begin;
      let previous = 0,
        stop = "limit",
        edits = 0;
      for (let j = 0; j < 128; j++) {
        const choice = api.commit(previous);
        decisions.push(choice);
        if (choice === 1) {
          stop = "eos";
          break;
        }
        let v = alphabet.paint(choice);
        if (replace) v = replace(out.length, v);
        previous = alphabet.address(v);
        if (previous < 2)
          throw Error("The replacement is outside this writing alphabet.");
        if (previous !== choice) edits++;
        // Store a fresh physical copy. The observer cannot modify the history.
        const cell = alphabet.paint(previous);
        out.push(cell);
        history.push(previous);
        if (progress) progress(out.length, v);
      }
      parts.push({
        source_marks: [span.first, span.end],
        target_marks: [base, out.length],
        inputs: span.ids.length,
        ids: span.ids,
        edits,
        stop,
        empty: !history.slice(base).some((a) => a !== 2),
      });
      decoder += performance.now() - middle;
    }
    const response = out.length ? await book.issue(book.make(out, out)) : null;
    if (response) {
      const reopen = await book.surface({
        kind: "eqr",
        buffer: response.eqr.buffer,
      });
      for (const cells of [reopen.original, reopen.reading]) {
        if (
          cells.length !== history.length ||
          cells.some((g, j) => alphabet.address(g) !== history[j])
        )
          throw Error("Writing changed on reentry.");
      }
    }
    return {
      response,
      history,
      decisions,
      parts,
      encoder,
      decoder,
      elapsed: performance.now() - start,
      complete: parts.every((p) => p.stop === "eos" && !p.empty),
      unknown: marks.filter((q) => q === 127).length,
    };
  }
  return { write, memory: mem.byteLength };
}
