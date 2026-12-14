// Exchange the actual native image-only HTML carrier. Parsing is purely
// byte-oriented. Input is never treated as a live document.
const PocketSheet = (() => {
  "use strict";
  const maxFile = 13500000,
    enc = new TextEncoder(),
    mark = "</defs></svg>\n<main>";
  const turn = PocketFrame.rgba(32, 32);
  function arrow(x, y, w, h) {
    for (let j = 0; j < h; j++)
      for (let i = 0; i < w; i++) {
        const k = ((y + j) * 32 + x + i) * 4;
        turn.rgba.fill(85, k, k + 3);
      }
  }
  arrow(24, 8, 2, 13);
  arrow(7, 19, 19, 2);
  for (let j = 0; j < 7; j++) {
    arrow(6 + j, 19 - j, 2, 2);
    arrow(6 + j, 19 + j, 2, 2);
  }
  function check(ok) {
    if (!ok) throw Error("Invalid or oversized picture-only stream");
  }
  function b64(u) {
    const s = [];
    for (let j = 0; j < u.length; j += 8192) s.push(String.fromCharCode(...u.subarray(j, j + 8192)));
    return btoa(s.join(""));
  }
  const raw = (s) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));
  function fixed(x, d) {
    // The Python carrier prints ties to even. Binary ties at decimal
    // precision d have an odd numerator over exactly 2^(d+1).
    const r = Math.abs(x) * 2 ** (d + 1);
    if (Number.isInteger(r) && r % 2 === 1) {
      const k = Math.floor(Math.abs(x) * 10 ** d);
      if (k % 2 === 0) return (x < 0 ? "-" : "") + (k / 10 ** d).toFixed(d);
    }
    return x.toFixed(d);
  }
  function shape(g) {
    if (g.width === 32 && g.height === 32) {
      let l = 32,
        r = -1;
      for (let j = 0; j < 4096; j += 4) {
        const a = g.rgba;
        if (a[j] !== a[j + 1] || a[j] !== a[j + 2] || a[j + 3] !== 255) return [0, 0, "print"];
        if (a[j] < 255) {
          const t = (j / 4) % 32;
          l = Math.min(l, t);
          r = Math.max(r, t);
        }
      }
      if (r < 0) return [9, 9, "space"];
      return [Math.max(0, l - 1), Math.max(0, 30 - r), PocketEngine.same(g, turn) ? "turn" : "letter"];
    }
    return [0, 0, "print"];
  }
  function reference(i, g) {
    const w = g.width,
      h = g.height,
      [l, r, kind] = shape(g);
    const a = Math.min(4 / h, 7 / w);
    const ew = kind === "print" ? w * a : 1,
      eh = kind === "print" ? h * a : 1;
    const style =
      "--w:" +
      fixed(ew, 5) +
      "em;--h:" +
      fixed(eh, 5) +
      "em;--l:" +
      fixed(-l / w, 6) +
      "em;--r:" +
      fixed(-r / w, 6) +
      "em;--cl:" +
      fixed((100 * l) / w, 5) +
      "%;--cr:" +
      fixed((100 * r) / w, 5) +
      "%";
    return (
      '<svg aria-hidden="true" class="' +
      kind +
      '" style="' +
      style +
      '" viewBox="0 0 ' +
      w +
      " " +
      h +
      '"><use href="#g' +
      i +
      '"/></svg>' +
      (kind === "turn" ? "<br>" : "")
    );
  }
  async function fingerprint(bank, ids) {
    const bytes = new Uint8Array(7 + 32 * ids.length);
    bytes.set(enc.encode("folio/1"));
    const hashes = await batch(bank, async (g) => {
      const v = new Uint8Array(8 + g.rgba.length),
        data = new DataView(v.buffer);
      data.setUint32(0, g.width, true);
      data.setUint32(4, g.height, true);
      v.set(g.rgba, 8);
      return new Uint8Array(await crypto.subtle.digest("SHA-256", v));
    });
    for (let j = 0; j < ids.length; j++) bytes.set(hashes[ids[j]], 7 + 32 * j);
    return PocketEngine.sha(bytes);
  }
  async function batch(v, job) {
    const out = [];
    for (let i = 0; i < v.length; i += 16) out.push(...(await Promise.all(v.slice(i, i + 16).map(job))));
    return out;
  }
  function area(page) {
    let sum = 0;
    for (const g of page) {
      check(g.width > 0 && g.height > 0 && g.width <= 128 && g.height <= 128);
      sum += g.width * g.height;
    }
    return sum;
  }
  async function sheet(page, preserved = null) {
    check(page.length > 0 && page.length <= 8192 && area(page) <= 48000000);
    const { bank, ids } = PocketEngine.unique(page);
    check(area(bank) <= 16000000);
    if (preserved) check(preserved.length === bank.length);
    const blobs =
      preserved ||
      (await batch(bank, async (c) =>
        b64(new Uint8Array(await (await PocketFrame.png(c)).arrayBuffer())),
      ));
    const imgs = bank.map(
      (g, k) =>
        '<image id="g' +
        k +
        '" width="' +
        g.width +
        '" height="' +
        g.height +
        '" href="data:image/png;base64,' +
        blobs[k] +
        '"/>',
    );
    const refs = bank.map((g, i) => reference(i, g));
    const header =
      "<header><strong>EquiSymbol</strong><small>" +
      page.length +
      " marks / " +
      bank.length +
      " images</small></header>\n" +
      "<p>原始字形 &nbsp; Original ink</p>\n" +
      '<input type="checkbox" id="zoom"><label for="zoom">放大 &nbsp; Enlarge</label>\n' +
      '<input type="checkbox" id="cells"><label for="cells">逐字形 &nbsp; Show cells</label>\n' +
      '<svg class="defs" xmlns="http://www.w3.org/2000/svg"><defs>';
    const doc =
      [BookCarrierHead, header, ...imgs, mark].join("\n") +
      Array.from(ids, (i) => refs[i]).join("") +
      "</main>\n<footer>SHA-256 &nbsp; " +
      (await fingerprint(bank, ids)) +
      "</footer>\n</body></html>\n";
    check(enc.encode(doc).length <= maxFile);
    return doc;
  }
  async function read(file) {
    check(file.size > 0 && file.size <= maxFile);
    const doc = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(
      await file.arrayBuffer(),
    );
    check(doc.startsWith(BookCarrierHead + "\n"));
    const at = doc.indexOf(mark);
    check(at > 0);
    const use = /<use href="#g([0-9]{1,4})"\/>/g;
    const images =
      /<image id="g([0-9]{1,4})" width="([0-9]{1,5})" height="([0-9]{1,5})" href="data:image\/png;base64,([A-Za-z0-9+/=]+)"\/>/g;
    const bank = [],
      saved = [],
      ids = [];
    let sum = 0;
    for (const part of doc.slice(0, at).matchAll(images)) {
      const w = +part[2],
        h = +part[3];
      check(+part[1] === saved.length && saved.length < 8192 && w >= 1 && h >= 1 && w <= 128 && h <= 128);
      sum += w * h;
      check(sum <= 16000000);
      const png = raw(part[4]),
        v = new DataView(png.buffer);
      check(b64(png) === part[4] && png.length >= 57 && png.length <= 6 * w * h + 129);
      check(v.getUint32(16) === w && v.getUint32(20) === h && png[25] === 6);
      check(v.getUint32(33) === png.length - 57);
      bank.push(png);
      saved.push(part[4]);
    }
    for (const ref of doc.slice(at).matchAll(use)) {
      check(ids.length < 8192 && +ref[1] < bank.length);
      ids.push(+ref[1]);
    }
    const decoded = await batch(bank, async (data) => {
      const img = await PocketFrame.pixels(new Blob([data]));
      check(img);
      return img;
    });
    const page = ids.map((i) => decoded[i]);
    check((await sheet(page, saved)) === doc);
    return page;
  }
  return Object.freeze({ sheet, read, reference, fingerprint });
})();
