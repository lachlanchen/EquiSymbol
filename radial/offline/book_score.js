// Stream overlapping score bands. Retire a start once no later view can
// see it. Source images are recovered only after decoding the long address.
const PocketScroll = (() => {
  "use strict";
  const capacity = 960,
    width = 96,
    extent = 64 ** 3;
  function require(ok, text) {
    if (!ok) throw new Error(text);
  }
  function views(q, n) {
    require(Number.isInteger(q) &&
      q > 0 &&
      q < capacity &&
      Number.isInteger(n) &&
      n > 0 &&
      n <= extent, "Invalid scroll size");
    const c = capacity - q;
    if (n <= c) return [[0, n]];
    require(c >= 4 * width, "For a long passage use a question of at most 576 cells");
    const count = Math.ceil((n - c) / 4),
      maxGap = Math.floor((c - 2 * width) / 4);
    const gaps = Math.ceil(count / maxGap);
    const out = [];
    for (let j = 0; j <= gaps; j++) {
      const l = 4 * Math.floor((j * count) / gaps);
      out.push([l, Math.min(n, l + c)]);
    }
    return out;
  }
  function valid(start, length) {
    return (
      Number.isInteger(start) &&
      Number.isInteger(length) &&
      start >= 0 &&
      length >= 1 &&
      length <= width &&
      start + length <= extent
    );
  }
  function encode(start, length) {
    require(valid(start, length), "Invalid response extent");
    const bytes = new Uint8Array(80);
    const entries = [start >> 12, (start >> 6) & 63, start & 63, length - 1];
    let pos = 0;
    for (let f = 0; f < 4; f++)
      for (let j = 0; j < (f === 3 ? 128 : 64); j++) {
        let m = j & entries[f];
        m ^= m >> 4;
        m ^= m >> 2;
        m ^= m >> 1;
        bytes[pos >> 3] |= (m & 1 ? 2 : 1) << (6 - (pos & 7));
        pos += 2;
      }
    return bytes;
  }
  function decode(bytes) {
    require(bytes instanceof Uint8Array && bytes.length === 80, "Truncated book address");
    const errors = [];
    let pos = 0;
    function take(n) {
      const a = new Int32Array(n);
      for (let j = 0; j < n; j++, pos += 2) {
        const v = (bytes[pos >> 3] >> (6 - (pos & 7))) & 3;
        a[j] = 2 * ((v & 1) - (v >> 1));
      }
      for (let step = 1; step < n; step *= 2)
        for (let i = 0; i < n; i += 2 * step)
          for (let j = i; j < i + step; j++) {
            const s = a[j],
              t = a[j + step];
            a[j] = s + t;
            a[j + step] = s - t;
          }
      let best = 0;
      for (let j = 1; j < n; j++) if (a[j] > a[best]) best = j;
      const changes = n - a[best] / 2;
      require(2 * changes < n, "Cannot repair address");
      errors.push(changes);
      return best;
    }
    const start = take(64) * 4096 + take(64) * 64 + take(64),
      length = take(128) + 1;
    require(valid(start, length), "Invalid decoded extent");
    return { start, length, errors };
  }
  function cells(packet, page) {
    const { start, length } = decode(packet);
    require(start + length <= page.length, "Selection outside page");
    return page.slice(start, start + length);
  }
  function legal(n) {
    const m = Math.min(n, width);
    return n * m - (m * (m - 1)) / 2;
  }
  function combine(q, n, read) {
    const spans = views(q, n),
      size = spans[0][1] * width;
    const sums = new Float64Array(size),
      counts = new Uint16Array(size);
    // One log-mass per source position supports a long-range navigation aid.
    const positions = new Float64Array(n),
      steps = [];
    let delta = 0,
      prev = null,
      end = 0,
      done = 0,
      high = -Infinity,
      low = -Infinity,
      top = -1,
      second = -1;
    for (let r = 0; r < spans.length; r++) {
      const [l, u] = spans[r],
        len = u - l;
      const z = read(l, u, r);
      require(z.length === len * width, "Incorrect view length");
      let shift = 0,
        overlap = 0;
      if (prev) {
        const shared = end - l;
        require(shared >= width * 2, "Missing common alternatives");
        const start = prev.length - shared * width;
        for (let i = 0; i < shared; i++)
          for (let j = 0; j < Math.min(width, shared - i); j++) {
            const addr = i * width + j;
            shift += z[addr] - prev[start + addr];
            overlap++;
          }
        shift /= overlap;
        delta += shift;
      }
      steps.push({ start: l, end: u, shift, overlap });
      for (let i = 0; i < len; i++)
        for (let j = 0; j < width; j++) {
          const k = i * width + j;
          if (i + j < len) {
            require(Number.isFinite(z[k]), "Nonfinite answer");
            counts[k]++;
            sums[k] += z[k] - delta;
          } else require(z[k] === -Infinity, "Unmasked tail");
        }
      const retire = r === spans.length - 1 ? len : spans[r + 1][0] - l;
      for (let i = 0; i < retire; i++) {
        let greatest = -Infinity,
          acc = 0;
        const stop = Math.min(width, n - l - i);
        done += stop;
        for (let j = 0; j < stop; j++) {
          const ix = i * width + j,
            addr = ix + l * width;
          require(counts[ix] > 0, "Missing location");
          const value = sums[ix] / counts[ix];
          if (value > high) {
            second = top;
            low = high;
            top = addr;
            high = value;
          } else if (value > low) {
            second = addr;
            low = value;
          }
          if (value > greatest) {
            acc = acc * Math.exp(greatest - value) + 1;
            greatest = value;
          } else acc += Math.exp(value - greatest);
        }
        positions[l + i] = greatest + Math.log(acc);
      }
      const move = retire * width;
      for (const v of [sums, counts]) {
        v.copyWithin(0, move);
        v.fill(0, size - move);
      }
      prev = z;
      end = u;
    }
    require(done === legal(n) && top >= 0, "Incomplete scoring");
    let norm = 0;
    for (let j = 0; j < n; j++) {
      positions[j] = Math.exp(positions[j] - high);
      norm += positions[j];
    }
    require(Number.isFinite(norm) && norm > 0, "Nonfinite mass");
    for (let j = 0; j < n; j++) positions[j] /= norm;
    const packet = encode(Math.floor(top / width), (top % width) + 1);
    const response = decode(packet);
    require(response.start * width + response.length - 1 === top &&
      !response.errors.some(Boolean), "Address corrupt");
    return {
      ...response,
      packet,
      views: steps,
      intervals: done,
      positions,
      probability: 1 / norm,
      score: high,
      alternative:
        second < 0
          ? null
          : {
              start: Math.floor(second / width),
              length: (second % width) + 1,
              probability: Math.exp(low - high) / norm,
            },
    };
  }
  function select(engine, question, page, audit = null) {
    require(question.length <= 959 &&
      page.length <= 8192, "Use at most 959 question and 8,192 page glyphs");
    const decision = combine(question.length, page.length, (a, b) => {
      const obs = engine.observe(question, page.slice(a, b)),
        record = engine.score(obs, true);
      if (audit) audit(a, b, obs, record);
      return record.scores;
    });
    const answer = cells(decision.packet, page);
    return { decision, answer };
  }
  return Object.freeze({ views, encode, decode, cells, combine, select });
})();
