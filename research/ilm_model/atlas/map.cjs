"use strict";
const fs = require("node:fs"),
  crypto = require("node:crypto"),
  path = require("node:path");
const input = require("../../../radial/offline/pen_input.js");
const Bridge = require("../../../radial/offline/atlas_bridge.js");
const src = process.argv[2];
const data = Object.fromEntries(
  [
    "atlas",
    "tokens",
    "hex",
    "alphabet",
    "bank",
    "reverse",
    "names",
    "tiles",
  ].map((k) => [k, new Uint8Array(fs.readFileSync(path.join(src, k)))]),
);
const decode = (bytes) =>
  new TextDecoder("utf-8", { fatal: true }).decode(bytes);
const press = input.letters(data);
const left = decode(data.alphabet),
  right = decode(data.names);
const t = performance.now();
const bridge = Bridge.compile(left, data.atlas, right, data.tiles);
const t1 = performance.now();
const before = crypto.createHash("sha256"),
  after = crypto.createHash("sha256"),
  routes = {};
for (const c of left) {
  // Strip the press identity. Only the displayed bytes go across.
  const { width, height, rgba } = press.mark(c);
  before.update(rgba);
  const out = bridge.read([{ width, height, rgba }]);
  const item = out.cells[0],
    route = out.routes[0];
  if (
    Object.keys(item).sort().join(" ") !== "height rgba width" ||
    item.width !== 32 ||
    item.height !== 32 ||
    item.rgba === rgba
  )
    throw Error("Bridge identity");
  after.update(item.rgba);
  routes[route] = 1 + (routes[route] || 0);
}
process.stdout.write(
  JSON.stringify({
    stats: bridge.stats,
    routes,
    before: before.digest("hex"),
    after: after.digest("hex"),
    table: crypto.createHash("sha256").update(bridge.table()).digest("hex"),
    timing_ms: { compilation: t1 - t, enumeration: performance.now() - t1 },
  }),
);
