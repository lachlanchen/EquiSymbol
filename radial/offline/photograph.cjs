// Append to the checked-in, unmodified web modules. stdin is a page of
// anonymous source pixels and the fixed column sensor, never a transcript.
"use strict";
const payload = JSON.parse(require("node:fs").readFileSync(0, "utf8"));
const bytes = (x) => new Uint8Array(Buffer.from(x, "base64"));
const raster = { width: payload.width, height: payload.height, rgba: bytes(payload.source) };
if (payload.split) PocketColumn.load(bytes(payload.split.kernel), bytes(payload.split.state));
const result = ChronicleReader.photo(!!payload.split, raster, payload.mode);
if (!result.cells.length || result.cells.length > 320)
  throw Error("Expected 1–320 cells in a pictured question");
process.stdout.write(
  JSON.stringify({
    route: result.route,
    lines: result.lines ?? null,
    cells: result.cells.map((g) => ({
      width: g.width,
      height: g.height,
      rgba: Buffer.from(g.rgba).toString("base64"),
      bounds: g.bounds ?? null,
      line: g.line ?? null,
    })),
  }),
);
