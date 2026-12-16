// The two deployments use exactly the same code. In the web edition the
// only requests are for fixed, public assets. User inputs never enter a URL.
const StudyAssets = (() => {
  "use strict";
  const get = (id) => document.getElementById(id);
  const meta = JSON.parse(get("study-manifest").textContent);
  const tasks = new Map();
  const length = new Map();
  const hash = async (data) => {
    const result = new Uint8Array(await crypto.subtle.digest("SHA-256", data));
    return Array.from(result, (x) => x.toString(16).padStart(2, "0")).join("");
  };
  const notify = (which, loaded) => {
    length.set(which, loaded);
    const count = (length.get("pen") || 0) + (length.get("atlas") || 0);
    const total = meta.pen.bytes + meta.atlas.bytes;
    dispatchEvent(
      new CustomEvent("studyload", { detail: { count, total, which } }),
    );
  };
  function element(text, id) {
    const tag = '<script type="application/json" id="' + id + '">';
    const start = text.indexOf(tag),
      end = text.indexOf("</" + "script>", start + tag.length);
    if (start < 0 || end < 0 || start !== text.lastIndexOf(tag))
      throw Error("Invalid data location");
    return text.slice(start + tag.length, end);
  }
  async function fetchBytes(asset, which) {
    if (!/^https?:$/.test(location.protocol))
      throw Error("Open the offline edition or use the published site.");
    const url = new URL(asset.file, location.href);
    url.searchParams.set("v", asset.sha.slice(0, 12));
    const response = await fetch(url, {
      credentials: "omit",
      mode: "same-origin",
      redirect: "error",
      referrerPolicy: "no-referrer",
      cache: "default",
    });
    if (!response.ok || !response.body)
      throw Error("Could not load " + asset.file);
    const buffer = new Uint8Array(asset.bytes);
    const reader = response.body.getReader();
    let pos = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (pos + value.byteLength > buffer.length) {
        await reader.cancel();
        throw Error("Wrong file size: " + asset.file);
      }
      buffer.set(value, pos);
      pos += value.byteLength;
      notify(which, pos);
    }
    if (pos !== buffer.length || (await hash(buffer)) !== asset.sha)
      throw Error("Wrong file signature: " + asset.file);
    return new TextDecoder("utf-8", { fatal: true }).decode(buffer);
  }
  async function load(which) {
    if (!globalThis.crypto?.subtle)
      throw Error(
        "Please open this edition using HTTPS, localhost or an offline file.",
      );
    const release = meta[which];
    const text = meta.online ? await fetchBytes(release, which) : null;
    const toAdd = [];
    for (const id of release.keys) {
      const el = get(id);
      if (meta.online ? el !== null : !el || el.type !== "application/json")
        throw Error("Unexpected model element");
      const data = meta.online ? element(text, id) : el.textContent;
      if ((await hash(new TextEncoder().encode(data))) !== meta.fields[id])
        throw Error("Changed data: " + id);
      if (meta.online) {
        const tag = document.createElement("script");
        tag.type = "application/json";
        tag.id = id;
        tag.textContent = data;
        toAdd.push(tag);
      }
    }
    document.body.append(...toAdd);
    notify(which, release.bytes);
  }
  function ensure(which) {
    if (!tasks.has(which))
      tasks.set(
        which,
        load(which).catch((e) => {
          tasks.delete(which);
          throw e;
        }),
      );
    return tasks.get(which);
  }
  return Object.freeze({ meta, hash, ensure });
})();
