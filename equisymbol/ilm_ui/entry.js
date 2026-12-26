function entrySources(out, data) {
  const page = data.trace?.sheet;
  const answer = data.trace?.answer?.trace;
  if (!answer?.prefix || !Array.isArray(page?.entries)) return;
  const card = node("section", "quoted-entry");
  const title = node("div", "entry-title");
  title.append(node("strong", "", page.title || "—"),
    node("span", "meta", page.edition === "commons"
      ? lang("Public atlas", "公共图集")
      : lang("Local reference · public atlas", "本地书库 · 公共图集")));
  card.append(title);
  const selections = node("div", "entry-order");
  for (const step of data.aligned) {
    const ref = page.entries[step.number - 1];
    const at = node("button", "");
    at.type = "button";
    at.append(node("span", "", step.number + ""), document.createTextNode(ref.label));
    const addresses = ref.addresses.map((a) => a.title || a.source || a.page || a.stage).filter(Boolean);
    at.title = addresses.join("\n");
    at.onclick = () => {
      const sheet = out.querySelector("details");
      if (!sheet) return;
      sheet.open = true;
      sheet.scrollIntoView({behavior: "smooth", block:"nearest"});
    };
    selections.append(at);
  }
  if (selections.children.length) {
    card.append(node("p", "meta", lang("Sources in the order returned", "按回答顺序列出所引图文")), selections);
  } else card.append(node("p", "meta", lang("No rows selected", "模型没有选中条目")));
  if (data.stop === "prefix_cap")
    card.append(node("p","problem",lang("The selection reached its limit.", "选图已达到上限。")));
  out.append(card);
}
