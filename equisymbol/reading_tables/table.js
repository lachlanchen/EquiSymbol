// A row-and-column view of the returned reading. It never supplies the answer.
(() => {
  Object.assign(words,{
    table:["Table · CPU","表格 · CPU"],
    gridTip:["Paste spreadsheet cells, drop a table screenshot or reopen a paired reading. Name a row and ask for one value. Check the highlighted source before using it.","可粘贴多行表格、放入表格截图或重新使用双层字形流。用名称指定一行，问其中一项。使用前请核对高亮的原文。"],
    gridRead:["Read a single rectangular table with visible columns. Paste text with tabs between cells and one line per row.","识读单个矩形表格。粘贴文字时用制表符分列，每行一条记录。"],
    gridHelp:["The last pictured table stays in local memory until another picture replaces it or the studio closes.","最后识读的表格图片仅保留在本机内存中，换图或关闭程序即释放。"],
    gridBusy:["Reading the table locally…","正在本机识读表格…"],
    gridCheck:["Check the table reading","核对表格识读结果"],
    gridLegend:["Blue marks the matched key. Green marks the quoted cell. These are the reader’s selections. Check the print.","蓝色为匹配项，绿色为模型选中的答案。请核对原图。"],
    gridUnknown:["Untranscribed shapes remain in the glyph view.","未能转写的字形保留在字形视图中。"],
    gridMissing:["I could not match a unique entry. Check the name and the table reading.","无法匹配唯一的记录，请核对名称和表格识读结果。"],
    gridAsk:["Ask a table","查表"],
    gridReadButton:["Read table","读取表格"],
    gridShot:["Paste a spreadsheet range or a table image. You can also use a paired stream.","粘贴表格区域或截图，也可重用双层字形流。"],
    gridPrompt:["Ask for one field. Include a visible name as written in the table.","问题中请用表格内的原名，询问一个字段。"],
    gridLocal:["Table reader · CPU","表格模型 · CPU"],
    gridTrial:["Experimental","实验功能"],
  });
  options.layouts.push("table");
  const opener=button("",()=>{
    if(lock)return;
    task="answer";
    dirty();
    sync();
    $("layout").value="table";
    sync();
    if(!report)idle();
  },"plain");
  opener.dataset.mode="gridAsk";
  opener.id="table-action";
  $("tabs").querySelector('[data-mode="answer"]').after(opener);
  const grid=tag("section","","table-result");
  grid.id="table-result";
  grid.hidden=true;
  $("result").after(grid);
  function update(){
    const enabled=$("layout").value==="table";
    const asking=enabled && task==="answer";
    const answer=$("tabs").querySelector('[data-mode="answer"]');
    if(enabled){
      $("toggle").hidden=true;
      $("temporary").checked=false;
      $("quick").hidden=true;
      $("courseNote").hidden=false;
      $("courseNote").textContent=t("gridHelp");
      $("tip").hidden=false;
      $("tip").textContent=(TABLE_TRIAL?t("gridTrial")+" · ":"")+t(asking?"gridTip":"gridRead");
      $("p-text").placeholder=t("gridShot");
      if(asking)$("q-text").placeholder=t("gridPrompt");
      if(!lock)$("run").textContent=t(asking?"gridAsk":"gridReadButton")+" · CPU";
      if(asking)answer.setAttribute("aria-pressed","false");
    }
    opener.setAttribute("aria-pressed",String(asking));
  }
  // The original tab's handler keeps the active task on a second click.
  $("tabs").querySelector('[data-mode="answer"]').addEventListener("click",()=>{
    if(lock || $("layout").value!=="table")return;
    $("layout").value="rows";
    dirty();
    sync();
  },true);
  function render(){
    grid.replaceChildren();
    grid.hidden=true;
    const trace=report?.trace;
    if(!trace?.table || !$("result").querySelector(".originTag"))return;
    const rows=report.source.text.split("\n").map(row=>row.split("\t"));
    const here=trace.table.index;
    const key=trace.table.key;
    const selected=(r,c,tuple)=>tuple?.[0]===r && tuple?.[1]===c;
    const detail=tag("details");
    const note=tag("summary",t("gridCheck")+" · "+trace.table.dimensions.join(" × "));
    detail.append(note);
    const area=tag("div","","table-scroll"), table=tag("table");
    table.setAttribute("aria-label",t("gridCheck"));
    for(const [i,row] of rows.entries()){
      const tr=table.insertRow();
      for(const [j,value] of row.entries()){
        const cell=tr.insertCell();
        cell.textContent=value;
        cell.dir="auto";
        if(selected(i,j,key))cell.className="table-key";
        if(selected(i,j,here))cell.className="table-cell";
      }
    }
    area.append(table);
    if(here){
      const addr=lang?"第 "+(here[0]+1)+" 行 · 第 "+(here[1]+1)+" 列":"Row "+(here[0]+1)+" · Column "+(here[1]+1);
      grid.append(tag("strong",addr));
      detail.append(tag("p",t("gridLegend"),"mini"));
    }
    if(trace.status==="declined")grid.append(tag("p",t("gridMissing"),"warn"));
    if(report.source.anonymous)detail.append(tag("p",t("gridUnknown"),"mini"));
    detail.append(area);
    detail.open=!here;
    grid.append(detail);
    grid.hidden=false;
  }
  new MutationObserver(update).observe($("layout"),{childList:true});
  new MutationObserver(render).observe($("result"),{childList:true});
  sync();
})();
