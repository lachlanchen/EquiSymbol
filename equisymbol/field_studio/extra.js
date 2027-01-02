// Register only modes with completed comparisons. Reuse the same input fields,
// frozen packets and downloads as ordinary page questions.
(() => {
  const features = ACTIVE_OPTIONS;
  Object.assign(words, {
    recall:["Ask directly","直接提问"],
    run_recall:["Give a short answer","简短回答"],
    recallTip:["Ask a short factual question in English or Chinese. This writer uses memory alone. Verify its answer.", "可用中文或英文简短提问。此模式凭模型记忆回答，请另行核实。"],
    recallPlaceholder:["Ask a question or drop in a screenshot of it.", "输入问题，或放入问题截图。"],
    fromMemory:["From model memory. No supporting page. Check before use.","来自模型记忆，没有原文依据。使用前请核实。"],
    paths:["Compare solutions","多次列式"],
    run_paths:["Compare nine attempts","比较九次作答"],
    pathsTip:["Slower. Write one solution and sample eight more. Agreement on a number does not prove the steps.", "较慢。一次直接作答，加上八次采样。数字一致也可能算错。"],
    voteSource:["attempt selected","次的结果入选"],
    voteOf:["of 9 give that number","次作答给出相同数字，共 9 次"],
    voteMore:["Inspect all nine attempts","查看九次作答"],
    noVote:["No complete numeric field. Showing the first attempt.","没有可用的完整数值，显示首次作答。"],
    pathPicked:["selected","入选"],
    noPath:["empty","空白"],
  });
  const tabs=$("tabs");
  function add(name, after) {
    const b=button(t(name),()=>{
      if(task===name || lock)return;
      task=name;
      dirty();
      sync();
      if(!report)idle();
    });
    b.dataset.mode=name;
    const anchor=tabs.querySelector('[data-mode="'+after+'"]');
    anchor.after(b);
  }
  if(features.recall) add("recall","answer");
  if(features.paths) add("paths","work");
  const extra=tag("section","","writingDetail");
  extra.id="writingDetail";
  extra.hidden=true;
  $("result").after(extra);
  function updateForm(){
    if ($('toggle').hidden && task==='answer') $('temporary').checked=false;
    if(task==="recall"||task==="paths"){
      $("courseNote").textContent=t(task+"Tip");
      $("tip").hidden=true;
      $("p").querySelector("label").textContent=t(task==="recall"?"question":"problem");
      $("p-text").placeholder=t(task==="recall"?"recallPlaceholder":"hintP");
    }
  }
  function updateResult(){
    extra.replaceChildren();
    extra.hidden=true;
    const data=report?.trace;
    if (!data || !$("result").querySelector(".originTag"))return;
    if (data.operation==="recall"){
      extra.append(tag("div",t("fromMemory"),"warn"));
    }else if (data.operation==="paths"){
      const info=data.extra;
      const header=lang ?
      "第 "+(info.index+1)+" "+t("voteSource")+"，"+info.support+" "+t("voteOf") :
       "Selected attempt "+(info.index+1)+". "+info.support+" "+t("voteOf")+".";
      extra.append(tag("strong",info.valid?header:t("noVote")));
      const details=tag("details");
      details.append(tag("summary",t("voteMore")));
      const list=tag("ol");
      for(const [i,v] of info.paths.entries()){
        const line=tag("li");
        line.value=i+1;
        if(i===info.index)line.append(tag("span",t("pathPicked")+" · ","originTag"));
        line.append(tag("code",v.text||t("noPath")),tag("span"," · "+v.stop,"mini"));
        list.append(line);
      }
      details.append(list);
      extra.append(details);
    }else return;
    extra.hidden=false;
  }
  new MutationObserver(updateForm).observe($("layout"),{childList:true});
  new MutationObserver(updateResult).observe($("result"),{childList:true});
  sync();
})();
