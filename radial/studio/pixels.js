"use strict";

// Keep the highlight on a second canvas. Only native raster bytes travel
// back through the camera, with no text field or predicted symbol IDs.
{
  const size=32, grid=$("grid"), plane=$("glyphs"), overlay=$("picked");
  const ctx=plane.getContext("2d",{alpha:false}), mark=overlay.getContext("2d");
  let busy=false, epoch=0, current, reference, original, sequence, output;
  const slot=()=>Number($("cell").value)-1;
  const dirty=()=>current && current.text!==original;
  const error=ex=>txt("gridAlert",ex.message || String(ex));
  function guard(wait=false){
    busy=wait;
    for (const key of ["replace","reusePng","savePng","cell","after"]) $(key).disabled=wait;
    $("undo").disabled=wait || !dirty();
    $("prevGrid").disabled=wait || dirty() || !current?.page;
    $("nextGrid").disabled=wait || dirty() || !current || current.page+1>=current.pages;
  }
  async function watch(fn) {
    if(busy) return;
    const key=epoch;
    guard(true); txt("gridAlert");
    try {await fn(key);}
    catch(ex) {if(key===epoch) error(ex);}
    finally {if(key===epoch) guard();}
  }
  async function picture(sheet) {
    const img=new Image();
    img.src=pngSrc(sheet);
    await img.decode();
    if(img.naturalWidth!==size*sheet.columns || img.naturalHeight!==size*sheet.rows)
      throw new Error(t("Grid dimensions changed.","字格尺寸不一致。"));
    return img;
  }
  function locate(i){
    const cols=current.sheet.columns;
    return [i%cols*size,Math.floor(i/cols)*size];
  }
  function select(){
    const i=slot();
    mark.clearRect(0,0,plane.width,plane.height);
    txt("before");
    if(!current || !Number.isInteger(i) || i<0 || i>=sequence.length) return;
    const [x,y]=locate(i);
    mark.fillStyle="#b8551423";mark.strokeStyle="#af4a14";
    mark.lineWidth=2;mark.fillRect(x,y,size,size);
    mark.strokeRect(x+1,y+1,size-2,size-2);
    txt("before","U+"+sequence[i].codePointAt(0).toString(16).toUpperCase().padStart(4,"0"));
  }
  function restore(){
    current.text=original;
    sequence=Array.from(original);
    ctx.drawImage(reference,0,0);
    $("after").value="";
    txt("gridAlert");select();
  }
  async function viewPage(page,key){
    const v=output ? reply.stream : view;
    // A reply already includes its model-rendered PNG. Long inputs use
    // 512-cell viewports with page breaks only at complete Unicode scalars.
    const record=output ? {sheet:reply.sheet,page:0,pages:1,start:0,bundle:reply.bundle} :
      await post("sheet",{value:{stream:transport(v)},page});
    if(record.bundle!==card.bundle) throw new Error(t("Model changed.","模型已更换。"));
    const sheet=record.sheet;
    const img=await picture(sheet);
    if(epoch!==key) return;
    original=String.fromCodePoint(...v.codepoints.slice(record.start,record.start+sheet.length));
    current=record;reference=img;
    plane.width=overlay.width=img.naturalWidth;
    plane.height=overlay.height=img.naturalHeight;
    $("cell").max=sheet.length;
    $("cell").value=1;
    visible("pager",record.pages>1);
    txt("gridNumber",num(page+1)+" / "+num(record.pages));
    txt("gridTitle",output?t("Output glyphs","输出字格"):t("Input glyphs","输入字格"));
    txt("pixelStats",sheet.columns+" × "+sheet.rows+"  ·  32 px  ·  "+
      t("characters ","字符 ")+num(record.start+1)+"–"+num(record.start+sheet.length));
    restore();
    if(!grid.open) grid.showModal();
    $("stage").parentElement.scrollTop=0;
  }
  function open(result) {
    if(busy || generating) return;
    output=result;
    const before=revision;
    epoch++;
    return watch(async key=>{
      try {await viewPage(0,key);}
      catch(ex) {if(!grid.open && before===revision) fail(ex);else throw ex;}
      if (grid.open && (before!==revision || generating)) grid.close();
    });
  }
  action("inputGrid",()=>open(false));
  action("outputGrid",()=>open(true));
  action("closeGrid",()=>grid.close());
  grid.onclose=()=>{epoch++;current=reference=sequence=original=null;guard();};
  action("nextGrid",()=>watch(key=>viewPage(current.page+1,key)));
  action("prevGrid",()=>watch(key=>viewPage(current.page-1,key)));
  action("undo",()=>{restore();guard();});
  $("cell").oninput=select;
  plane.onclick=e=>{
    if(busy) return;
    const rect=plane.getBoundingClientRect();
    const x=Math.floor((e.clientX-rect.left)*current.sheet.columns/rect.width);
    const y=Math.floor((e.clientY-rect.top)*current.sheet.rows/rect.height);
    const i=x+y*current.sheet.columns;
    if(i<0 || i>=sequence.length) return;
    $("cell").value=i+1;
    select();$("after").focus();$("after").select();
  };
  $("swap").onsubmit=e=>{
    e.preventDefault();
    watch(async key=>{
      const i=slot(),value=$("after").value;
      if(!Number.isInteger(i) || i<0 || i>=sequence.length || Array.from(value).length!==1)
        throw new Error(t("Choose one position and one Unicode character.","请选择一个字格并输入一个字符。"));
      const result=await post("sheet",{value:{text:value}});
      if(result.bundle!==card.bundle || result.sheet.length!==1)
        throw new Error(t("Expected one matching cell.","未匹配到单个字格。"));
      const pixel=await picture(result.sheet);
      if(key!==epoch) return;
      ctx.drawImage(pixel,...locate(i));
      sequence[i]=value;
      current.text=sequence.join("");
      select();
      txt("gridAlert",t("Replaced cell ","已替换字格 ")+num(i+1)+
       t(". Use this page as input to read the new pixels.","。将本页用作输入可重新读取像素。"));
    });
  };
  async function blob(){
    if(dirty()) {
      return new Promise((resolve,reject)=>plane.toBlob(b=>b?resolve(b):reject(new Error("PNG encode failed")),"image/png"));
    }
    return new Blob([Uint8Array.from(atob(current.sheet.png),c=>c.charCodeAt(0))],{type:"image/png"});
  }
  action("savePng",()=>watch(async key=>{
    const b=await blob();
    if(key!==epoch) return;
    const a=node("a");
    a.download="equisymbol-"+(output?"output":"input")+"-"+(current.page+1)+(dirty()?"-edited":"")+".png";
    a.href=URL.createObjectURL(b);
    document.body.appendChild(a);a.click();a.remove();
    setTimeout(()=>URL.revokeObjectURL(a.href),30000);
  }));
  action("reusePng",()=>watch(async key=>{
    const b=await blob();
    if(key!==epoch) return;
    grid.close();
    await image(b).catch(fail);
  }));
}
