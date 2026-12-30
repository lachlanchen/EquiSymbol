"use strict";
const el=id=>document.getElementById(id);
const unpack=s=>Uint8Array.from(atob(s), c=>c.charCodeAt(0));
const data=JSON.parse(new TextDecoder().decode(unpack(el("payload").textContent)));
const info={
 root:"Root selects a continuous passage or one of eight short replies.",
 restart:"Restart can point anywhere or draw the next mark. It learns without a forward step.",
 continue:"Continue can draw, point to any source or advance one place from a possible earlier source.",
 disabled:"The same trained writer as Continue runs with forward movement disabled."
};
const action={range:"Quotation",bank:"Stored reply",drawing:"Drawing",point:"Pointer",step:"Forward step"};
const explain={
 range:"The page reader selected a whole range. All marks in it share the same decision.",
 bank:"The reader selected a complete short reply from its learned choices.",
 drawing:"The drawing route contributed more than any one source address. Other votes can still come from the page or question.",
 point:"The strongest contribution came from pointing directly to this position.",
 step:"The writer advanced from a possible source of the preceding mark. Repeated shapes can lead it away from the last highlighted position."
};
let k="continue",idx=0,j=0,answer=null;
const buttons=[...document.querySelectorAll("nav button")];
const pick=el("question-list");
function text(id,s) { el(id).textContent=s; }
function source(name,packet) {
 const img=el(name).querySelector("img");
 img.src="data:image/png;base64,"+data.blobs[packet.png];
 img.alt=packet.text || (name+" · "+packet.marks+" marks");
 const link=el(name+"-dl");
 link.download="ilm-"+(idx+1)+"-"+k+"-"+name+".eqg";
 link.href="data:application/octet-stream;base64,"+data.blobs[packet.packet];
}
function locate(name,packet,at) {
 const wrap=el(name),img=wrap.querySelector("img"),box=wrap.querySelector(".target");
 box.hidden=true;
 if(at==null||!img.complete||!img.naturalWidth)return;
 const [x,y,r,b]=packet.boxes[at];
 Object.assign(box.style,{left:(x*100/img.naturalWidth)+"%",top:(y*100/img.naturalHeight)+"%",
                         width:((r-x)*100/img.naturalWidth)+"%",height:((b-y)*100/img.naturalHeight)+"%"});
 box.hidden=false;
}
function stats(c,v) {
 const item=document.createElement("div"),value=document.createElement("b"),title=document.createElement("small");
 item.className="stat";
 value.textContent=v<0.0005&&v!==0?"<0.05%":(Math.round(v*1000)/10)+"%";
 title.textContent=c;
 item.append(value,title);
 el("prob").append(item);
}
function step(n){
 if(!answer||!answer.trace.length)return;
 const count=answer.trace.length;
 j=Math.min(count-1,Math.max(0,n));
 const w=answer.trace[j],record=data.items[idx].record;
 for(const f of ["page","question"])locate(f,record.documents[f].input,w.field===f?w.site:null);
 for(const f of ["proposed","evidence"])locate(f,answer[f],j);
 el("prev").disabled=j===0;
 el("next").disabled=j===count-1;
 el("seek").value=j+1;
 text("counter",(j+1)+" / "+count);
 text("route",action[w.route]);
 text("where",w.field?(w.field==="page"?"Page":"Question")+" · mark "+(w.site+1):"No single source address");
 text("message",explain[w.route]+(w.crossing?" This step crossed a reading window.":""));
 el("prob").replaceChildren();
 if(k==="root")stats("Range or reply weight",answer.range_or_bank_probability);
 else{
   stats("All votes for mark",w.probability);
   stats("Strongest contribution",w.part);
   stats("Forward rate",w.rate);
 }
}
function show(){
 const item=data.items[idx],record=item.record;
 answer=record?record.answers[k]:null;
 for(const b of buttons)b.setAttribute("aria-pressed",b.dataset.policy===k);
 text("role",info[k]);
 text("source",item.source||"");
 el("body").hidden=!record;
 el("failure").hidden=!!record;
 el("match").hidden=!record||!item.grade;
 if(!record){text("failure","Reading failed · "+item.error);return}
 el("key").hidden=item.reference==null;
 text("ref",item.reference||"");
 if(item.grade){
   const yes=item.grade[k];
   text("match",yes?"Exact match":"Differs from reference");
   el("match").className="score "+(yes?"yes":"no");
 }
 for(const f of ["question","page"]){
   el(f).querySelector(".target").hidden=true;
   source(f,record.documents[f].input);
 }
 const blank=!answer.trace.length;
 text("stop",({complete:"Range or reply",eos:"Stopped",cap:"Length limit"})[answer.stop]);
 el("marks").hidden=el("inspect").hidden=blank;
 el("missing").hidden=!blank;
 if(blank){text("missing","The model emitted an empty answer.");return}
 text("interpret",answer.proposed.text==null?"Unencoded marks":answer.proposed.text);
 for(const f of ["proposed","evidence"])source(f,answer[f]);
 el("seek").max=answer.trace.length;
 step(0);
}
for(const f of ["page","question","evidence","proposed"]){
 const img=el(f).querySelector("img");
 img.addEventListener("load",()=>step(j));
 if(f==="page"||f==="question") continue;
 img.addEventListener("click",event=>{
   if(!answer||!answer[f])return;
   const rect=img.getBoundingClientRect(),x=img.naturalWidth*(event.clientX-rect.left)/rect.width,y=img.naturalHeight*(event.clientY-rect.top)/rect.height;
   let index=0,dist=Infinity;
   answer[f].boxes.forEach(([l,t,r,b],i)=>{
     const d=Math.hypot(Math.max(0,l-x,x-r),Math.max(0,t-y,y-b));
     if(d<dist){index=i;dist=d}
   });
   step(index);
 });
}
for(const b of buttons)b.addEventListener("click",()=>{k=b.dataset.policy;show()});
el("prev").onclick=()=>step(j-1);
el("next").onclick=()=>step(j+1);
el("seek").oninput=()=>step(Number(el("seek").value)-1);
data.items.forEach((record,i)=>{
 const option=document.createElement("option");
 option.textContent=(i+1)+" / "+data.items.length+" · "+(record.question||"Input");
 pick.append(option);
});
el("pages").hidden=data.items.length===1;
pick.onchange=()=>{idx=pick.selectedIndex;show()};
show();
