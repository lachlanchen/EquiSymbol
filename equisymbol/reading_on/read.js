'use strict';
const $ = id => document.getElementById(id)
const en = new URLSearchParams(location.search).get('lang') === 'en'
const words = (cn, english) => en ? english : cn
if (en) {
  document.documentElement.lang = 'en'
  document.title = 'Read & write · EquiSymbol'
  $('lang').href = '/'
  $('lang').textContent = '中文'
  $('lang').lang = 'zh-Hans'
  document.querySelectorAll('[data-en]').forEach(el => el.textContent = el.dataset.en)
  document.querySelectorAll('[data-alt]').forEach(el => el.alt = el.dataset.alt)
}
const say = text => $('status').textContent = text
const make = (tag, parent, text, cls) => {
  const p = document.createElement(tag)
  if (text) p.textContent = text
  if (cls) p.className = cls
  parent.append(p)
  return p
}
const picked = {}
let stale = 0
let returned = null
let links = []
const revoke = () => {
  links.forEach(s => URL.revokeObjectURL(s))
  links = []
}
function resetResult(){
  stale++
  returned = null
  $('result').hidden = true
  $('waiting').hidden = false
  $('timing').textContent = ''
  $('save').replaceChildren()
  $('sourcefiles').replaceChildren()
  $('answer').onload=null
  $('answer').removeAttribute('src')
  $('origins').hidden=true
  $('trace').replaceChildren()
  $('detail').textContent=''
  $('askInk').hidden=true
  $('asked').removeAttribute('src')
  document.querySelectorAll('.sourceview svg').forEach(s=>s.remove())
  $('selection').removeAttribute('src')
  $('zoom').removeAttribute('href')
  $('identity').textContent = ''
  say('')
  revoke()
}
function displayFile(key, obj, name){
  resetResult()
  const input = $(key), attach = $(key+'-attachment')
  attach.replaceChildren()
  attach.hidden = !obj
  input.hidden = !!obj
  input.value = ''
  picked[key]=obj
  if (obj && obj.kind==='image'){
    const img = make('img',attach)
    img.src = 'data:image/'+obj.type+';base64,'+obj.value
    img.alt = words('输入图片预览','Input picture')
  }
  if (obj) make('span',attach,name)
  $(key+'-remove').hidden = !obj
  $(key+'-file').value = ''
}
const invalid = words('请使用横排文字、完整的 EQG 字形流或单张图片。','Use horizontal text, a valid EQG tape or a single picture.')
const limit = words('文件过大，请使用不超过 8 MiB 的文件。','Use a file up to 8 MiB.')
const b64 = file => new Promise((ok,fail) => {
  const r = new FileReader()
  r.onload = () => ok(String(r.result).split(',')[1])
  r.onerror = fail
  r.readAsDataURL(file)
})
async function accept(key,file){
  if (!file) return
  if (file.size > 8*1024*1024){ say(limit); return }
  try{
    if (/\.json$/i.test(file.name)){
      const value = JSON.parse(await file.text())
      if (!Array.isArray(value) || !value.every(Number.isSafeInteger)) throw Error()
      displayFile(key,{value,kind:'tokens'},file.name)
    }else if (/\.eq[gs]$/i.test(file.name)){
      displayFile(key,{kind:'glyphs',value:await b64(file)},file.name)
    }else if (/\.txt$/i.test(file.name)){
      const text = await file.text()
      if (text.length>4096) throw Error()
      displayFile(key,null)
      $(key).value=text
    }else{
      const type=file.type.split('/')[1]
      if (!['png','jpeg','webp'].includes(type)) throw Error()
      displayFile(key,{kind:'image',type,value:await b64(file)},file.name)
    }
  }catch(_){say(invalid)}
}
function create(key,name,help,rows){
  const box = make('div',$('fields'),null,'field')
  const row = make('div',box,null,'fieldline')
  const label = make('label',row,name)
  label.htmlFor=key
  const tools=make('div',row,null,'tools')
  const remove=make('button',tools,words('移除','Remove'),'link subdued')
  remove.id=key+'-remove'
  remove.hidden=true
  remove.onclick=()=>{displayFile(key,null); $(key).focus()}
  const choose=make('button',tools,words('＋ 打开文件','＋ Open file'),'link')
  choose.setAttribute('aria-label',name+words(' 打开文件',' open file'))
  const picker=make('input',tools)
  picker.id=key+'-file'
  picker.hidden=true
  picker.type='file'
  picker.accept='.png,.jpg,.jpeg,.webp,.txt,.json,.eqg,.eqs'
  choose.onclick=()=>picker.click()
  picker.onchange=()=>accept(key,picker.files[0])
  const area=make('textarea',box)
  area.id=key
  area.placeholder=help
  area.maxLength=4096
  area.rows=rows
  area.oninput=resetResult
  area.addEventListener('paste',e=>{
    const file=e.clipboardData.files[0]
    if (file){e.preventDefault();accept(key,file)}
  })
  box.ondragover=e=>{e.preventDefault();box.classList.add('drag')}
  box.ondragleave=()=>box.classList.remove('drag')
  box.ondrop=e=>{
    e.preventDefault()
    box.classList.remove('drag')
    accept(key,e.dataTransfer.files[0])
  }
  const panel=make('div',box,null,'attached')
  panel.hidden=true
  panel.id=key+'-attachment'
}
create('passage',words('原文','Passage'),words('输入中文，或将图片、字形流拖到这里','Type Chinese, paste a screenshot or drop a glyph stream here'),4)
create('ask',words('问题','Question'),words('问一个关于原文的问题。整页含题时请留空。','Ask about the passage. Leave blank for a complete form.'),2)
$('options').oninput=resetResult
let task='compose'
function select(next){
  resetResult()
  task=next
  for(const el of $('tasks').children) el.setAttribute('aria-pressed',String(next===el.id))
  $('alternatives').hidden=next!=='choose'
}
for(const el of $('tasks').children) el.onclick=()=>select(el.id)
const clear=()=>{
  displayFile('passage',null)
  displayFile('ask',null)
  $('options').value=''
  $('passage').focus()
}
$('clear').onclick=clear
$('sample').onclick=()=>{
  clear()
  if(task==='choose') $('options').value='周一\n周三\n周五\n周日'
  $('passage').value='阅览室原定本周三整理书架。因屋顶漏水，整理时间改到周五。读者周三仍可正常借书，周五只收还书。'
  $('ask').value='这次整理书架改到哪天？'
}
$('reuse').onclick=()=>{
  if(!returned) return
  const data=returned
  clear()
  displayFile('passage',{kind:'glyphs',value:data},words('上一次回答的字形 · answer.eqg','Previous answer · answer.eqg'))
  $('ask').focus()
}
function blobURL(text,kind){
  const raw=atob(text)
  const bytes=new Uint8Array(raw.length)
  for(let i=0;i<bytes.length;i++) bytes[i]=raw.charCodeAt(i)
  const address=URL.createObjectURL(new Blob([bytes],{type:kind}))
  links.push(address)
  return address
}
const item=key=>picked[key] || ($(key).value.trim() ? {kind:'text',value:$(key).value} : null)
const hint={
  busy:words('有其他阅读任务，请稍后重试。','Another question is being read. Try again shortly.'),
  input:invalid,size:limit,
  verify:words('核对裁片失败，请换一张更清晰的图片。','Source and decoded marks differ. Try a clearer image.'),
  overflow:words('请缩短题目或选项。','Use a shorter question or fewer words in the options.'),
  reader:words('这次未能完成阅读。','The local reader could not finish.'),
  no_question:words('找不到问题。请在问题栏单独输入。','No question located. Add one in the question field.'),
  no_passage:words('没有找到原文，请重新输入。','No passage located. Supply the passage separately.'),
  question_limit:words('问题超过 128 个字形。','The question exceeds 128 detected marks.'),
  empty:words('未检测到文字。','No printed marks detected.'),
  offline:words('本地连接已断开。请重新启动程序。','Local reader offline. Restart the app.')
}
function inspect(record,output){
  const row=$('trace')
  row.replaceChildren()
  const trace=record.trace.slice(0,-1)
  const choices=[]
  $('origins').hidden=!trace.length
  const h=words('原文','Passage')
  trace.forEach((one,i)=>{
    const [x,y,r,b]=one.rect
    const ch=make('button',row,'','unit'+(one.op==='draw'?' draw':''))
    choices.push(ch)
    ch.setAttribute('aria-label',words('第 '+(i+1)+' 个字形','Mark '+(i+1)))
    ch.setAttribute('aria-pressed','false')
    const cell=make('canvas',ch)
    cell.width=r-x
    cell.height=b-y
    cell.getContext('2d').drawImage(output,x,y,r-x,b-y,0,0,r-x,b-y)
    ch.onclick=()=>{
      choices.forEach(el=>el.setAttribute('aria-pressed',String(el===ch)))
      const which=words('第 '+(i+1)+' 个字形','Mark '+(i+1))
      const origin=one.field==='source'?h:words('问题','Question')
      const at=origin+words('第 '+(one.index+1)+' 字',' mark '+(one.index+1))
      const route=one.op==='draw'?words('从训练字形中绘制','Drawn from learned shapes'):
        (one.op==='continue'?words('接着读','Follow'):words('转到','Point to'))+' '+at
      const fraction=String(Math.round(one.p_draw_given_output*1000)/10)+'%'
      $('detail').textContent=which+' · '+route+' · '+words('该字形中绘制所占的概率份额 ','Drawing share of this mark ')+fraction
      for(const id of ['selection','asked']){
        const picture=$(id)
        const on=(id==='selection'?'source':'question')===one.field
        const box=picture.parentNode
        let mark=box.querySelector('svg')
        if(mark)mark.remove()
        if(!on)continue
        const add=()=>{
          if(ch.getAttribute('aria-pressed')!=='true'||!ch.isConnected) return
          const ns='http://www.w3.org/2000/svg'
          const overlay=document.createElementNS(ns,'svg')
          const w=picture.naturalWidth,height=picture.naturalHeight
          if(!w||!height)return
          overlay.setAttribute('viewBox','0 0 '+w+' '+height)
          const rim=document.createElementNS(ns,'rect')
          const [left,top,end,base]=one.box
          const props={x:left,y:top,width:end-left,height:base-top,rx:1}
          for(const [key,value] of Object.entries(props)) rim.setAttribute(key,value)
          overlay.append(rim)
          box.append(overlay)
          box.parentNode.scrollTop=Math.max(0,top*picture.clientWidth/w-80)
        }
        if(picture.complete)add()
        else picture.addEventListener('load',add,{once:true})
      }
    }
  })
  choices[0]?.click()
}
function show({report:r,files}){
  const written=r.task==='compose'
  $('timing').textContent=r.ms.toFixed(0)+' ms'
  if(r.status!=='complete'&&r.status!=='cap'){say(hint[r.status]||invalid);return}
  $('result').hidden=false
  $('waiting').hidden=true
  $('tag').textContent=(written?words('模型书写','Written'):r.task==='choose'?words('第 '+r.ordinal+' 项','Option '+r.ordinal):words('原文摘录','Extract'))+
    words('　·　'+(written?r.length:r.boxes.length)+' 个字形','  ·  '+(written?r.length:r.boxes.length)+' glyphs')+
    (written?'  ·  '+(r.stop==='eos'?words('自然结束','End symbol'):words('达到上限','Length limit')):'')
  $('identity').textContent=r.model.name+' / '+r.model.reader.slice(0,16)+' / '+r.hashes['answer.eqg'].slice(0,16)
  returned=files['answer.eqg']
  $('reuse').hidden=written&&!r.length
  document.querySelectorAll('.sourceview svg').forEach(s=>s.remove())
  const urls={}
  Object.entries(files).forEach(([key,base])=>{
    const url=blobURL(base,key.endsWith('.png')?'image/png':key.endsWith('.json')?'application/json':'application/octet-stream')
    urls[key]=url
    const text=key==='answer.png'?words('保存图片','Answer PNG'):
      key==='answer.eqg'?words('保存字形流','Glyphs · EQG'):key
    const link=make('a',$(key.startsWith('answer.')?'save':'sourcefiles'),text)
    link.href=url
    link.download=key
    link.dataset.file=key
  })
  $('selection').src=$('zoom').href=urls[written?'source-marked.png':'selection.png']
  if(written){
    $('askInk').hidden=false
    $('asked').src=urls['question-marked.png']
  }
  const img=$('answer')
  img.onload=()=>{
    img.width=img.naturalWidth*(img.naturalHeight<=64?2:1)
    if(written)inspect(r,img)
  }
  img.src=urls['answer.png']
  if(written&&r.stop==='cap')say(words('到达 96 字上限。回答未结束。','Stopped at the 96-mark limit. The reply is incomplete.'))
  else if(written&&!r.length)say(words('模型直接写了结束符。','The writer emitted the end symbol immediately.'))
  else if(r.decision?.tie)say(words('多个选项同分，按顺序取最先一项。','Tied choices. The earliest is shown.'))
  if(innerWidth<961) $('result').scrollIntoView({block:'nearest'})
}
async function read(){
  const req={passage:item('passage'),ask:item('ask'),compose:task==='compose'}
  if (!req.passage){say(words('请先输入原文。','Enter a passage first.'));return}
  if (task==='choose'){
    req.options=$('options').value.split(/\r?\n/).map(v=>v.trim()).filter(Boolean).map(value=>({kind:'text',value}))
    if((req.options.length<2 && (req.ask||req.passage.kind==='text'))||req.options.length>6){say(hint.overflow);return}
  }
  if(!req.ask && (req.options?.length || !['glyphs','image'].includes(req.passage.kind))){say(hint.no_question);return}
  resetResult()
  const now=stale
  $('go').disabled=true
  say(words('正在读取字形…','Reading the marks…'))
  try{
    const reply=await fetch('/read',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(req)})
    const result=await reply.json()
    if(now!==stale) return
    say('')
    if(reply.ok) show(result)
    else say(hint[result.error]||invalid)
  }catch(_){if(now===stale)say(hint.offline)}
  finally{$('go').disabled=false}
}
$('go').onclick=read
document.addEventListener('keydown',e=>{
  if((e.ctrlKey||e.metaKey)&&e.key==='Enter'&&!$('go').disabled){e.preventDefault();read()}
})
fetch('/model').then(r=>r.json()).then(spec=>{
  $('mode').textContent=(spec.coefficients/1e6).toFixed(1)+'M · '+words('本机阅读','On device')
  if(spec.research_only) {
    const note=document.createElement('p')
    note.className='warning'
    note.textContent=words('研究用途。模型可能给出原文没有支持的回答，请核对出处。','Research use. The model can write unsupported answers. Check the source.')
    document.querySelector('.intro').after(note)
  }
  $('go').disabled=false
}).catch(()=>say(hint.offline))
