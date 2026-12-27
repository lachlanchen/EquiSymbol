'use strict';
const $ = id => document.getElementById(id)
const en = new URLSearchParams(location.search).get('lang') === 'en'
const words = (cn, english) => en ? english : cn
if (en) {
  document.documentElement.lang = 'en'
  document.title = 'Leaf · EquiSymbol'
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
  $('answer').removeAttribute('src')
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
create('ask',words('问题','Question'),words('答案可在原文中找到。整页含题时请留空。','Ask about the passage. Leave blank for a complete form.'),2)
$('options').oninput=resetResult
$('fixed').oninput=resetResult
$('alternatives').addEventListener('toggle',()=>{ if ($('options').value.trim()) resetResult() })
const clear=()=>{
  displayFile('passage',null)
  displayFile('ask',null)
  $('options').value=''
  $('alternatives').open=false
  $('fixed').checked=false
  $('passage').focus()
}
$('clear').onclick=clear
$('sample').onclick=()=>{
  clear()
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
function show({report:r,files}){
  $('timing').textContent=r.ms.toFixed(0)+' ms'
  if(r.status!=='complete'){say(hint[r.status]||invalid);return}
  $('result').hidden=false
  $('waiting').hidden=true
  $('tag').textContent=(r.task==='choose'?words('第 '+r.ordinal+' 项','Option '+r.ordinal):words('原文摘录','Extract'))+
    words('　·　'+r.boxes.length+' 个字形','  ·  '+r.boxes.length+' glyphs')
  $('identity').textContent=r.model.name+' / '+r.model.reader.slice(0,16)+' / '+r.hashes['answer.eqg'].slice(0,16)
  returned=files['answer.eqg']
  Object.entries(files).forEach(([key,base])=>{
    const url=blobURL(base,key.endsWith('.png')?'image/png':key.endsWith('.json')?'application/json':'application/octet-stream')
    if(key==='selection.png'){ $('selection').src=url; $('zoom').href=url }
    if(key==='answer.png'){
      const img=$('answer')
      img.onload=()=>{img.width=img.naturalWidth*(img.naturalHeight<=64?2:1)}
      img.src=url
    }
    const text=key==='answer.png'?words('保存图片','Answer PNG'):
      key==='answer.eqg'?words('保存字形流','Glyphs · EQG'):key
    const link=make('a',$(key.startsWith('answer.')?'save':'sourcefiles'),text)
    link.href=url
    link.download=key
    link.dataset.file=key
  })
  if(r.decision.tie) say(words('多个选项同分，按顺序取最先一项。','Tied choices. The earliest is shown.'))
  else if (r.task==='choose' && !r.sheet && !r.packed)
    say(words('整页字形未能无损恢复。请核实高亮区域。','Some page ink could not be reconstructed. Check the highlight.'))
  if(innerWidth<961) $('result').scrollIntoView({block:'nearest'})
}
async function read(){
  const req={passage:item('passage'),ask:item('ask'),fixed:$('fixed').checked}
  if (!req.passage){say(words('请先输入原文。','Enter a passage first.'));return}
  if ($('alternatives').open){
    req.options=$('options').value.split(/\r?\n/).map(v=>v.trim()).filter(Boolean).map(value=>({kind:'text',value}))
    if(req.options.length===1||req.options.length>6){say(hint.overflow);return}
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
  if(!spec.qualified) {
    const note=document.createElement('p')
    note.className='warning'
    note.textContent=words('实验版本。未通过全部测试。请核实答案。','Research model. Some evaluation criteria were missed. Check each answer.')
    document.querySelector('.intro').after(note)
  }
  $('go').disabled=false
}).catch(()=>say(hint.offline))
