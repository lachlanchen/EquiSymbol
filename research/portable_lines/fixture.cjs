// Cross-engine checks with two independently specified development texts.
const fs=require("node:fs");
const root=process.argv[2];
const read=k=>fs.readFileSync(root+"/"+k);
const spec=JSON.parse(read("model.json"));
const cases=JSON.parse(read("fixtures.json"));
const kernel=readerKernels(read("module.wasm"),spec,read("weights"));
const frames=paperScanner(kernel,spec);
const diff=(x,y)=>x.length===y.length ? x.reduce((t,v,i)=>t+Number(v!==y[i]),0):Infinity;
const delta=(x,y)=>x.reduce((t,v,i)=>Math.max(t,Math.abs(v-y[i])),0);
const start=performance.now();
const logs=[];
for(let item of cases){
    const check=[];
    const printed=item.images.map(im=>{
        im.data=Buffer.from(im.rgba,'base64');
        const p=frames.plane(im),rs=frames.rows(p);
        if(JSON.stringify(im.boxes)!==JSON.stringify(rs))throw Error("Row boxes differ");
        for(const [i,r] of rs.entries()){
            const [b,v]=im.lines[i];
            const original=Buffer.from(b,'base64');
            const plane=frames.resize(p,r).buffer;
            const path=kernel.photograph(plane);
            check.push([diff(plane,original),delta(plane,original),diff(v,path)]);
        }
        return frames.read(im,4096).keys;
    });
    const result={check};
    for(const k of ["typed","printed"]){
        const [p,q]=k==="printed"?printed:item.text.map(x=>kernel.entered(x,4096));
        const a=kernel.question(p,q);
        let ref=item[k];
        const input=Buffer.from(ref.geometry,"hex"),f=new Float32Array(input.buffer,input.byteOffset,input.length/4);
        const c=kernel.view(Float32Array,4,(p.length+q.length)*24);
        const g=Array.from(c).filter((_,i)=>i%24<18);
        const eq=x=>a[x]===ref[x];
        result[k]={geometry:g.length===f.length?diff(g,f):-1,position:eq("left")&&eq("right")&&eq("bank"),text:kernel.text(a.answer),expected:ref.text,probability:a.posterior,reference:ref.posterior};
    }
    logs.push(result);
}
console.log(JSON.stringify({records:logs,ms:performance.now()-start}));
