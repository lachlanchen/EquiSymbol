// Reproduce Pillow's 8-bit, two-pass Lanczos filter before projecting 16 × 16 patches.
function roundEven(x) {
  const i=Math.floor(x);
  return x-i===.5 ? i+i%2 : Math.round(x);
}
function lanczos(x) {
  if (x===0) return 1;
  if (Math.abs(x)>=3) return 0;
  const v=Math.PI*x;
  return Math.sin(v)*Math.sin(v/3)/(v*(v/3));
}
function filter(size, output) {
  const scale=size/output, support=Math.max(1,scale), unit=2**22;
  return Array.from({length:output},(_,d)=>{
    const center=(d+.5)*scale;
    const lo=Math.max(0,Math.trunc(center-3*support+.5));
    const hi=Math.min(size,Math.trunc(center+3*support+.5));
    const taps=Array.from({length:hi-lo},(_,i)=>lanczos((lo+i-center+.5)/support));
    const total=taps.reduce((a,b)=>a+b,0);
    return {lo, coeff:taps.map(n=>Math.trunc(unit*n/total+(n<0?-.5:.5)))};
  });
}
function value(array,base,stride,taps) {
  let sum=2**21;
  for (let i=0;i<taps.coeff.length;i++) sum+=array[base+(i+taps.lo)*stride]*taps.coeff[i];
  return Math.max(0, Math.min(255,Math.floor(sum/2**22)));
}
export function prepareGrayscale(gray,w,h) {
  if (w<1 || h<1 || gray.length!==w*h) throw Error("Invalid image dimensions");
  const dw=w/h>384/160?384:roundEven(w/h*160);
  const dh=w/h<384/160?160:roundEven(h/w*384);
  if (!dw||!dh) throw Error("The aspect ratio is too extreme to resolve on the native canvas");
  let horizontal=gray;
  if (w!==dw) {
    const xs=filter(w,dw);
    horizontal=new Uint8Array(dw*h);
    for (let y=0;y<h;y++) for (let x=0;x<dw;x++)
      horizontal[y*dw+x]=value(gray,y*w,1,xs[x]);
  }
  const ys=h===dh?null:filter(h,dh), ink=new Uint8Array(384*160);
  const left=Math.floor((384-dw)/2),top=Math.floor((160-dh)/2);
  for (let y=0;y<dh;y++) for (let x=0;x<dw;x++) {
    const v=ys?value(horizontal,x,dw,ys[y]):horizontal[y*dw+x];
    ink[(y+top)*384+x+left]=255-v;
  }
  return ink;
}
export async function fromFile(file) {
  const bitmap=await createImageBitmap(file,{imageOrientation:"from-image"});
  try {
    if (bitmap.width*bitmap.height>24e6) throw Error("Use a photo with at most 24 megapixels");
    const canvas=new OffscreenCanvas(bitmap.width,bitmap.height);
    const ctx=canvas.getContext("2d",{willReadFrequently:true});
    ctx.drawImage(bitmap,0,0);
    const {data}=ctx.getImageData(0,0,bitmap.width,bitmap.height);
    const gray=new Uint8Array(bitmap.width*bitmap.height);
    for (let i=0;i<gray.length;i++) {
      const j=i*4;
      gray[i]=(19595*data[j]+38470*data[j+1]+7471*data[j+2]+32768)>>16;
    }
    return prepareGrayscale(gray,bitmap.width,bitmap.height);
  } finally { bitmap.close(); }
}
