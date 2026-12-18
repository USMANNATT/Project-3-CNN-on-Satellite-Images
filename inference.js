// Folded batch normalization, NCHW layout and zero padding from EuroSATCNN.
let parameters;
async function loadModel(progress) {
  if (parameters) return;
  const local = new URL('app/static/tuned.bin',document.baseURI);
  const backup = 'https://raw.githubusercontent.com/USMANNATT/Project-3-CNN-on-Satellite-Images/706eb28ebdf373651fa8ddb7e03e8f7f543104ae/static/tuned.bin';
  try {
    await downloadModel(local,progress);
  } catch {
    await downloadModel(backup,progress);
  }
}
async function downloadModel(url,progress) {
  const response = await fetch(url, {
    signal: AbortSignal.timeout(240000)
  });
  if (!response.ok || response.headers.get('content-type')?.includes('text/html')) throw Error('Model unavailable');
  const reader=response.body.getReader(), bytes=new Uint8Array(9547944);
  let offset=0;
  while(true){
    const {done,value}=await reader.read();
    if(done) break;
    bytes.set(value,offset);
    offset+=value.length;
    progress(Math.floor(100*offset/bytes.length));
  }
  if (offset!==bytes.length) throw Error('Incomplete model');
  const hash=await crypto.subtle.digest('SHA-256',bytes);
  const hex=Array.from(new Uint8Array(hash),v=>v.toString(16).padStart(2,'0')).join('');
  if(hex!=='2201fa90099d75b4a62837333c9d89e598420087b5bd551fba056e16648f1bdc')
    throw Error('Unexpected model');
  parameters=new Float32Array(bytes.buffer);
}
function infer(pixels) {
  let offset=0;
  function read(n){offset+=n;return parameters.subarray(offset-n,offset)}
  let x=new Float32Array(3*4096),size=64,channels=3;
  for(let c=0;c<3;c++) for(let i=0;i<4096;i++)
    x[c*4096+i]=(pixels[4*i+c]/255-[.3439,.3800,.4076][c])/[.2024,.1367,.1154][c];
  function conv(count) {
    const weights=read(count*channels*9),bias=read(count),stride=size+2,plane=stride*stride;
    const pad=new Float32Array(channels*plane);
    for(let c=0;c<channels;c++)for(let y=0;y<size;y++){
      const start=(c*size+y)*size;
      pad.set(x.subarray(start,start+size),c*plane+(y+1)*stride+1);
    }
    const out=new Float32Array(count*size*size);
    for(let k=0;k<count;k++) {
      const base=k*size*size;
      out.fill(bias[k],base,base+size*size);
      for(let c=0;c<channels;c++){
        const j=(k*channels+c)*9;
        let dest=base;
        for(let y=0;y<size;y++){
          let p=c*plane+y*stride;
          for(let i=0;i<size;i++,p++){
            let sum=0;
            for(let r=0;r<3;r++){
              const q=p+r*stride,w=j+r*3;
              sum+=pad[q]*weights[w]+pad[q+1]*weights[w+1]+pad[q+2]*weights[w+2];
            }
            out[dest++]+=sum;
          }
        }
      }
    }
    for(let i=0;i<out.length;i++)out[i]=Math.max(0,out[i]);
    x=out;channels=count;
  }
  for(const width of [32,64,128]){
    conv(width);conv(width);
    const pooled=new Float32Array(x.length/4);
    let j=0;
    for(let y=0;y<channels*size;y+=2)for(let i=0;i<size;i+=2){
      const a=y*size+i;
      pooled[j++]=Math.max(x[a],x[a+1],x[a+size],x[a+size+1]);
    }
    x=pooled;size/=2;
  }
  for(const n of [256,10]){
    const w=read(n*x.length),b=read(n);
    x=b.map((v,i)=>{
      for(let j=0;j<x.length;j++)v+=w[i*x.length+j]*x[j];
      return n===256?Math.max(0,v):v;
    });
  }
  if(offset!==parameters.length||!x.every(Number.isFinite))throw Error('Invalid weights');
  const max=Math.max(...x), exp=Array.from(x,v=>Math.exp(v-max)), total=exp.reduce((a,b)=>a+b);
  return exp.map(v=>v/total);
}
