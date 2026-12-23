import * as M from './video.mjs';
const $=s=>document.querySelector(s), el=Object.fromEntries([...document.querySelectorAll('[id]')].map(e=>[e.id,e]));
const {screen,crop,pick,file,make,zoom,tilt,play,reset,error,save}=el;
const ctx=screen.getContext('2d'), c=crop.getContext('2d',{willReadFrequently:true});
const path=await fetch('path.json').then(r=>r.json());
const still=new Image(), movie=document.createElement('video');
still.src='still.jpg'; movie.playsInline=true; movie.src='scene.mp4';movie.loop=true;
import {portrait} from './render.js';
let lids,photo,scale,x,y,drag,paused=true,drawEyes;
function sample(){
  // Use the same brightness mapping and animation as a visitor's portrait.
  c.imageSmoothingQuality='high';
  c.drawImage(el.example,40,68,1880,734,0,0,800,328);
  read();
}
function read(){
  const matrix=c.getTransform();
  const mapped=lids?.map(eye=>eye.map(line=>line.map(p=>matrix.transformPoint(p)).sort((a,b)=>a.x-b.x)));
  drawEyes=portrait(c,mapped);
  if(paused)paint(still,300);
}
function paint(source,n){
  ctx.drawImage(source,0,0,720,1280);
  if(drawEyes) drawEyes(ctx,n,path[n]);
}
await Promise.all([still.decode(),el.example.decode()]);sample();
let animation;
function tick(){
  if(paused)return;
  paint(movie,Math.min(359,Math.floor(movie.currentTime*30)));animation=requestAnimationFrame(tick);
}
let blinkPreview;
function stop(){cancelAnimationFrame(blinkPreview);cancelAnimationFrame(animation);paused=true;movie.pause();play.textContent='▶ Play preview';paint(still,300)}
play.onclick=async()=>{
  if(!paused)return stop();
  cancelAnimationFrame(blinkPreview);await movie.play();paused=false;play.textContent='Ⅱ Pause';tick();
};
function redraw(){
  cancelAnimationFrame(blinkPreview);
  const z=scale*Number(zoom.value);
  c.setTransform(1,0,0,1,0,0);c.fillStyle='black';c.fillRect(0,0,800,328);
  c.translate(400,164);c.rotate(tilt.value*Math.PI/180);c.scale(z,z);
  c.imageSmoothingQuality="high";c.translate(-x,-y);
  if(photo) c.drawImage(photo,0,0);
  read();
}
el.blink.onclick=()=>{
  stop();
  const start=performance.now();
  function preview(now){
    const n=Math.min(210,162+Math.floor((now-start)*.03));
    ctx.drawImage(still,0,0,720,1280);
    drawEyes(ctx,n,path[300]);
    if(n<210)blinkPreview=requestAnimationFrame(preview);
  }
  blinkPreview=requestAnimationFrame(preview);
};
zoom.oninput=tilt.oninput=redraw;
crop.onpointerdown=e=>{crop.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY,x,y]};
crop.onpointerup=crop.onpointercancel=()=>drag=null;
crop.onpointermove=e=>{
  if(!drag)return;
  const k=800/crop.clientWidth/scale/zoom.value,dx=(e.clientX-drag[0])*k,dy=(e.clientY-drag[1])*k,a=tilt.value*Math.PI/180;
  x=drag[2]-dx*Math.cos(a)-dy*Math.sin(a);y=drag[3]+dx*Math.sin(a)-dy*Math.cos(a);redraw();
};
pick.onclick=()=>file.click();
file.onchange=async()=>{
  if(!file.files.length)return;
  stop();pick.disabled=true;error.textContent='Opening photo…';
  try{
    photo=await createImageBitmap(file.files[0]);
    const w=photo.width,h=photo.height;
    x=w/2;y=h*.42;scale=Math.max(800/w,328/h);zoom.value=2;tilt.value=0;
    try{
      error.textContent='Locating pupils…';
      const {FaceLandmarker}=await import('./vision.mjs');
      const detector=await FaceLandmarker.createFromOptions({
        wasmLoaderPath:'./vision_wasm_internal.js',wasmBinaryPath:'./vision_wasm_internal.wasm'
      },{baseOptions:{modelAssetPath:'./face.task'},numFaces:4,minFaceDetectionConfidence:.36});
      const mini=document.createElement('canvas');mini.width=Math.min(960,w);mini.height=Math.round(h*mini.width/w);
      mini.getContext('2d').drawImage(photo,0,0,mini.width,mini.height);
      const faces=[];
      // Search overlapping tiles as well as the whole frame for smaller faces.
      function detect(left,top,width,height){
        mini.getContext('2d').drawImage(photo,left,top,width,height,0,0,mini.width,mini.height);
        for(const f of detector.detect(mini).faceLandmarks){
          const [a,b]=[f[468],f[473]].sort((p,q)=>p.x-q.x);
          const dx=(b.x-a.x)*width,dy=(b.y-a.y)*height;
          const cx=left+(a.x+b.x)*width/2,cy=top+(a.y+b.y)*height/2;
          const gap=Math.hypot(dx,dy);
          if(gap<8 || faces.some(t=>Math.hypot(t.cx-cx,t.cy-cy)<gap*.6))continue;
          const point=i=>({x:left+f[i].x*width,y:top+f[i].y*height});
          const contours=[
            [[33,246,161,160,159,158,157,173,133],[33,7,163,144,145,153,154,155,133]],
            [[362,398,384,385,386,387,388,466,263],[362,382,381,380,374,373,390,249,263]]
          ].map(eye=>eye.map(line=>line.map(point)));
          faces.push({cx,cy,gap,dx,dy,contours});
        }
      }
      try{
        detect(0,0,w,h);
        if(!faces.length || faces.every(t=>t.gap<.09*w)){
          for(const a of [0,.45])for(const b of [0,.45])detect(a*w,b*h,.55*w,.55*h);
          detect(.25*w,.25*h,.5*w,.5*h);
        }
      }finally{detector.close()}
      faces.sort((a,b)=>b.gap-a.gap);
      let index=0;
      function align(){
        const face=faces[index];lids=face.contours;
        x=face.cx;y=face.cy;
        zoom.max=Math.max(30,Math.ceil(500/face.gap/scale));
        zoom.value=416/face.gap/scale;
        tilt.value=-Math.atan2(face.dy,face.dx)*180/Math.PI;
        el.face.textContent='Switch face · '+(index+1)+' / '+faces.length;
      }
      if(faces.length)align();
      el.face.hidden=faces.length<2;
      el.face.onclick=()=>{index=(index+1)%faces.length;align();redraw()};
    }catch(e){
      console.warn('Face detection unavailable:', e);
      error.textContent='Auto-framing unavailable — position the pupils manually.';
    }
    redraw();el.home.hidden=true;el.edit.hidden=reset.hidden=false;
  }catch{error.textContent='Could not open this picture. Try a JPG or PNG.'}
  finally{pick.disabled=false;file.value=''}
};
reset.onclick=()=>location.reload();
make.onclick=async()=>{
  el.blink.disabled=el.face.disabled=true;stop();error.textContent='';make.disabled=play.disabled=zoom.disabled=tilt.disabled=true;crop.style.pointerEvents='none';
  make.textContent='Preparing…';
  let input;
  try{
    input=new M.Input({source:new M.BlobSource(await fetch('scene.mp4').then(r=>r.blob())),formats:[M.MP4]});
    const track=await input.getPrimaryVideoTrack(),audio=await input.getPrimaryAudioTrack();
    const sink=new M.CanvasSink(track,{poolSize:2});
    const out=new M.Output({format:new M.Mp4OutputFormat(),target:new M.BufferTarget()});
    const vid=new M.CanvasSource(screen,{codec:'avc',bitrate:6800000});
    const sound=new M.EncodedAudioPacketSource(await audio.getCodec());
    out.addVideoTrack(vid,{frameRate:30});out.addAudioTrack(sound);await out.start();
    const meta={decoderConfig:await audio.getDecoderConfig()};
    for await(const packet of new M.EncodedPacketSink(audio).packets())await sound.add(packet,meta);
    sound.close();
    let n=0;
    for await(const {canvas} of sink.canvases()){
      paint(canvas,n);await vid.add(n/30,1/30);n++;
      if(n%6===0)make.textContent='Creating… '+Math.floor(n/3.6)+'%';
    }
    if(n<358)throw Error('Incomplete clip');
    await out.finalize();
    const video=$('video');video.src=save.href=URL.createObjectURL(new Blob([out.target.buffer],{type:'video/mp4'}));
    screen.hidden=play.hidden=el.edit.hidden=true;el.done.hidden=video.hidden=false;
    video.currentTime=5;
  }catch(e){
    console.error(e);error.textContent='Export failed. A recent desktop Chrome or Edge with hardware video acceleration usually resolves it.';
    el.blink.disabled=el.face.disabled=make.disabled=play.disabled=zoom.disabled=tilt.disabled=false;crop.style.pointerEvents='auto';make.textContent='Try again';
  }finally{input?.dispose()}
};
