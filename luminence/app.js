import * as M from './video.mjs';
const $=s=>document.querySelector(s), el=Object.fromEntries([...document.querySelectorAll('[id]')].map(e=>[e.id,e]));
const {screen,crop,pick,file,make,zoom,tilt,play,reset,error,save}=el;
const ctx=screen.getContext('2d'), c=crop.getContext('2d',{willReadFrequently:true});
const path=await fetch('path.json').then(r=>r.json());
// Sample crop window and anchors measured from eyes.png's actual pupil
// positions (pupils land near crop (203,197) and (642,180)); the previous
// constants assumed a 1880px-wide window that overran the 1866px image.
const SHOT={left:80,top:171,width:1786,height:672};
const GUIDE_LIDS=[fallback(192,103,1,164),fallback(608,103,-1,164)];
const SAMPLE_LIDS=[fallback(203,109,1,197),fallback(642,109,-1,180)];
const still=new Image(), movie=document.createElement('video');
still.src='still.jpg'; movie.playsInline=true; movie.src='scene.mp4';movie.loop=true;
import {portrait,fallback} from './render.js';
let lids=null,photo,scale,x,y,drag,paused=true,drawEyes;
function sample(){
  // Use the same brightness mapping and animation as a visitor's portrait.
  c.imageSmoothingQuality='high';
  c.drawImage(el.example,SHOT.left,SHOT.top,SHOT.width,SHOT.height,0,0,800,328);
  read();
}
function read(){
  const matrix=c.getTransform();
  // Photo-space contours ride the crop transform. Without contours, anchor
  // synthetic lids where the pupils actually are: the guide circles for a
  // hand-framed visitor photo, the measured sample positions for eyes.png.
  const mapped=Array.isArray(lids)
    ?lids.map(eye=>eye.map(line=>line.map(p=>matrix.transformPoint(p)).sort((a,b)=>a.x-b.x)))
    :(lids==='sample'?SAMPLE_LIDS:GUIDE_LIDS);
  drawEyes=portrait(c,mapped);
  if(paused)paint(still,300);
}
function paint(source,n){
  ctx.drawImage(source,0,0,720,1280);
  if(drawEyes) drawEyes(ctx,n,path[n]);
}
await Promise.all([still.decode(),el.example.decode()]);sample();calibrate();

// Detect the sample portrait's own lash lines so the landing-screen blink is
// driven by real contours from eyes.png instead of fixed synthetic arcs.
async function calibrate(){
  lids='sample';read();
  try{
    const shot=await createImageBitmap(el.example);
    const face=(await findFaces(shot))[0];
    if(face?.eyes?.length){
      const kx=800/SHOT.width,ky=328/SHOT.height;
      lids=face.eyes.map(e=>e.contour.map(line=>line.map(p=>({x:(p.x-SHOT.left)*kx,y:(p.y-SHOT.top)*ky}))));
      read();
    }
  }catch(e){console.warn('Sample calibration skipped:',e)}
}

// Shared MediaPipe landmark search with per-eye geometric validation. An eye
// is accepted only when its lash contour sits below the brow ring and wraps
// the iris; anything else is dropped rather than allowed to shade the brow.
async function findFaces(photo){
  const w=photo.width,h=photo.height;
  const {FaceLandmarker}=await import('./vision.mjs');
  const detector=await FaceLandmarker.createFromOptions({
    wasmLoaderPath:'./vision_wasm_internal.js',wasmBinaryPath:'./vision_wasm_internal.wasm'
  },{baseOptions:{modelAssetPath:'./face.task'},numFaces:4,minFaceDetectionConfidence:.36});
  const mini=document.createElement('canvas');mini.width=Math.min(960,w);mini.height=Math.round(h*mini.width/w);
  const faces=[];
  const SPECS=[
    {inner:33,outer:133,upper:[33,246,161,160,159,158,157,173,133],lower:[33,7,163,144,145,153,154,155,133],iris:[469,470,471,472],brow:[70,63,105,66,107]},
    {inner:362,outer:263,upper:[362,398,384,385,386,387,388,466,263],lower:[362,382,381,380,374,373,390,249,263],iris:[474,475,476,477],brow:[300,293,334,296,336]}
  ];
  function eyeOf(pt,spec){
    const ew=Math.hypot(pt(spec.outer).x-pt(spec.inner).x,pt(spec.outer).y-pt(spec.inner).y);
    if(ew<4)return null;
    const iris={x:0,y:0};
    for(const i of spec.iris){const p=pt(i);iris.x+=p.x;iris.y+=p.y}
    iris.x/=spec.iris.length;iris.y/=spec.iris.length;
    const mid=ids=>ids.reduce((s,i)=>s+pt(i).y,0)/ids.length;
    const upperY=mid(spec.upper.slice(1,-1)),lowerY=mid(spec.lower.slice(1,-1)),browY=mid(spec.brow);
    if(!(upperY>browY+.08*ew))return null;   // lash line must clear the brow
    if(!(upperY<iris.y+.35*ew))return null;  // and cup the iris from above
    if(!(lowerY>iris.y-.1*ew))return null;    // lower rim below the iris
    if(!(lowerY>upperY))return null;
    const line=ids=>ids.map(pt).sort((p,q)=>p.x-q.x);
    return {contour:[line(spec.upper),line(spec.lower)]};
  }
  // Search overlapping tiles as well as the whole frame for smaller faces.
  function detect(left,top,width,height){
    mini.getContext('2d').drawImage(photo,left,top,width,height,0,0,mini.width,mini.height);
    for(const f of detector.detect(mini).faceLandmarks){
      const pt=i=>({x:left+f[i].x*width,y:top+f[i].y*height});
      const eyes=[];
      for(const spec of SPECS){const e=eyeOf(pt,spec);if(e)eyes.push(e)}
      const [p,q]=[pt(468),pt(473)];
      const dx=q.x-p.x,dy=q.y-p.y,gap=Math.hypot(dx,dy),cx=(p.x+q.x)/2,cy=(p.y+q.y)/2;
      if(gap<8 || faces.some(t=>Math.hypot(t.cx-cx,t.cy-cy)<gap*.6))continue;
      // Iris-anchored synthetic lids keep blinks on the eye line whenever the
      // mesh failed validation for both eyes of an otherwise usable face.
      const anchors=eyes.length?null:[
        fallback(cx-gap/2,Math.max(60,gap*.25),1,cy),
        fallback(cx+gap/2,Math.max(60,gap*.25),-1,cy)
      ];
      faces.push({cx,cy,gap,dx,dy,eyes,anchors});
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
  return faces;
}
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
      const faces=await findFaces(photo);
      let index=0;
      function align(){
        const face=faces[index];
        lids=face.eyes.length?face.eyes.map(e=>e.contour):face.anchors;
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
