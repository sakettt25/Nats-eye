import {density,tiles,order} from './letters.js';

const clamp=x=>Math.max(0,Math.min(1,x));
const nearest=Uint8Array.from({length:256},(_,i)=>{
  const target=clamp((i-12)/240)**1.2;
  return density.reduce((best,d,j)=>Math.abs(d-target)<Math.abs(density[best]-target)?j:best,0);
});

// Build a separable Lanczos-3 filter once for each dimension.
function weights(n,m){
  const step=n/m, sinc=x=>x===0?1:Math.sin(Math.PI*x)/(Math.PI*x);
  return Array.from({length:m},(_,i)=>{
    const mid=(i+.5)*step-.5, start=Math.max(0,Math.ceil(mid-3*step));
    const end=Math.min(n,Math.floor(mid+3*step)+1);
    const taps=Float32Array.from({length:end-start},(_,j)=>{
      const x=(start+j-mid)/step;
      return sinc(x)*sinc(x/3);
    });
    const sum=taps.reduce((a,b)=>a+b);
    return {start,taps:taps.map(a=>a/sum)};
  });
}
const horizontal=weights(800,144), vertical=weights(328,38);
function grid(image){
  const tmp=new Uint8ClampedArray(328*144), out=new Uint8Array(144*38);
  for(let x=0;x<144;x++){
    const {start,taps}=horizontal[x];
    for(let y=0;y<328;y++){
      let v=0;
      for(let j=0;j<taps.length;j++)v+=image[y*800+start+j]*taps[j];
      tmp[y*144+x]=v;
    }
  }
  for(let y=0;y<38;y++){
    const {start,taps}=vertical[y];
    for(let x=0;x<144;x++){
      let v=0;
      for(let j=0;j<taps.length;j++)v+=tmp[(start+j)*144+x]*taps[j];
      out[y*144+x]=nearest[Math.round(255*clamp(v/255))];
    }
  }
  return out;
}
function tone(ctx){
  const rgba=ctx.getImageData(0,0,800,328).data;
  const gray=new Uint8ClampedArray(800*328), hist=new Uint32Array(256);
  for(let i=0;i<gray.length;i++){
    gray[i]=.299*rgba[i*4]+.587*rgba[i*4+1]+.114*rgba[i*4+2];
    hist[gray[i]]++;
  }
  let lo=0,hi=255,left=gray.length*.01,right=left;
  while(left>=hist[lo])left-=hist[lo++];
  while(right>=hist[hi])right-=hist[hi--];
  if(hi>lo)for(let i=0;i<gray.length;i++)gray[i]=(gray[i]-lo)*255/(hi-lo);
  const surface=document.createElement('canvas');surface.width=800;surface.height=328;
  const blur=surface.getContext('2d');
  blur.filter='blur(5px)';blur.drawImage(ctx.canvas,0,0);
  const low=blur.getImageData(0,0,800,328).data;
  for(let i=0;i<gray.length;i++){
    const v=.299*low[4*i]+.587*low[4*i+1]+.114*low[4*i+2];
    const delta=gray[i]-255*clamp((v-lo)/Math.max(1,hi-lo));
    if(Math.abs(delta)>2)gray[i]+=.9*delta;
  }
  return gray;
}

// Shade the eyelid at full crop resolution before converting it to characters.
// Eyelid contours are in crop coordinates. Keep the two corners stationary.
function curve(points,x){
  let j=1;
  while(j<points.length-1 && points[j].x<x)j++;
  const a=points[j-1], b=points[j], p=points[Math.max(0,j-2)], q=points[Math.min(points.length-1,j+1)];
  const t=clamp((x-a.x)/Math.max(.01,b.x-a.x)),w=b.x-a.x;
  const m=w*(b.y-p.y)/Math.max(.01,b.x-p.x),n=w*(q.y-a.y)/Math.max(.01,q.x-a.x);
  return a.y+(b.y-a.y)*t*t*(3-2*t)+t*(1-t)*((1-t)*m-t*n);
}
export function fallback(center,half,sign,baseline){
  // Anchor-aware synthetic lids: default keeps the historical sample placement,
  // while callers can pin the arcs onto a detected iris line.
  const k=half/103,base=baseline??178;
  const line=lower=>Array.from({length:9},(_,i)=>{
    const u=i/4-1;
    return {x:center+half*u,y:base+sign*7*u*k+(1-u*u)*(lower?21*k:-53*k)};
  });
  return [line(false),line(true)];
}
function columns(eyes,base){
  const strips=[];
  for(let eye=0;eye<eyes.length;eye++){
    const [upper,lower]=eyes[eye];
    const a=upper[0].x,b=upper.at(-1).x,w=b-a;
    if(w<20)continue;
    for(let x=Math.max(0,Math.ceil(a));x<=Math.min(799,b);x++){
      const u=2*(x-a)/w-1, arch=Math.sqrt(Math.max(0,1-u*u));
      let top=curve(upper,x),bottom=curve(lower,x),gap=bottom-top;
      if(gap<1)continue;
      // Snap the contour rims toward the image's own dark lash boundaries:
      // bright skin above a sudden dark band marks the true upper rim, and
      // the mirror pattern marks the lower rim. Keeps the blink off the brow.
      if(base){
        const row=y=>base[800*Math.max(0,Math.min(327,Math.round(y)))+x];
        const snap=(y0,y1,score)=>{let best=null;
          for(let y=Math.max(0,Math.round(y0));y<=Math.min(327,Math.round(y1));y++){
            const s=score(y);if(!best||s>best.s)best={y,s};
          }return best?best.y:null};
        const t=snap(top-10,top+16,y=>row(y-3)-row(y+3));
        const b2=snap(bottom-16,bottom+10,y=>row(y+3)-row(y-3));
        if(t!=null&&b2!=null&&b2-t>1){top=t;bottom=b2;gap=b2-t}
      }
      const radius=Math.max(3,Math.min(11,w*.035));
      strips.push({x,top,bottom,gap,arch,radius,eye});
    }
  }
  return strips;
}
function closeLids(base,amount,strips){
  const frame=base.slice();
  for(const {x,top,bottom,gap,arch,radius:r,eye=0} of strips){
    // Per-eye amount lets one lid close alone for winks; scalars close both.
    const amt=Array.isArray(amount)?amount[Math.min(eye,amount.length-1)]:amount;
    // The lower lid rises slightly. Both meet along a single lash line.
    const meet=.80+.16*arch*arch;
    const edge=top+gap*meet*amt, lower=bottom-gap*(1-meet)*amt;
    const opacity=clamp(arch*2.8)*clamp(amt*4);
    const read=y=>base[800*Math.max(0,Math.min(327,Math.round(y)))+x];
    let skin=0;
    for(const shift of [-2,-1,0,1,2]){
      const col=Math.max(0,Math.min(799,Math.round(x+shift*r*.65)));
      for(const depth of [3,4,5])skin+=base[800*Math.max(0,Math.min(327,Math.round(top-depth*r)))+col]/15;
    }
    const above=top-5*r;
    for(let y=Math.max(0,Math.floor(above));y<=Math.min(327,bottom+2*r);y++){
      const i=y*800+x;
      let value=base[i];
      if(y<edge){
        // Extend the existing eyelid texture over the iris, without moving the pupil.
        const t=clamp((y-above)/(edge-above));
        const texture=read(above+t*2.6*r);
        const shade=(.22*texture+.78*skin)*(.95+.13*Math.sin(Math.PI*t)-.11*t);
        value+=(shade-value)*opacity*clamp(t*2.4)*clamp(.5+amt);
      }else if(y>=lower){
        const under=read(bottom+1.6*r+(y-lower)*.45);
        value+=(under-value)*opacity*clamp((bottom+2*r-y)/(2*r));
      }
      const d=(y-edge)/r;
      const lash=Math.exp(-d*d*.77)*opacity;
      frame[i]=value*(1-.95*lash);
    }
  }
  return frame;
}
// Gesture schedule at 30 fps, eye mask 1 = left lid, 2 = right, 3 = both.
// Closure accelerates in (u^2) and reopening decelerates out ((1-u)^2), so
// lids settle onto the lash line instead of snapping symmetrically.
const EVENTS=[
  {s:141,d:4,h:1,u:9,a:1,e:3},    // main easy blink
  {s:207,d:3,h:0,u:6,a:.55,e:3},  // quick flutter, first half...
  {s:214,d:3,h:0,u:6,a:.6,e:3},   // ...of a natural double blink
  {s:262,d:7,h:3,u:14,a:.9,e:3},  // slow dreamy blink
  {s:322,d:5,h:4,u:9,a:1,e:2},    // playful wink, right eye only
  {s:348,d:3,h:1,u:7,a:.45,e:3}   // soft small blink to close the reel
];
function blink(n){
  const amt=[0,0];
  for(const ev of EVENTS){
    const dt=n-ev.s;
    if(dt<0||dt>ev.d+ev.h+ev.u)continue;
    let v;
    if(dt<ev.d){const q=dt/ev.d;v=q*q}
    else if(dt<ev.d+ev.h)v=1;
    else{const q=(dt-ev.d-ev.h)/ev.u;v=(1-q)*(1-q)}
    const a=ev.a*v;
    if(ev.e&1)amt[0]=Math.max(amt[0],a);
    if(ev.e&2)amt[1]=Math.max(amt[1],a);
  }
  return amt;
}
const bitmap=new Uint8Array(1296*532),small=new Float32Array(648*272);
function raster(cells,limit){
  for(let i=0;i<cells.length;i++){
    const offset=order[i]<limit?cells[i]*126:0;
    let pos=(i%144)*9+(i/144|0)*14*1296;
    for(let j=0;j<126;j+=9,pos+=1296)
      for(let k=0;k<9;k++)bitmap[pos+k]=tiles[offset+j+k];
  }
  // 2x horizontal averaging, area resampling from 532 to 272 rows.
  for(let y=0;y<272;y++){
    const a=y*532/272,b=(y+1)*532/272;
    small.fill(0,y*648,(y+1)*648);
    for(let j=Math.floor(a);j<b;j++){
      const w=(Math.min(j+1,b)-Math.max(j,a))*136/532;
      for(let x=0,i=j*1296;x<648;x++,i+=2)small[y*648+x]+=(bitmap[i]+bitmap[i+1])*w;
    }
  }
}
const panel=document.createElement('canvas');panel.width=720;panel.height=440;
const brush=panel.getContext('2d'),image=brush.createImageData(720,440);
const raw=new Float32Array(720*440),soft=raw.slice();
// Invert the four-corner homography to sample the panel without triangle seams.
function project(ctx,[[x0,y0],[x1,y1],[x2,y2],[x3,y3]]){
  const dx=x0-x1+x2-x3,dy=y0-y1+y2-y3;
  const det=(x1-x2)*(y3-y2)-(x3-x2)*(y1-y2);
  const g=(dx*(y3-y2)-dy*(x3-x2))/det,h=((x1-x2)*dy-(y1-y2)*dx)/det;
  const a=(x1-x0)*(1+g),b=(x3-x0)*(1+h),d=(y1-y0)*(1+g),e=(y3-y0)*(1+h);
  const data=image.data;data.fill(0);raw.fill(0);soft.fill(0);
  const start=Math.floor(Math.min(x0,x3)),end=Math.ceil(Math.max(x1,x2));
  for(let y=Math.floor(Math.min(y0,y1));y<=Math.ceil(Math.max(y2,y3));y++){
    const Y=y-y0;
    for(let x=start;x<=end;x++){
      const X=x-x0,inv=1/(a*e-b*d+(d*h-e*g)*X+(b*g-a*h)*Y);
      const u=648*(X*e-Y*b)*inv,v=272*(a*Y-d*X)*inv;
      if(u<0||u>=648||v<0||v>=272)continue;
      const i=y*720+x,j=(v|0)*648+(u|0),fx=u%1,fy=v%1;
      const next=Math.min(j+648,small.length-1),r=u>=647?0:1;
      raw[i]=(1-fy)*(small[j]*(1-fx)+small[j+r]*fx)+fy*(small[next]*(1-fx)+small[Math.min(next+r,small.length-1)]*fx);
      data[4*i+3]=255;
    }
  }
  const w=.132;
  for(let i=1;i<raw.length-1;i++)soft[i]=raw[i]*(1-2*w)+w*(raw[i-1]+raw[i+1]);
  for(let i=720;i<soft.length-720;i++){
    if(!data[4*i+3])continue;
    const p=soft[i]*(1-2*w)+w*(soft[i-720]+soft[i+720]);
    data[4*i]=10+.98*p;data[4*i+1]=6+.91*p;data[4*i+2]=14+.81*p;
  }
  brush.putImageData(image,0,0);ctx.drawImage(panel,0,430);
}
export function portrait(crop,eyes){
  const base=tone(crop);
  const strips=columns(eyes || [fallback(192,103,1),fallback(608,103,-1)],base);
  const frames=new Map([['0:0',grid(base)]]);
  let last='';
  return (ctx,n,corners)=>{
    const t=n/30;
    const [l,r]=blink(n),kl=Math.round(100*l),kr=Math.round(100*r),key=kl+':'+kr;
    if(!frames.has(key))frames.set(key,grid(closeLids(base,[kl/100,kr/100],strips)));
    if(t<4||last!==key)raster(frames.get(key),(t+.12)*64);
    last=t<4?'':key;
    project(ctx,corners);
  };
}
