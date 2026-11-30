(function(root,factory){const api=factory();if(typeof module==='object'&&module.exports)module.exports=api;else root.Meshb=api;})(globalThis,function(){
  'use strict';
  function features(p){return p.layout.holes.flatMap(c=>[c.cx,c.cy,c.r]).concat([p.layout.load_angle,Math.abs(p.tilt)]);}
  function validate(p){
    if(!p||!p.layout||p.layout.holes?.length!==2||p.layout.notches?.length)throw Error('2個の円形貫通穴だけに対応しています。');
    if(!features(p).every(Number.isFinite))throw Error('入力はすべて有限の数値にしてください。');
    for(const c of p.layout.holes)if(c.r<=0||c.cx-c.r<=0||c.cx+c.r>=2||c.cy-c.r<=0||c.cy+c.r>=1)throw Error('穴を板の内側に収めてください。');
    const [a,b]=p.layout.holes;
    if(Math.hypot(a.cx-b.cx,a.cy-b.cy)<=a.r+b.r+.02)throw Error('穴が重なっているか、間隔が小さすぎます。');
    if(a.cx>=b.cx)throw Error('穴1を穴2より左に置いてください。');
    if(Math.abs(p.tilt)>Math.PI*80/180||Math.abs(p.layout.load_angle)>Math.PI*80/180)throw Error('角度は±80度以内にしてください。');
    return p;
  }
  function sameInput(a,b){return features(a).every((v,i)=>Math.abs(v-features(b)[i])<1e-12)&&Math.abs(a.tilt-b.tilt)<1e-12;}
  function direct(bundle,p){
    validate(p);let x=features(p).map((v,i)=>(v-bundle.x_scale.mean[i])/bundle.x_scale.scale[i]);const m=bundle.model;
    if(m.kind==='ridge')x=Array.from({length:5},(_,j)=>m.weights[0][j]+x.reduce((s,v,i)=>s+v*m.weights[i+1][j],0));
    else for(const l of m.layers)x=l.weight.map((r,j)=>{let v=r.reduce((s,w,i)=>s+w*x[i],l.bias[j]);return l.activation==='tanh'?Math.tanh(v):v;});
    x=x.map((v,i)=>v*bundle.y_scale.scale[i]+bundle.y_scale.mean[i]);x[0]=Math.exp(x[0]);x[1]=Math.exp(x[1]);if(p.tilt<0)x[4]*=-1;
    if(!x.every(Number.isFinite))throw Error('予測が数値範囲を超えました。');return x;
  }
  function sample(data,offset,z,y,x,dims){
    const [nz,ny,nx]=dims;z=Math.max(0,Math.min(z,nz-1));y=Math.max(0,Math.min(y,ny-1));x=Math.max(0,Math.min(x,nx-1));
    const iz=Math.floor(z),iy=Math.floor(y),ix=Math.floor(x),fz=z-iz,fy=y-iy,fx=x-ix;let sum=0;
    for(let k=0;k<2;k++)for(let j=0;j<2;j++)for(let i=0;i<2;i++)sum+=data[offset+(Math.min(iz+k,nz-1)*ny+Math.min(iy+j,ny-1))*nx+Math.min(ix+i,nx-1)]*(k?fz:1-fz)*(j?fy:1-fy)*(i?fx:1-fx);
    return sum;
  }
  function sizing(spec,bank,p){
    validate(p);const [nz,ny,nx]=spec.dims,n=nz*ny*nx,sources=spec.templates;
    if(bank.length!==sources.length*n)throw Error('サイズ場データが不足しています。');
    const mask=new Uint8Array(n),regions=Array.from({length:3},()=>new Float64Array(ny*nx));let count=0;
    for(let iy=0;iy<ny;iy++)for(let ix=0;ix<nx;ix++){
      const x=(ix+.5)*2/nx,y=(iy+.5)/ny,j=iy*nx+ix,zones=p.layout.holes.map(c=>Math.exp(-1*(Math.max(Math.hypot(x-c.cx,y-c.cy)-c.r,0)/(2*c.r))**2));
      const z=[1-Math.max(...zones),...zones],total=z.reduce((a,b)=>a+b,0);z.forEach((v,r)=>regions[r][j]=v/total);
      const inside=p.layout.holes.every(c=>(x-c.cx)**2+(y-c.cy)**2>c.r**2);
      for(let iz=0;iz<nz;iz++)if(inside){mask[iz*ny*nx+j]=1;count++;}
    }
    const aligned=[],distances=[];
    sources.forEach((source,s)=>{
      const q=source.problem,qs=features(q),ps=features(p),scales=[.2,.1,.055,.2,.1,.055,.45,.28];
      distances.push(ps.map((v,i)=>((qs[i]-v)/scales[i])**2));
      const field=new Float64Array(n);let mean=0;
      for(let iy=0;iy<ny;iy++)for(let ix=0;ix<nx;ix++){
        const x=(ix+.5)*2/nx,y=(iy+.5)/ny;let ramp=Math.max(0,Math.min(Math.min(x,2-x,y,1-y)/.16,1));ramp=ramp*ramp*(3-2*ramp);
        let dxTotal=0,dyTotal=0;
        p.layout.holes.forEach((t,j)=>{const a=q.layout.holes[j],dx=x-t.cx,dy=y-t.cy,w=Math.exp(-1*(Math.max(Math.hypot(dx,dy)-t.r,0)/.24)**2)*ramp,scale=a.r/t.r-1;dxTotal+=w*(a.cx-t.cx+dx*scale);dyTotal+=w*(a.cy-t.cy+dy*scale);});
        for(let iz=0;iz<nz;iz++){
          const k=(iz*ny+iy)*nx+ix,v=sample(bank,s*n,q.tilt*p.tilt<0?nz-1-iz:iz,(y+dyTotal)*ny-.5,(x+dxTotal)*nx/2-.5,spec.dims);
          field[k]=v;if(mask[k])mean+=v;
        }
      }
      mean/=count;for(let k=0;k<n;k++)field[k]-=mean;aligned.push(field);
    });
    const weights=spec.metric.map(row=>{
      const logits=distances.map(d=>-row.reduce((s,m,i)=>s+Math.log1p(Math.exp(m))*d[i],0)),max=Math.max(...logits),e=logits.map(v=>Math.exp(v-max)),total=e.reduce((a,b)=>a+b,0);return e.map(v=>v/total);
    });
    const field=new Float64Array(n);let mean=0;
    for(let k=0;k<n;k++){
      for(let r=0;r<3;r++){let v=0;for(let s=0;s<sources.length;s++)v+=weights[r][s]*aligned[s][k];field[k]+=regions[r][k%(ny*nx)]*v;}
      if(mask[k])mean+=field[k];
    }
    mean/=count;for(let k=0;k<n;k++)field[k]-=mean;
    if(!field.every(Number.isFinite))throw Error('サイズ場の計算に失敗しました。');return {field,mask,dims:spec.dims};
  }
  function errors(p,r){return [Math.abs(p[0]/r[0]-1),Math.abs(p[1]/r[1]-1),Math.hypot(...p.slice(2).map((v,i)=>v-r[i+2]))/Math.hypot(...r.slice(2))];}
  function rangeWarnings(p,ranges){return features(p).map((v,i)=>v<ranges.min[i]-1e-10||v>ranges.max[i]+1e-10?i:null).filter(v=>v!==null);}
  return {features,validate,sameInput,direct,sample,sizing,errors,rangeWarnings};
});
