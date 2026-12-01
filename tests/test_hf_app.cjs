const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const base=path.join(__dirname,'../spaces/meshb');
const Meshb=require('../spaces/meshb/runtime.js');
const MeshbView=require('../spaces/meshb/view.js');

async function app(){
 const elements=new Map();
 class Element{
  constructor(id=''){this.id=id;this.value='';this.hidden=false;this.events={};this.textContent='';this.options=[];}
  set innerHTML(text){this.html=text;for(const match of text.matchAll(/id="([^"]+)"/g))elements.set(match[1],new Element(match[1]));}
  get innerHTML(){return this.html||'';}
  add(option){this.options.push(option);if(this.options.length===1)this.value=option.value;}
  append(){}
  addEventListener(name,fn){this.events[name]=fn;}
  click(){}
  getContext(type){return type==='2d'?{clearRect(){},fillRect(){},strokeRect(){},beginPath(){},arc(){},fill(){},stroke(){},moveTo(){},lineTo(){},createImageData:(w,h)=>({data:new Uint8ClampedArray(w*h*4)}),putImageData(){}}:null;}
 }
 const ids=[...fs.readFileSync(path.join(base,'index.html'),'utf8').matchAll(/id="([^"]+)"/g)].map(m=>m[1]);
 ids.forEach(id=>elements.set(id,new Element(id)));elements.get('slice').value='5';elements.get('field').width=960;elements.get('field').height=480;
 const context=vm.createContext({Meshb,MeshbView,console,performance,structuredClone,Blob,URL,setTimeout,
  Option:function(text,value){this.text=text;this.value=value;},
  document:{getElementById:id=>elements.get(id),createElement:()=>new Element()},
  fetch:async name=>({ok:true,json:async()=>JSON.parse(fs.readFileSync(path.join(base,name),'utf8')),arrayBuffer:async()=>{const b=fs.readFileSync(path.join(base,name));return b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength);}})});
 const source=fs.readFileSync(path.join(base,'app.js'),'utf8').replace(/start\(\);\s*$/,'');
 vm.runInContext(source,context);await context.start();
 return {elements,context};
}

test('initial page loads all data and archived comparison',async()=>{
 const {elements:e}=await app();assert.equal(e.get('loading').hidden,true);assert.equal(e.get('workbench').hidden,false);
 assert.match(e.get('archive-content').innerHTML,/500100_0/);assert.match(e.get('responses').innerHTML,/最大応力/);assert.match(e.get('overall').innerHTML,/35〜38/);
});
test('geometry edit removes archived truth and error; selecting example restores them',async()=>{
 const {elements:e}=await app();const input=e.get('input-0');input.value=Number(input.value)+.007;input.events.input({target:input});
 assert.match(e.get('archive-content').innerHTML,/FEM記録・参照解はありません/);assert.doesNotMatch(e.get('archive-content').innerHTML,/独立した高精度参照/);
 e.get('example').events.change();assert.match(e.get('archive-content').innerHTML,/独立した高精度参照/);
});
test('invalid geometry clears all predictions and archived results',async()=>{
 const {elements:e}=await app();const input=e.get('input-2');input.value=.49;input.events.input({target:input});
 assert.match(e.get('responses').textContent,/入力を修正/);assert.match(e.get('archive-content').innerHTML,/入力が無効/);
});
test('display toggles keep archived comparison; 3D falls back without WebGL2',async()=>{
 const {elements:e}=await app();e.get('view-cells').events.change();e.get('view-3d').events.change();
 assert.equal(e.get('field').hidden,true);assert.equal(e.get('field3d-fallback').hidden,false);assert.equal(e.get('view-3d-options').hidden,false);
 assert.match(e.get('archive-content').innerHTML,/独立した高精度参照/);
 const input=e.get('input-1');input.value=Number(input.value)+.005;input.events.input({target:input});
 assert.match(e.get('archive-content').innerHTML,/FEM記録・参照解はありません/);
 e.get('view-2d').events.change();assert.equal(e.get('field').hidden,false);assert.equal(e.get('field3d-fallback').hidden,true);
});
test('viridis runs from fine (dark) to coarse (bright) and clips outside -2..+1',()=>{
 assert.equal(MeshbView.rgb(MeshbView.colorIndex(-3)),'rgb(68,1,84)');assert.equal(MeshbView.rgb(MeshbView.colorIndex(2)),'rgb(253,231,37)');
 const lin=c=>(c/=255)<=.04045?c/12.92:((c+.055)/1.055)**2.4,luminance=i=>.2126*lin(MeshbView.LUT[3*i])+.7152*lin(MeshbView.LUT[3*i+1])+.0722*lin(MeshbView.LUT[3*i+2]);
 for(let i=4;i<256;i++)assert.ok(luminance(i)>luminance(i-4),`luminance increases at ${i}`);
});
test('interpolation is display-only: cell centres keep model values, hole cells are filled from material',()=>{
 const specs=JSON.parse(fs.readFileSync(path.join(base,'meshb.json'))),raw=fs.readFileSync(path.join(base,'templates.bin'));
 const bank=new Float32Array(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength)),payload=JSON.parse(fs.readFileSync(path.join(base,'examples.json')));
 const p=Meshb.sizing(specs,bank,Object.values(payload.examples)[0].problem),d=MeshbView.fillHoles(p.field,p.mask,p.dims),[,ny,nx]=p.dims;let holes=0;
 for(let k=0;k<p.field.length;k++)if(p.mask[k])assert.equal(d[k],Math.fround(p.field[k]));else{holes++;assert.ok(Number.isFinite(d[k]));}
 assert.ok(holes>0);const k=(3*ny+10)*nx+20;
 assert.ok(Math.abs(MeshbView.sampleSlice(d,p.dims,3,20,10)-d[k])<1e-9);assert.ok(Math.abs(MeshbView.sampleSlice(d,p.dims,3,20.5,10)-(d[k]+d[k+1])/2)<1e-9);
});
