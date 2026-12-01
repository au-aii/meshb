const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs'),path=require('node:path'),vm=require('node:vm');
const base=path.join(__dirname,'../spaces/meshb');
const Meshb=require('../spaces/meshb/runtime.js');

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
  getContext(){return {clearRect(){},fillRect(){},strokeRect(){},beginPath(){},arc(){},fill(){},stroke(){},moveTo(){},lineTo(){}};}
 }
 const ids=[...fs.readFileSync(path.join(base,'index.html'),'utf8').matchAll(/id="([^"]+)"/g)].map(m=>m[1]);
 ids.forEach(id=>elements.set(id,new Element(id)));elements.get('slice').value='5';elements.get('field').width=960;elements.get('field').height=480;
 const context=vm.createContext({Meshb,console,performance,structuredClone,Blob,URL,setTimeout,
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
