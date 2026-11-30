const {test}=require('node:test');
const assert=require('node:assert/strict');
const rt=require('../spaces/meshb/runtime.js');
const p=()=>({seed:0,tilt:.4,layout:{holes:[{cx:.7,cy:.3,r:.1},{cx:1.4,cy:.65,r:.12}],notches:[],load_angle:.2}});
test('shape validation rejects overlapping apertures',()=>{let q=p();q.layout.holes[1]={...q.layout.holes[0]};assert.throws(()=>rt.validate(q),/重な/);});
test('shape validation rejects NaN and empty thickness symmetry angle',()=>{let q=p();q.tilt=NaN;assert.throws(()=>rt.validate(q),/有限/);});
test('features exclude seeds and reflect out-of-plane load',()=>{let a=p(),b=p();b.seed=1000;b.tilt=-a.tilt;assert.deepEqual(rt.features(a),rt.features(b));});
test('archive match ignores seed but does not accept geometry changes',()=>{let a=p(),b=p();b.seed=9;assert.equal(rt.sameInput(a,b),true);b.layout.holes[0].r+=1e-5;assert.equal(rt.sameInput(a,b),false);});
test('trilinear interpolation clamps grid coordinates',()=>{const data=new Float32Array([0,1,2,3,4,5,6,7]);assert.equal(rt.sample(data,0,.5,.5,.5,[2,2,2]),3.5);assert.equal(rt.sample(data,0,-1,0,0,[2,2,2]),0);});
const fs=require('node:fs'),path=require('node:path');
const base=path.join(__dirname,'../spaces/meshb');
test('all 48 direct predictions match archived scalar predictions',()=>{
 const models=JSON.parse(fs.readFileSync(path.join(base,'models.json'))),payload=JSON.parse(fs.readFileSync(path.join(base,'examples.json')));
 let max=0;
 for(const ex of Object.values(payload.examples))for(const model of models.candidates){
  const result=rt.direct({...models,model:model.model},ex.problem),expected=ex.methods[model.name].prediction;
  for(let i=0;i<5;i++)max=Math.max(max,Math.abs(result[i]-expected[i])/Math.max(Math.abs(expected[i]),1e-8));
 }
 assert.ok(max<2e-5,`direct relative deviation ${max}`);
});
test('meshb browser fields match independent Python CPU export for all 48 inputs',(t)=>{
 const checkFile=path.join(__dirname,'../runs/hf_demo_checks/meshb_cpu.json');
 if(!fs.existsSync(checkFile)){t.skip('Run export_hf_demo.py to generate optional full CPU comparison');return;}
 const specs=JSON.parse(fs.readFileSync(path.join(base,'meshb.json'))),raw=fs.readFileSync(path.join(base,'templates.bin'));
 const bank=new Float32Array(raw.buffer.slice(raw.byteOffset,raw.byteOffset+raw.byteLength));
 const payload=JSON.parse(fs.readFileSync(path.join(base,'examples.json'))),checks=JSON.parse(fs.readFileSync(checkFile));
 let max=0;
 for(const check of checks){const actual=rt.sizing(specs,bank,payload.examples[check.key].problem).field;assert.equal(actual.length,check.values.length);for(let i=0;i<actual.length;i++)max=Math.max(max,Math.abs(actual[i]-check.values[i]));}
 assert.ok(max<2e-5,`meshb maximum absolute deviation ${max}`);
 console.log(`48 meshb fields: max absolute browser/CPU deviation ${max}`);
});
