const fs=require('node:fs'),path=require('node:path'),crypto=require('node:crypto'),assert=require('node:assert/strict');
const base=path.resolve(__dirname,'../spaces/meshb');
const read=name=>JSON.parse(fs.readFileSync(path.join(base,name),'utf8'));
const manifest=read('manifest.json');
for(const [name,expected] of Object.entries(manifest.files)){
 assert.equal(path.basename(name),name,'manifest must contain only flat asset names');
 const bytes=fs.readFileSync(path.join(base,name));
 assert.equal(crypto.createHash('sha256').update(bytes).digest('hex'),expected,`fingerprint: ${name}`);
}
const model=read('models.json'),mesh=read('meshb.json'),data=read('examples.json');
assert.equal(Object.keys(data.examples).length,48);
assert.equal(mesh.templates.length,20);
assert.equal(fs.statSync(path.join(base,'templates.bin')).size,mesh.templates.length*mesh.dims.reduce((a,b)=>a*b,1)*4);
assert.equal(model.candidates.length,4);
for(const name of ['index.html','runtime.js','view.js','app.js','style.css','README.md','MODEL_CARD.md','DATA_CARD.md','LICENSE']){
 const text=fs.readFileSync(path.join(base,name),'utf8');
 assert.ok(!/[A-Z]:[\\/]+Users[\\/]/i.test(text),`local user path in ${name}`);
}
for(const name of ['models.json','meshb.json','examples.json','manifest.json'])assert.ok(!/[A-Z]:[\\/]+Users[\\/]/i.test(fs.readFileSync(path.join(base,name),'utf8')));
const html=fs.readFileSync(path.join(base,'index.html'),'utf8');
for(const [,src] of html.matchAll(/(?:src|href)="([^"#]+)"/g))if(!/^https?:/.test(src))assert.ok(fs.existsSync(path.join(base,src)),`missing linked file ${src}`);
assert.ok(fs.readFileSync(path.join(base,'LICENSE'),'utf8').includes('MIT License'));
console.log('Static demo verified: 48 recorded queries, 20 templates, asset hashes, MIT, local links and path privacy.');
