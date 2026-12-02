const pptxgen=require('pptxgenjs');
const fs=require('node:fs'),path=require('node:path');
const root=path.resolve(__dirname,'../..'),out=path.join(root,'runs/research_figures');
const specs=JSON.parse(fs.readFileSync(path.join(out,'slide_spec.json'),'utf8'));
const ppt=new pptxgen();ppt.defineLayout({name:'Research',width:13.333333,height:7.5});ppt.layout='Research';ppt.author='meshb';ppt.subject='Supplemental research figures';
specs.forEach((s,i)=>{
 const slide=ppt.addSlide();slide.background={color:'FFFFFF'};
 slide.addText(s.title,{x:.75,y:.34,w:12,h:.82,fontFace:'Arial',fontSize:30,bold:true,margin:0,color:'111111',fit:'shrink'});
 const dim=s.dimensions,scale=Math.min(852/dim[0],325/dim[1]),w=dim[0]*scale,h=dim[1]*scale;
 slide.addImage({path:path.join(out,s.file+'.png'),x:(54+(852-w)/2)/72,y:(105+(325-h)/2)/72,w:w/72,h:h/72});
 slide.addText(s.caption,{x:.75,y:6.12,w:12,h:.85,fontFace:'Yu Gothic',fontSize:14,color:'333333',margin:0,fit:'shrink'});
 slide.addText('S0追加診断｜既存24形状・48条件｜2026-11-30',{x:.75,y:7.16,w:11,h:.2,fontFace:'Yu Gothic',fontSize:9,color:'666666',margin:0});
 slide.addText(String(23+i),{x:12.55,y:7.15,w:.3,h:.2,fontSize:10,color:'666666',margin:0});
});
ppt.writeFile({fileName:path.join(root,'docs/slides/research_figures_supplement.pptx')});
