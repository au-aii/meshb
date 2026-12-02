'use strict';
const $=id=>document.getElementById(id),fmt=(v,n=5)=>Number(v).toPrecision(n),pct=v=>(100*v).toFixed(2)+'%';
const dimensions=[['穴1 中心 x',.45,1.05,.001],['穴1 中心 y',.2,.6,.001],['穴1 半径',.06,.18,.001],['穴2 中心 x',1.15,1.65,.001],['穴2 中心 y',.35,.8,.001],['穴2 半径',.06,.18,.001],['面内の荷重角度',-60,60,.1],['面外の荷重角度',-70,70,.1]];
let dataset,models,spec,bank,current,lastExport,preview,activeExample=null;
const view={dim:'2d',smooth:true,mode:'surface'};let display=null,viewer;
const labels={in_angle_in:'近い形状・近い荷重',in_angle_out:'近い形状・未知荷重',out_angle_in:'未知形状・近い荷重',out_angle_out:'未知形状・未知荷重'};
function table(headers,rows){return '<div class="table-wrap"><table><thead><tr>'+headers.map(v=>'<th>'+v+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table></div>';}
function setFeature(i,value){if(i<6)current.layout.holes[Math.floor(i/3)][['cx','cy','r'][i%3]]=value;else if(i===6)current.layout.load_angle=value*Math.PI/180;else current.tilt=value*Math.PI/180;}
function syncControls(){const v=Meshb.features(current);v[6]*=180/Math.PI;v[7]=current.tilt*180/Math.PI;v.forEach((n,i)=>{$('input-'+i).value=n;$('value-'+i).textContent=n.toFixed(i<6?3:1)+(i>=6?'°':'');});}
function draw(){
 if(!preview)return;const z=Number($('slice').value),[nz]=preview.dims;
 if(view.dim==='3d'){if(viewer)viewer.set({display,dims:preview.dims,holes:current.layout.holes,smooth:view.smooth,mode:view.mode,z});}
 else{const canvas=$('field');MeshbView.draw2d(canvas.getContext('2d'),canvas.width,canvas.height,preview,display,z,view.smooth,current.layout.holes);}
 $('slice-value').textContent=((z+.5)*.4/nz).toFixed(3)+' / 0.4';
}
function setView(){
 const three=view.dim==='3d';
 if(three&&viewer===undefined){try{viewer=MeshbView.viewer($('field3d'));}catch(error){viewer=null;console.warn(error);}}
 $('field').hidden=three;$('field3d').hidden=!three||!viewer;$('field3d-fallback').hidden=!three||!!viewer;$('view-3d-options').hidden=!three;$('field3d-note').hidden=!three;$('view-reset').hidden=!three||!viewer;
 draw();
}
function clearArchive(message){$('archive-content').innerHTML='<p class="unavailable">'+message+'</p>';}
function update(){
 try{
  Meshb.validate(current);const chosen=models.candidates.find(m=>m.name===$('direct-model').value),bundle={...models,model:chosen.model};
  let start=performance.now();const response=Meshb.direct(bundle,current),directMs=performance.now()-start;
  start=performance.now();preview=Meshb.sizing(spec,bank,current);const meshMs=performance.now()-start;display=MeshbView.fillHoles(preview.field,preview.mask,preview.dims);
  $('direct-time').textContent=directMs.toFixed(2)+' ms / この端末';$('field-time').textContent=meshMs.toFixed(1)+' ms / この端末';draw();
  const warnings=Meshb.rangeWarnings(current,models.training_range),matched=Object.entries(dataset.examples).find(([,v])=>Meshb.sameInput(v.problem,current));activeExample=matched?matched[0]:null;
  $('status').innerHTML=warnings.length?'<strong>訓練範囲を超える入力を含みます</strong>ここでの予測精度は未保証です。範囲内でも精度の保証にはなりません。':'<strong>訓練入力の最小〜最大の範囲内です</strong>範囲内でも精度は保証しません。ライブ推論に参照解は使っていません。';
  $('responses').innerHTML=table(['最大応力','エネルギー','変位 x','変位 y','変位 z'],[response.map(v=>fmt(v))]);
  if(matched){
   const [key,ex]=matched,rows=[['直接予測（現在の選択）',response,Meshb.errors(response,ex.truth)],['meshb＋FEM（記録・seed 0）',ex.methods.improved_0.prediction,ex.methods.improved_0.errors],['幾何ルール＋FEM（記録）',ex.methods.geometry.prediction,ex.methods.geometry.errors],['応力向けAMR w=10（記録）',ex.methods.amr10.prediction,ex.methods.amr10.errors]];
   $('archive-content').innerHTML='<p>条件 '+key+' / '+labels[ex.group]+'。以下のFEM値と独立参照は保存済みの解析記録です。ここで再解析した値ではありません。</p>'+table(['手法','最大応力','エネルギー','変位の大きさ'],rows.map(([name,p,e])=>[name,fmt(p[0])+'<span>誤差 '+pct(e[0])+'</span>',fmt(p[1])+'<span>誤差 '+pct(e[1])+'</span>',fmt(Math.hypot(...p.slice(2)))+'<span>ベクトル誤差 '+pct(e[2])+'</span>']).concat([['独立した高精度参照',fmt(ex.truth[0]),fmt(ex.truth[1]),fmt(Math.hypot(...ex.truth.slice(2)))]]));
  }else clearArchive('この入力のFEM記録・参照解はありません。meshbによる応力・変位と、実際の誤差は未計算です。記録済みの条件を選ぶと比較できます。');
  lastExport={input:current,direct_model:chosen.name,direct_prediction:response,matched_archived_case:activeExample,meshb_output:'relative sizing field only; no live FEM',units:'nondimensional'};
 }catch(error){preview=null;display=null;lastExport=null;$('field').getContext('2d').clearRect(0,0,960,480);if(viewer)viewer.set(null);$('status').textContent=error.message;$('responses').textContent='入力を修正してください。';clearArchive('入力が無効なため、過去の解析結果を表示していません。');}
}
async function start(){
 try{
  const fetchJSON=async name=>{const r=await fetch(name);if(!r.ok)throw Error(name+'を読み込めません');return r.json();};
  [models,spec,dataset]=await Promise.all(['models.json','meshb.json','examples.json'].map(fetchJSON));
  const bytes=await fetch('templates.bin');if(!bytes.ok)throw Error('テンプレートを読み込めません');bank=new Float32Array(await bytes.arrayBuffer());
  Object.entries(dataset.examples).forEach(([key,e])=>$('example').add(new Option(key+' / '+labels[e.group],key)));
  models.candidates.forEach(m=>$('direct-model').add(new Option(m.family==='ridge'?'線形モデル（検証で選択）':'MLP / seed '+m.seed,m.name)));$('direct-model').value=models.selected[0];
  dimensions.forEach(([name,min,max,step],i)=>{const row=document.createElement('div');row.className='input-row';row.innerHTML=`<label for="input-${i}">${name}<output id="value-${i}"></output></label><input type="range" id="input-${i}" min="${min}" max="${max}" step="${step}">`;$('inputs').append(row);$('input-'+i).addEventListener('input',e=>{setFeature(i,Number(e.target.value));$('value-'+i).textContent=Number(e.target.value).toFixed(i<6?3:1)+(i>=6?'°':'');update();});});
  const loadExample=()=>{current=structuredClone(dataset.examples[$('example').value].problem);syncControls();update();};
  $('example').addEventListener('change',loadExample);$('direct-model').addEventListener('change',update);$('slice').addEventListener('input',draw);
  [['view-2d','dim','2d'],['view-3d','dim','3d'],['view-smooth','smooth',true],['view-cells','smooth',false],['view-surface','mode','surface'],['view-slices','mode','slices']].forEach(([id,key,value])=>$(id).addEventListener('change',()=>{view[key]=value;setView();}));
  $('view-reset').addEventListener('click',()=>{if(viewer)viewer.reset();});
  const bar=$('colorbar').getContext('2d');for(let i=0;i<256;i++){bar.fillStyle=MeshbView.rgb(i);bar.fillRect(i,0,1,1);}
  $('download').addEventListener('click',()=>{if(!lastExport)return;const url=URL.createObjectURL(new Blob([JSON.stringify(lastExport,null,2)],{type:'application/json'})),link=document.createElement('a');link.href=url;link.download='meshb-demo-prediction.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);});
  const names=[['direct_selected','直接予測・線形'],['direct_mlp','直接予測・MLP'],['meshb','meshb＋FEM'],['geometry','幾何ルール＋FEM'],['amr10','応力向けAMR w=10']];
  $('overall').innerHTML=table(['方法','応力誤差','エネルギー誤差','変位誤差','全部10%以内 / 48件'],names.map(([key,label])=>{const r=dataset.summary.all[key],counts=r.joint_pass_count_per_seed['0.1'];return [label,...r.mean.map(pct),Math.min(...counts)===Math.max(...counts)?counts[0]:Math.min(...counts)+'〜'+Math.max(...counts)];}));
  const c=dataset.cost;$('costs').innerHTML=table(['費用の内訳','記録'],[['今回の9候補の学習',c.final_candidate_fitting_seconds.toFixed(2)+' CPU秒'],['実装確認の過去試行も含む学習',c.all_recorded_fitting_seconds.toFixed(2)+' CPU秒'],['訓練・検証用参照を作り直す',((c.training_reference_task_seconds+c.validation_reference_task_seconds)/3600).toFixed(2)+' タスク時間'],['既存meshbの準備キャンペーン全体',(c.meshb_preparation_task_seconds/3600).toFixed(2)+' タスク時間'],['このデモの追加FEM', '0秒'],['直接予測・線形 / MLP（研究計測）',(c.deployment.direct_selected.mean*1000).toFixed(2)+' / '+(c.deployment.direct_mlp.mean*1000).toFixed(2)+' ms / 件'],['meshb予測＋メッシュ＋FEM（既存計測）',c.deployment.meshb.mean.toFixed(2)+' 秒 / 件']]);
  $('loading').hidden=true;$('workbench').hidden=false;loadExample();
 }catch(error){$('loading').textContent='読み込みに失敗しました。HTTPサーバーから開いてください。詳細：'+error.message;}
}
start();
