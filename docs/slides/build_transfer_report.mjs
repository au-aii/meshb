// Usage: node build_transfer_report.mjs <#7 checkout> <build> [D1 results.json] [D1b results.json] [--timed <D1 timed directory>].
// MESHB_PYTHON selects the project's plotting interpreter.
import fs from "node:fs/promises";
import path from "node:path";
import {createRequire} from "node:module";
import {pathToFileURL} from "node:url";
import {learningStory} from "./learning_story.mjs";

const args=process.argv.slice(2);
const timingFlag=args.indexOf("--timed");
const timedDir=timingFlag<0?null:args.splice(timingFlag,2)[1];
if(timingFlag>=0&&!timedDir)throw new Error("Supply the completed timing directory.");
const [checkout, build, designResults, extendedDesignResults] = args;
if (!checkout || !build) throw new Error("Supply the experiment checkout and build directory.");
const require = createRequire(import.meta.url);
const {Presentation, PresentationFile} = await import(pathToFileURL(require.resolve("@oai/artifact-tool")).href);
const runs = path.join(checkout, "runs");
const read = async name => JSON.parse(await fs.readFile(path.join(runs,name), "utf8"));
const optional = async name => {
  try { return await read(name); } catch (error) { if (error.code !== "ENOENT") throw error; return null; }
};
const n3 = await read("nonlinear_n3/results.json");
const s1 = await read("transfer_s1/results.json");
const s2 = await optional("transfer_s2/results.json");
const f1 = await optional("holdout_f1/results.json");
const comparisons = await optional("holdout_f1/paper_summary.json");
const design = designResults ? JSON.parse(await fs.readFile(designResults,"utf8")) : null;
const extension = extendedDesignResults ? JSON.parse(await fs.readFile(extendedDesignResults,"utf8")) : null;
if(extension && !design) throw new Error("The supplementary study requires the primary design results.");
const paper = Presentation.create({slideSize:{width:1280,height:720}});
const ink="#18383D", teal="#006C67", muted="#425C60", pale="#C1E5DB", font="Yu Gothic";
const n3ref="https://github.com/au-aii/meshb/blob/1c0aae2/runs/nonlinear_n3/results.json";
const s1ref="https://github.com/au-aii/meshb/blob/b77c5fd/runs/transfer_s1/results.json";
const pr="https://github.com/au-aii/meshb/pull/27";
const goal="https://github.com/au-aii/meshb/issues/23";
const pp=v=>(100*v).toFixed(2);
function text(slide,value,x,y,w,h,size,color=ink,bold=false) {
  const box=slide.shapes.add({geometry:"textbox",position:{left:x,top:y,width:w,height:h},fill:"none",line:{fill:"none",width:0}});
  box.text=value;
  box.text.style={typeface:font,fontSize:size,color,bold,wrap:"square",verticalAlignment:"middle",
    insets:{left:0,right:0,top:0,bottom:0}};
}
function slide(title,notes) {
  const s=paper.slides.add();
  s.background.fill="#FFFFFF";
  s.speakerNotes.text=notes;
  if(title) text(s,title,68,40,1152,94,42,ink,true);
  return s;
}
async function figure(s,name,alt,x,y,w,h) {
  s.images.add({blob:await fs.readFile(path.join(runs,name)),contentType:"image/png",alt,fit:"contain",
    position:{left:x,top:y,width:w,height:h}});
}
function table(s,rows,widths,x,y,rowH=62) {
  const t=s.tables.add({rows:rows.length,columns:widths.length,values:rows,columnWidths:widths,
    left:x,top:y,width:widths.reduce((a,b)=>a+b,0),height:rowH*rows.length});
  t.borders.assign({style:"solid",fill:"#B8CBC8",width:1});
  rows.forEach((row,r)=>{
    t.rows[r].height=rowH;
    row.forEach((_,c)=>{
      const cell=t.getCell(r,c);
      cell.fill=r?"#FFFFFF":"#E3F0ED";
      cell.text.style={typeface:font,fontSize:23,color:r?ink:teal,bold:!r};
    });
  });
}

if(f1 && comparisons && s2){
  await learningStory({paper,slide,text,table,figure,read,checkout,build,summary:comparisons,n3,s1,s2,
    timedDir:design?null:timedDir});
} else {
{
  const s=slide(null,goal+"\n"+s1ref);
  s.background.fill=ink;
  text(s,"穴の応力も、板のたわみも\n少ない要素で正確に解けるか",72,113,1140,220,61,"#FFFFFF",true);
  text(s,"有限要素解析の採点から、荷重に合わせたメッシュを学ぶ",75,397,1110,105,33,pale);
  text(s,"meshb　研究発表　2026年11月29日",76,610,1080,51,23,"#DCEDE9");
}
{
  const s=slide("力を加える向きで、応力が集中する面も変わる",goal+"\n"+pr+"\nRegistered F1 plate 500100, both loads, model seed 0.");
  await figure(s,"holdout_f1/registered_plate.png","同じ板の2荷重に対する参照応力と学習モデルの実メッシュ。上段は板の下面、下段は上面。",62,151,784,461);
  text(s,"左は高精度解析。橙の十字は穴周辺で応力が最大になった位置。1つ目の荷重では板の下面、2つ目では上面に現れた。",864,155,345,265,26,ink,true);
  text(s,"右は形状と荷重から生成したメッシュ。色の範囲は2荷重で共通。",864,442,345,130,26,teal);
  text(s,"最終試験の先頭に登録した板500100。第1荷重は訓練角度帯内、第2荷重は範囲外。",69,618,1138,58,22,muted);
}
{
  const s=slide("教師は、穴の縁と固定端側を一緒に細かくする",n3ref);
  await figure(s,"transfer_s1/teacher_surface_mesh.png","同じ板の表面メッシュ。上が応力向けAMR、下が改良した教師。右は同じ穴の縁を拡大。",55,149,765,462);
  text(s,"上は、解いた応力からメッシュを6回作り直す適応細分化（AMR）。下は、その解で見つけた穴の縁と、曲げを支える固定端側・板の外層に要素を配った候補。",842,158,365,334,26);
  text(s,"12候補を解析し、たわみとエネルギーの誤差増加が各1ポイント以内のものから選ぶ。",842,493,365,158,24,teal,true);
  text(s,"開発板1103・第1荷重。橙の枠は拡大した位置。要素数予算は5,000±5%。",64,628,750,50,19,muted);
}
{
  const s=slide("新しい2枚の板で、改良教師は4条件すべてに合格",n3ref);
  const rows=[["板・荷重","応力誤差　AMR","応力誤差　教師","たわみ誤差の増加"]];
  for(const [id,item] of Object.entries(n3.cases)){
    const result=item.improved;
    if(!result)throw new Error("Unknown N3 result layout.");
    rows.push([id.replace("_0","・第1").replace("_1","・第2"),pp(result.strong_errors.peak)+"%",pp(result.teacher_errors.peak)+"%",
      "+"+pp(result.teacher_errors.tip-result.strong_errors.tip)+" pt"]);
  }
  table(s,rows,[235,286,286,320],74,164,68);
  text(s,"ピーク応力の誤差は9.13～15.72ポイント減少。従来の教師を同じ4条件・同じ候補数で試すと、合格は2条件だった。",74,522,1130,102,29,teal,true);
  text(s,"pt は誤差率の差を表すパーセントポイント。",74,635,1110,42,20,muted);
}
{
  const s=slide("教師の改善は、別の部品の一発予測にも移った",s1ref);
  await figure(s,"transfer_s1/development_errors.png","開発2形状・4条件ごとのピーク応力相対誤差。四角が応力向けAMR。茶色と緑が異なる教師で訓練した3シードのモデル。",76,153,1128,366);
  text(s,"学習に使わなかった板に、形状と荷重だけを入力。強いAMRの平均誤差21.52%に対し、改良教師で学んだモデルの誤差は10.42～11.15%だった。",77,536,1126,125,29,ink,true);
}
{
  const s=slide("追加の細分化は16件とも不採用。近傍の2形状で再学習",pr+"\n"+s1ref);
  text(s,"元の訓練16条件で、その板を学習から外して予測し、予測メッシュから2回細分化した。改善と全体精度の両条件を満たした更新は0件だった。",72,150,1135,128,29);
  const rows=[["訓練ラウンド","応力誤差の改善","たわみ誤差の増加","エネルギー誤差の増加"],
    ["初回（8形状）",pp(s1.means.gain)+" pt",pp(s1.means.tip_penalty)+" pt",pp(s1.means.energy_penalty)+" pt"]];
  if(s2 && Object.keys(s2.means).length)rows.push(["追加後（10形状）",pp(s2.means.gain)+" pt",pp(s2.means.tip_penalty)+" pt",pp(s2.means.energy_penalty)+" pt"]);
  table(s,rows,[247,266,288,330],74,311,63);
  text(s,"比較相手は各条件での強いAMR。開発板2枚の各2荷重・3シード平均。追加した2形状は、訓練内で相対的に予測が難しかった板の近傍から生成した。",73,526,1130,114,25,muted);
}
{
  const s=slide(f1?"未使用24形状で、形状と荷重の外挿を分けて調べた":"最終試験は、未使用24形状・48条件で判定する",pr+"\n"+goal);
  if(f1){
    const rows=[["形状帯・荷重帯","参照・解析の有効件数","応力誤差の改善","総合判定"]];
    for(const [k,name] of [["in_angle_in","範囲内・範囲内"],["in_angle_out","範囲内・範囲外"],["out_angle_in","範囲外・範囲内"],["out_angle_out","範囲外・範囲外"]]){
      const c=f1.cohorts[k];
      rows.push([name,c.valid+" / "+c.n_shapes,c.means_with_ci.gain?pp(c.means_with_ci.gain[0])+" pt":"保留",c.valid<c.n_shapes?"判定保留":c.passed?"合格":"基準未達"]);
    }
    table(s,rows,[295,354,288,190],74,162,65);
    text(s,"各群12枚。たわみ誤差の増加は群平均で0.52～0.76ポイント。個別には48条件のうち6条件で1ポイントを超え、最大1.30ポイントだった。",74,538,1128,110,27);
  } else {
    text(s,"24枚の形状はすべて学習から外す。穴の配置が訓練範囲内か外か、荷重角度が範囲内か外かを掛け合わせ、4群をそれぞれ評価する。",72,144,1133,145,32);
    text(s,"判断に使うもの",73,325,325,70,32,teal,true);
    text(s,"応力誤差の差と形状単位の95%信頼区間。\nたわみ・エネルギーの誤差増加。\n独立した参照解と、失敗を含む全件の成績。",421,313,768,204,29);
    text(s,"開発試験の2形状は、この24形状に含めていない。",72,592,1140,64,25,muted);
  }
}
{
  if(comparisons){
    const s=slide("同じ教師で学んだAMBERと、荷重を入れ替えた場合を比較",pr);
    const rows=[["形状帯・荷重帯","AMBERとの差","95%信頼区間","荷重入替えの影響"]];
    for(const [k,name] of [["in_angle_in","範囲内・範囲内"],["in_angle_out","範囲内・範囲外"],["out_angle_in","範囲外・範囲内"],["out_angle_out","範囲外・範囲外"]]){
      const c=comparisons.groups[k], diff=c.amber_contrast.amber_minus_proposed_peak, swap=c.paired.swap_gain;
      rows.push([name,diff?pp(diff[0])+" pt":"保留",diff?pp(diff[1])+" ～ "+pp(diff[2]):"保留",swap?pp(swap[0])+" pt":"保留"]);
    }
    table(s,rows,[294,226,280,332],74,161,64);
    text(s,"AMBERとの差は「AMBERの応力誤差 − 一発予測の誤差」。入替えの影響は、同じ板で別の荷重向けに作ったメッシュを使うと誤差が何ポイント変わるかを表す。",74,518,1126,119,26);
  }
}
}
{
  if(design){
    const source="https://github.com/au-aii/meshb/pull/28";
    const s=slide("600秒で選んだ板は、応力の上限を守れたか",source);
    const last=design.decision_summary["600"];
    const methods=[["geometry","幾何ルール"],["amr10","応力向けAMR"],["learned","一発予測"]];
    const rows=[["手法","評価案数の範囲","合格","違反","判定保留","推薦なし"]];
    for(const [key,label] of methods){
      const n=[0,1,2].map(i=>design.decisions[i+"_"+key]["600"].n_evaluated);
      const c=last.status_counts[key];
      rows.push([label,Math.min(...n)+" ～ "+Math.max(...n),String(c.feasible),String(c.violated),String(c.uncertain),String(c.no_recommendation)]);
    }
    table(s,rows,[246,273,135,135,164,176],74,152,66);
    const pair=last.paired_feasible_mass.amr10, ds=pair.differences.map(x=>x.baseline_minus_learned_mass);
    text(s,"各手法は3系列それぞれで最も軽い板を推薦。2方向の荷重で、独立した高精度解析がともに最大応力0.154以下と確認した案を合格とした。",74,437,1128,100,26);
    text(s,ds.length?"AMRと一発予測がともに合格した"+ds.length+"組の平均質量差（AMR − 一発予測）は"+(ds.reduce((a,b)=>a+b,0)/ds.length).toFixed(5)+"。":"AMRと一発予測の両方が合格した組は0件。2手法が選んだ板の質量差は評価できなかった。",74,551,1128,105,26,teal,true);

    const t=slide("同じ精度に何秒で届くか、準備費を回収できるか",source);
    const tr=[["手法","精度に届いた設計","比較できた組","平均節約時間","回収件数"]];
    for(const [key,label] of methods){
      const reached=[0,1,2].flatMap(i=>Object.values(design.matched_accuracy[i+"_"+key])).filter(r=>r.status==="reached").length;
      const r=design.recovery[key];
      tr.push([label,reached+" / 6",r?r.n_matched+" / 6":"基準",r&&r.mean_saving!=null?r.mean_saving.toFixed(1)+" 秒":"—",r&&r.payback!=null?String(r.payback):"—"]);
    }
    table(t,tr,[236,285,207,218,185],74,151,65);
    text(t,"節約時間は、両者が基準に届いた板で、起動後の所要時間を比較した値。誤差の上限は応力10%、たわみ10%、エネルギー2%。",74,439,1127,109,25);
    text(t,"教師生成・学習・開発判定の測定時間の合計は"+(design.preparation.serial_sum_seconds/3600).toFixed(2)+"時間。回収件数は6組すべてで到達時間を比較でき、平均の節約時間が正の場合に算出した。",74,553,1127,108,25,teal,true);
    if(extension && Object.values(extension.cases).some(group=>Object.values(group).some(row=>
          row.original_status==="budget_ceiling" || row.original_status==="reference_sensitive"))){
      const extra=slide("未到達だった設計を、8万要素まで追う", "https://github.com/au-aii/meshb/issues/20#issuecomment-7253153988");
      const erows=[["手法","2万で到達","8万までに到達","平均節約時間","回収件数"]];
      for(const [key,label] of methods){
        const cases=[0,1,2].flatMap(i=>Object.values(extension.cases[i+"_"+key]));
        const r=extension.recovery[key];
        erows.push([label,cases.filter(row=>row.original_status==="reached").length+" / 6",
          cases.filter(row=>row.status==="reached").length+" / 6",r&&r.mean_saving!=null?r.mean_saving.toFixed(1)+" 秒":"—",r&&r.payback!=null?String(r.payback):"—"]);
      }
      table(extra,erows,[226,210,259,244,193],74,165,65);
      text(extra,"追加計算は2万要素で未到達だった手法・設計のみ。同じ荷重・参照解・許容誤差で4万、8万の順に試し、到達までに使った全予算の時間を合計した。",74,447,1127,103,26);
      const counts=extension.recovery;
      text(extra,"一発予測と到達時間を比較できたのは、幾何ルールで"+counts.geometry.n_matched+"/6組、AMRで"+counts.amr10.n_matched+"/6組。ダッシュは算出条件を満たさなかった項目。",74,561,1127,100,25,teal,true);
    }
  }
}
{
  if(f1 && comparisons && s2){
    const s=slide("未知の板でも、荷重に応じて要素を配分できた",goal+"\n"+pr);
    text(s,"分かったこと",70,157,300,59,31,teal,true);
    text(s,"10枚の訓練板から学んだ一発予測が、未使用24枚で応力向けAMRを上回った。教師の選び方だけを変えた比較でも改善が残った。",371,151,824,145,29,ink);
    text(s,"適用範囲",70,339,300,59,31,teal,true);
    text(s,"同じ材質、2個の貫通穴、既知の荷重をもつ板の静的な曲げ。たわみの許容幅は群平均で検証した。",371,330,824,114,28,ink);
    text(s,"次に確かめること",70,492,305,65,29,teal,true);
    text(s,design?"異なる形状・材料でも設計判断を再現できるか。ゲームへの適用には、実物との変形の一致とフレーム時間の実測が要る。":"設計では、選んだ板が応力上限を守るか、準備費を何回で回収できるか。ゲームでは、実物との変形の一致とフレーム時間。",371,485,824,137,27,ink);
  }else{
  const s=slide("設計での価値は、時間内に選べた部品で決まる",goal);
  text(s,"産業",73,153,180,67,35,teal,true);
  text(s,"同じ時間で、応力上限を守る軽い部品を選べるか。各手法が推薦した案を高精度解析で再判定し、教師作成と学習に費やした時間も含める。",278,150,917,154,30);
  text(s,"ゲーム",73,336,180,67,35,teal,true);
  text(s,"同じ物体を押す向きによって変形が変わる物理アセットへ。撮影形状への物性付与、手調整に要した制作時間、ゲーム中の応答速度は次の実験で測る。",278,330,918,155,30);
  text(s,"今回の対象は、物性が既知の静的な曲げ。動く世界を予測するモデルへの接続は、将来の研究課題。",73,547,1130,105,27,muted);
  }
}
await fs.mkdir(build,{recursive:true});
for (const [i,s] of paper.slides.items.entries()){
  const png=await paper.export({slide:s,format:"png",scale:1});
  await fs.writeFile(path.join(build,"slide-"+(i+1)+".png"),new Uint8Array(await png.arrayBuffer()));
}
await (await PresentationFile.exportPptx(paper)).save(path.join(build,"candidate.pptx"));
