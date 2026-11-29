// Usage: node build_transfer_report.mjs <#7 checkout> <empty build directory>.
import fs from "node:fs/promises";
import path from "node:path";
import {createRequire} from "node:module";
import {pathToFileURL} from "node:url";

const [checkout, build] = process.argv.slice(2);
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

{
  const s=slide(null,goal+"\n"+s1ref);
  s.background.fill=ink;
  text(s,"穴の応力も、板のたわみも\n少ない要素で正確に解けるか",72,113,1140,220,61,"#FFFFFF",true);
  text(s,"有限要素解析の採点から、荷重に合わせたメッシュを学ぶ",75,397,1110,105,33,pale);
  text(s,"meshb　研究発表　2026年11月29日",76,610,1080,51,23,"#DCEDE9");
}
{
  const s=slide("力を加える向きで、危険な場所が動く",goal+"\nhttps://github.com/au-aii/meshb/blob/dcce5b2/runs/nonlinear_n2/1101_0/reference.json");
  await figure(s,"nonlinear_n2/load_response.png","同じ部品に二方向の荷重を加えたときの応力最大位置。上面図と側面図。",63,152,676,410);
  text(s,"左端を固定し、右端に力を加える。板厚方向の力が逆になると、最大応力の位置は同じ穴の下面近くから上面へ移った。",758,163,446,230,30,ink,true);
  text(s,"この位置と最大応力を、板全体のたわみも保ちながら求めたい。",759,415,440,150,28,teal);
  text(s,"最大位置の板厚方向座標は0.008と0.400。図は同じ板・同じ大きさの荷重での解析結果。",70,604,1140,75,22,muted);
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
    text(s,"各群12枚。改善幅は有効例の平均。形状ごとに3シードをまとめ、参照解の変動を上回るかを対比較の信頼区間で判定した。",74,538,1128,110,27);
  } else {
    text(s,"24枚の形状はすべて学習から外す。穴の配置が訓練範囲内か外か、荷重角度が範囲内か外かを掛け合わせ、4群をそれぞれ評価する。",72,144,1133,145,32);
    text(s,"判断に使うもの",73,325,325,70,32,teal,true);
    text(s,"応力誤差の差と形状単位の95%信頼区間。\nたわみ・エネルギーの誤差増加。\n独立した参照解と、失敗を含む全件の成績。",421,313,768,204,29);
    text(s,"開発試験の2形状は、この24形状に含めていない。",72,592,1140,64,25,muted);
  }
}
{
  const s=slide("設計での価値は、時間内に選べた部品で決まる",goal);
  text(s,"産業",73,153,180,67,35,teal,true);
  text(s,"同じ時間で、応力上限を守る軽い部品を選べるか。各手法が推薦した案を高精度解析で再判定し、教師作成と学習に費やした時間も含める。",278,150,917,154,30);
  text(s,"ゲーム",73,336,180,67,35,teal,true);
  text(s,"同じ物体を押す向きによって変形が変わる物理アセットへ。撮影形状への物性付与、手調整に要した制作時間、ゲーム中の応答速度は次の実験で測る。",278,330,918,155,30);
  text(s,"今回の対象は、物性が既知の静的な曲げ。動く世界を予測するモデルへの接続は、将来の研究課題。",73,547,1130,105,27,muted);
}
await fs.mkdir(build,{recursive:true});
for (const [i,s] of paper.slides.items.entries()){
  const png=await paper.export({slide:s,format:"png",scale:1});
  await fs.writeFile(path.join(build,"slide-"+(i+1)+".png"),new Uint8Array(await png.arrayBuffer()));
}
await (await PresentationFile.exportPptx(paper)).save(path.join(build,"candidate.pptx"));
