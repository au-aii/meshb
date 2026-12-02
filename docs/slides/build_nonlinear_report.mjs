// Pass the #19 checkout and an empty build directory. Requires @oai/artifact-tool.
import fs from "node:fs/promises";
import path from "node:path";
import { createRequire } from "node:module";
import { pathToFileURL } from "node:url";

const [checkout, build] = process.argv.slice(2);
if (!checkout || !build) throw new Error("Usage: node build_nonlinear_report.mjs <#19 checkout> <build directory>");
const require = createRequire(import.meta.url);
const { Presentation, PresentationFile } = await import(pathToFileURL(require.resolve("@oai/artifact-tool")).href);
const read = async (file) => JSON.parse(await fs.readFile(file, "utf8"));
const root = path.join(checkout, "runs", "nonlinear_n2");
const results = await read(path.join(root, "results.json"));
if (results.n_passed !== 2 || results.n_cases !== 4) throw new Error("This report describes the frozen N2 study.");
const refs = "https://github.com/au-aii/meshb/blob/dcce5b2/runs/nonlinear_n2/";
const linearRef = "https://github.com/au-aii/meshb/blob/2fde9bd/runs/reference3d_r4b/pilot_summary.json";
const goal = "https://github.com/au-aii/meshb/issues/23";
const paper = Presentation.create({slideSize:{width:1280,height:720}});
const font = "Yu Gothic";
const ink = "#173337", teal = "#006E72", muted = "#405D60";
const pct = (v) => (100*v).toFixed(2);
function text(slide, value, x, y, w, h, size, options = {}) {
  const shape = slide.shapes.add({geometry:"textbox", position:{left:x,top:y,width:w,height:h},
    fill:"none",line:{fill:"none",width:0}});
  shape.text = value;
  shape.text.style = {typeface:font,fontSize:size,bold:options.bold ?? false,color:options.color ?? ink,
    insets:{left:0,right:0,top:0,bottom:0},verticalAlignment:"middle",wrap:"square"};
}
function slide(title, notes) {
  const s = paper.slides.add();
  s.background.fill = "#FFFFFF";
  s.speakerNotes.text = notes;
  if (title) text(s,title,70,47,1140,84,44,{bold:true});
  return s;
}
function table(slide, rows, widths, pos, height=65) {
  const t = slide.tables.add({rows:rows.length,columns:widths.length,left:pos[0],top:pos[1],
    width:widths.reduce((a,b)=>a+b,0),height:height*rows.length,columnWidths:widths,values:rows});
  t.borders.assign({style:"solid",fill:"#B8C8C7",width:1});
  for (let r=0;r<rows.length;r++) {
    t.rows[r].height=height;
    for (let c=0;c<widths.length;c++) {
      const cell=t.getCell(r,c);
      cell.fill=r===0 ? "#E3F0ED" : "#FFFFFF";
      cell.text.style={typeface:font,fontSize:25,bold:r===0,color:r===0?teal:ink};
    }
  }
}

{
  const s=slide(null,goal);
  s.background.fill=ink;
  text(s,"穴あき厚板の曲げを\n少ない要素で正確に解けるか",72,157,1140,205,61,{bold:true,color:"#FFFFFF"});
  text(s,"有限要素解析で学習用メッシュを選ぶ実験",75,416,1115,80,34,{color:"#B4E2D8"});
  text(s,"meshb 研究報告　2026年11月29日",75,620,980,50,24,{color:"#D7E8E5"});
}
{
  const s=slide("荷重で変わる応力の集中位置",refs+"1101_0/reference.json\n"+refs+"1101_1/reference.json");
  s.images.add({blob:await fs.readFile(path.join(root,"load_response.png")),contentType:"image/png",
    alt:"板Aを上下に曲げ分けると、同じ穴の最大応力位置が下面近くから上面へ移る。",fit:"contain",
    position:{left:66,top:157,width:665,height:405}});
  text(s,"板を上下に曲げ分けると、最大応力の位置が同じ穴の下面近くから上面へ移った。",765,174,440,205,32,{bold:true,color:teal});
  text(s,"左端を固定し、右端に力を加えた。\n板厚は0.4。最大位置の高さは\n0.008と0.400だった。",765,414,446,180,26);
  text(s,"上は板を上から、下は側面から見た図。丸と十字は各荷重での最大位置。",72,619,1140,54,22,{color:muted});
}
{
  const s=slide("線形の厚板で、採点に使う答えを確かめた",linearRef+"\nhttps://github.com/au-aii/meshb/pull/24");
  text(s,"曲面を表現できる二次要素でメッシュを細かくし、4つの評価形状で応力の値と位置が安定することを確認した。",72,155,1125,115,30);
  const linear=await read(path.join(checkout,"runs/reference3d_r4b/pilot_summary.json"));
  const values=Object.entries(linear).filter(([k])=>["test","ood"].includes(k)).map(([k,v])=>{
    const err=v.metrics.qoi_err.mean_errors;
    const models=[err.model0,err.model1,err.model2];
    return [k==="test"?"丸穴（2形状）":"切り欠き（2形状）",pct(err.stress_amr)+"%",pct(Math.min(...models))+"–"+pct(Math.max(...models))+"%"];
  });
  table(s,[["評価対象","応力向けAMR","一発予測（3シード）"],...values],[348,344,440],[72,305]);
  text(s,"最大応力の相対誤差。線形では、どちらの組でも一発予測に誤差が多く残った。",72,558,1130,93,26,{color:muted});
}
{
  const s=slide("非線形の厚板では、教師候補をどう採点したか",refs+"results.json\nhttps://github.com/au-aii/meshb/blob/dcce5b2/experiments/LOG.md");
  const rows=[
    ["実験対象","丸穴が二つある厚板を2個体用意し、それぞれに2方向の荷重を加えた。"],
    ["比較方法","各条件で約5,000要素（±5%）。応力向けAMRの重みを2通り試し、精度が良い方と探索した12候補を比べた。"],
    ["合格条件","応力誤差の改善は2ポイントと参照変動の2倍をともに超える。先端変位とエネルギーの誤差悪化は各1ポイント以内。"]
  ];
  for (const [i,[label,copy]] of rows.entries()) {
    const y=158+i*143;
    text(s,label,72,y,245,85,32,{bold:true,color:teal});
    text(s,copy,335,y,863,114,28);
  }
  text(s,"4条件中3条件以上で通過すれば、未知形状での学習実験へ進む。",72,601,1140,77,28,{bold:true});
}
{
  const s=slide("事前に定めた改善幅を超えたのは4条件中2条件",refs+"results.json");
  const rows=Object.entries(results.cases).map(([id,v])=>{
    const [seed,dir]=id.split("_");
    return [(seed==="1101"?"板A":"板B")+"・方向"+(Number(dir)+1),pct(v.strong_errors.peak)+"%",pct(v.teacher_errors.peak)+"%",pct(v.peak_gain),pct(v.threshold),v.passed?"合格":"未達"];
  });
  table(s,[["開発条件","応力向けAMR","探索教師","改善幅","必要幅","判定"],...rows],[200,216,191,160,160,190],[72,181],65);
  text(s,"AMRと教師は最大応力の相対誤差。改善幅と必要幅の単位はパーセントポイント。",72,537,1136,67,24,{color:muted});
  text(s,"同じ板への荷重違いを含むため、独立な形状は2個体。",72,611,1136,56,24,{color:muted});
}
{
  const s=slide("板Bでは、応力の改善にたわみの誤差が伴った",refs+"1102_0/teacher.json\n"+refs+"1102_1/teacher.json");
  const rows=[];
  for (const [id, v] of Object.entries(results.cases).filter(([id])=>id.startsWith("1102_"))) {
    const e=(await read(path.join(root,id,"teacher.json"))).decision.errors;
    const best=Object.values(e).reduce((a,b)=>a.peak<b.peak?a:b);
    const b=e[v.strong];
    rows.push(["方向"+(Number(id.slice(-1))+1),pct(b.peak-best.peak),pct(best.tip-b.tip)]);
  }
  text(s,"最大応力だけを最もよく再現した候補を取り出すと、どちらの荷重でも先端変位の誤差が許容幅を超えた。",72,157,1135,112,30);
  table(s,[["板Bの荷重","応力誤差の減少幅","先端変位誤差の増加幅"],...rows],[255,414,445],[72,310]);
  text(s,"単位はパーセントポイント。先端変位誤差の許容悪化は1.00ポイント。",72,555,1120,80,25,{color:muted});
}
{
  const s=slide("設計とゲームで、何ができれば価値があるか",goal);
  text(s,"産業設計",72,160,225,72,35,{bold:true,color:teal});
  text(s,"同じ時間で、応力上限を守る軽い部品を選べるか。各手法の推薦案を高精度な解析で再採点し、教師を作る時間も含めて比べる。",333,158,864,142,30);
  text(s,"ゲーム制作",72,330,225,72,35,{bold:true,color:teal});
  text(s,"一つの物体に、押す向きに応じた変形を持たせられるか。制作時間や操作中の応答速度は、ゲームの実行環境で測る。",333,328,864,142,30);
  text(s,"次の研究候補は、穴の周りと板全体の曲げを同時に考慮する教師の検証。未知形状での一発予測と設計時間の短縮は未実証。",72,536,1135,124,28,{bold:true});
}
await fs.mkdir(build,{recursive:true});
for (const [i,s] of paper.slides.items.entries()) {
  const png=await paper.export({slide:s,format:"png",scale:1});
  await fs.writeFile(path.join(build,"slide-"+(i+1)+".png"),new Uint8Array(await png.arrayBuffer()));
}
await (await PresentationFile.exportPptx(paper)).save(path.join(build,"candidate.pptx"));
