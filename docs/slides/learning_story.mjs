import fs from "node:fs/promises";
import path from "node:path";
import {fileURLToPath} from "node:url";
import {execFileSync} from "node:child_process";

const base="https://github.com/au-aii/meshb/blob/47eda75/";
const model=base+"scripts/transfer_model3d.py";
const measured=base+"runs/holdout_f1/table.md";
const train=base+"runs/nonlinear_transfer/1103_0/";
const mint="#00756e", clay="#a74e2e", dark="#173c3d", grey="#496362";
const font="Yu Gothic";
const groups=["in_angle_in","in_angle_out","out_angle_in","out_angle_out"];
const labels=["内・内","内・外","外・内","外・外"];
const pct=n=>(100*n).toFixed(2);

export async function learningStory({paper,slide,text,table,figure,read,checkout,build,summary,n3,s1,s2,timedDir}){
  const assets=path.join(build,"learning-figures");
  execFileSync(process.env.MESHB_PYTHON || "python",[
    fileURLToPath(new URL("./plot_learning_example.py",import.meta.url)),checkout,assets
  ],{stdio:"inherit"});
  const image=async(s,name,alt,x,y,w,h)=>s.images.add({
    blob:await fs.readFile(path.join(assets,name)),contentType:"image/png",alt,fit:"contain",
    position:{left:x,top:y,width:w,height:h}});
  function panel(s,tag,body,x,y,w,h=98){
    text(s,tag,x,y,w,44,27,mint,true);
    text(s,body,x,y+49,w,h,24,dark);
  }
  function rule(s,x,y,w){
    s.shapes.add({geometry:"rect",position:{left:x,top:y,width:w,height:2},fill:"#c5d9d5",line:{fill:"none",width:0}});
  }
  const axis={textStyle:{typeface:font,fontSize:17,fill:grey},line:{fill:"#839d99",width:1}};
  const grid={style:"solid",fill:"#d7e3df",width:1};
  const axisTitle=text=>({text,textStyle:{typeface:font,fontSize:18,fill:dark}});
  const notes=(body,...sources)=>[body,...sources].join("\n");
  const history={};
  for(const label of ["amr","improved"]){
    const logs=await Promise.all([0,1,2].map(i=>read("transfer_s2/"+label+"_"+i+"/training.json")));
    if(logs.some((v,i)=>v.history.length!==48||v.config.seed!==i||v.config.teacher!==label||Object.keys(v.config.training).length!==20)){
      throw new Error("Unexpected S2 training log");
    }
    history[label]={logs,mean:logs[0].history.map((_,e)=>logs.reduce((sum,row)=>sum+row.history[e],0)/3)};
  }
  const records=groups.map(k=>summary.groups[k]);
  const method=(key,metric)=>records.map(g=>g.methods[key].errors[metric][0]);
  const lohi=vals=>Math.min(...vals).toFixed(2)+"～"+Math.max(...vals).toFixed(2);
  const input=await read("nonlinear_transfer/1103_0/data.json");
  const fold=await read("transfer_updates/folds/1103/training.json");
  const ref=await read("nonlinear_transfer/1103_0/reference.json");
  const step=(await read("transfer_updates/1103_0/update.json")).steps[0];
  const chosen=input.candidates[input.best];
  const high=ref.solves[String(ref.ref_levels.at(-1))];
  const ePeak=row=>Math.abs(row.peak/high.peak-1);
  const eg=n3.cases["1103_0"].improved;
  if(Math.abs(ePeak(chosen)-eg.teacher_errors.peak)>1e-10)throw new Error("Teacher evidence differs");

  {
    const s=slide(null,notes("実メッシュは教師例1103の第1荷重。メッシュ面の陰影は形状表示用で、応力分布を表さない。",train+"data.json",measured));
    text(s,"3次元非線形有限要素解析",64,70,660,54,27,mint,true);
    text(s,"荷重に応じた\nメッシュサイズの学習",62,160,680,185,56,dark,true);
    text(s,"穴周りの応力と、板全体のたわみを\n同じ要素数でどこまで捉えられるか",66,370,640,114,32,grey);
    await image(s,"plate.png","採点教師が選んだ板1103の実メッシュを四面体の外表面から表示",682,126,557,387);
    text(s,"教師例の実メッシュ　4,797四面体",730,508,500,40,21,grey);
    rule(s,66,588,1145);
    text(s,"meshb   ／   2026年11月29日",66,614,620,46,23,grey);
  }
  {
    const s=slide("同じ板でも、荷重によって最大応力の位置が変わる",notes(
      "登録済みの最終試験の先頭の板500100。二つの荷重は面内角と板厚方向の傾きがともに異なる。これらの違いのうちどれが原因かをこの例だけで分離することはできない。",base+"runs/holdout_f1/registered_plate.png","https://arxiv.org/abs/2505.23663","https://arxiv.org/abs/2607.08798"));
    await figure(s,"holdout_f1/registered_plate.png","同一形状の2荷重の参照応力と学習メッシュを表示。十字は穴周辺の最大応力位置",52,135,780,455);
    panel(s,"対象","左端を固定した2穴の厚板。右端に傾いた荷重を加え、既知の超弾性材料の曲げを解く。",842,151,370,126);
    panel(s,"研究の問い","要素を穴の縁に集めつつ、たわみも保つ配置を、解析前に形状と荷重から選べるか。",842,353,370,132);
    text(s,"左列は高精度解析。最大応力点は第1荷重で下面、第2荷重で上面に現れた。右列は一発予測から生成したメッシュ。",66,590,1140,74,24,grey);
  }
  {
    const s=slide("何を教師にすると、同じモデルで応力を正確に解けるか",notes(
      "LAMGは粗い解析解を利用し、AMBERは専門家のメッシュを反復予測で再現する。本研究では学習器を固定して教師の作り方を比較する。AMBERの公開実装も同じ20個の採点教師メッシュで再学習した。","https://arxiv.org/abs/2505.20457","https://arxiv.org/abs/2505.23663",measured));
    text(s,"先行研究",66,166,502,54,30,mint,true);
    text(s,"LAMGは粗い解析解を使って、次のメッシュの細かさを予測する。",66,236,505,122,26,dark);
    text(s,"AMBERは専門家のメッシュを教師に、局所的な細かさを段階的に予測する。",66,385,505,115,26,dark);
    text(s,"今回の対照実験",649,166,548,54,30,mint,true);
    text(s,"教師Aは、応力を解きながらメッシュを細かくする適応細分化（AMR）の結果。",649,236,536,122,26,dark);
    text(s,"教師Bは、有限要素解析（FEM）で候補を採点し、応力とたわみの両方を考えて選んだメッシュのサイズ場。",649,385,544,134,26,dark);
    rule(s,66,551,1144);
    text(s,"形状・荷重・モデル・要素数をそろえ、教師の選び方が未知の板での最大応力誤差をどれだけ変えるかを測る。",66,571,1144,83,26,mint,true);
  }
  {
    const s=slide("教師とモデルの出力を、同じ板の断面で見る",notes(
      "板1103の第1荷重。入力は2穴の中心と半径、荷重の面内角・板厚方向角。例示予測は同一板の両荷重を除いた7形状14条件の開発用モデル（seed 0）。中央はこの板自身のFEM採点教師。配列は固体領域で対数辺長を平均中心化。",train+"labels.npz",base+"runs/transfer_updates/folds/1103/training.json",base+"runs/transfer_updates/1103_0/update.json"));
    const xs=[60,454,850];
    ["入力   板の形状と荷重","教師   採点で選んだサイズ場","予測   モデルが出したサイズ場"].forEach((v,i)=>text(s,v,xs[i],145,377,63,25,i===1?clay:mint,true));
    await image(s,"sample.png","左は板と荷重の面内成分。教師・予測は下面に最も近い同じ格子層の相対対数辺長、色軸を共有",54,215,1174,257);
    text(s,"穴2個の中心・半径と荷重2角。\n板1103、面内 +15°、傾き +25°。",61,481,366,90,22,dark);
    text(s,"色は相対的な辺長の対数。紫ほど細かく、黄ほど粗い。両図とも下面に近い同じ層（z = 0.0167）。",454,470,752,93,22,dark);
    rule(s,61,578,1146);
    const leftOut=new Set(Object.keys(fold.config.training).map(key=>key.split("_")[0])).size;
    text(s,"右は板1103を訓練から外し、別の"+leftOut+"形状で学習した開発例。予測で作った"+step.elements.toLocaleString("en-US")+"要素のメッシュで、最大応力の誤差は"+pct(ePeak(step))+"%。",61,596,1150,75,24,mint,true);
  }
  {
    const s=slide("形状と荷重の組ごとに12候補を解き、教師を選ぶ",notes(
      "AMRは回復型適応細分化を6回実施。重み3・10のうち参照ピーク誤差の小さいものを基準にする。候補は穴縁のパッチ幅2×局所強度3×曲げ強度2。許容域でAMRのピーク誤差を下回る候補がないときはAMRを保持する。",base+"scripts/transfer_data3d.py",base+"scripts/bend_teacher3d.py",train+"data.json"));
    [["1","応力向けAMRで穴の縁の集中点を探す。",155],
     ["2","穴の縁・固定端・板の外層に配る要素の割合を変え、12通りをFEMで解く。",257],
     ["3","たわみとエネルギーの誤差増を各1ポイント以内に抑え、最大応力誤差が最小の候補を選ぶ。",368]].forEach(([n,v,y])=>{
       text(s,n,67,y,42,44,28,mint,true);
       text(s,v,116,y-4,585,96,26,dark);
     });
    text(s,"改善候補がなければ、元のAMRのサイズ場を使う。",67,504,635,68,22,grey);
    const score=(metric,row)=>pct(row[metric])+"%";
    const tableRows=[["板1103・第1荷重","AMR","採点教師"],["四面体数",eg.matched_elements[0].toLocaleString("en-US"),eg.matched_elements[1].toLocaleString("en-US")],
      ...[["最大応力誤差","peak"],["たわみ誤差","tip"],["エネルギー誤差","energy"]].map(([label,metric])=>[label,score(metric,eg.strong_errors),score(metric,eg.teacher_errors)])];
    table(s,tableRows,[210,122,132],743,172,54);
    text(s,"選んだ3次元サイズ場を教師にする。\n高精度解は候補の採点に使う。",744,463,464,106,22,mint,true);
    rule(s,65,605,1142);
    text(s,"開発2形状・各2荷重で、従来の教師は2/4条件、改良教師は4/4条件で応力と全体応答の基準を満たした。",66,619,1142,61,22,grey);
  }
  {
    const s=slide("モデルは、過去のサイズ場をどの割合で混ぜるか学ぶ",notes(
      "8成分は各穴の中心x, yと半径r、荷重の面内角、板厚方向角の絶対値の差。実装の尺度で正規化して二乗する。各領域の8係数をsoftplusで正に制約し、負の距離のsoftmaxでテンプレートを混合。3領域の推定を空間的に滑らかに合成し、固体内の平均を引く。",model));
    text(s,"穴の位置と半径をそろえる",65,155,570,53,30,mint,true);
    text(s,"訓練した10形状・20荷重条件のサイズ場を保持。新しい板に各穴を位置合わせし、荷重の傾きの符号が逆なら厚み方向を反転する。",65,222,565,151,26,dark);
    await image(s,"zones.png","背景と各穴の寄与が位置に応じて滑らかに変わる。実装の3領域の混合重み",66,395,535,187);
    text(s,"淡色が背景、緑と橙が各穴の近傍。",67,589,560,44,21,grey);
    text(s,"3領域 × 8成分 ＝ 24個の学習係数",660,155,555,65,29,mint,true);
    text(s,"2穴の位置・半径と荷重角の差を使い、領域ごとに似た訓練例の比重を大きくする。",660,250,548,132,26,dark);
    text(s,"出力は 12 × 32 × 64 格子の相対対数辺長。",660,413,548,98,29,dark,true);
    text(s,"Gmshが全体倍率を調整して四面体を生成し、その上でFEMが応力と変位を解く。",660,524,548,100,23,grey);
  }
  {
    const s=slide("損失関数は、教師と予測のサイズ場の重み付き二乗誤差",notes(
      "格子iでs_i=log(h_i)−mean_solid(log h)。w_i=M_i(1+3c_i)、c_i=max_j exp(−(max(dist_j,0)/(2r_j))²)。1訓練例ごとの重み付きMSEを最小化する。モデルの訓練例のライブラリには同じ板の両荷重を含めない。",model,base+"meshb3d/sizing.py"));
    text(s,"L  =  Σᵢ wᵢ (予測値ᵢ − 教師値ᵢ)²  /  Σᵢ wᵢ",66,159,1160,86,41,mint,true);
    rule(s,68,275,1140);
    text(s,"何のずれを小さくするか",68,306,640,53,28,dark,true);
    text(s,"各格子点の対数辺長から、板の固体部分の平均を引く。教師も予測も同じ基準にそろえ、細かくする場所のずれを測る。",68,382,602,136,26,dark);
    text(s,"穴の内部の重みは0。固体は遠方で約1、穴の縁で最大4となる。",69,543,608,89,24,grey);
    await image(s,"loss_weights.png","板1103の実際の格子と穴位置から計算した重みw。白抜き部分はマスク外",699,326,496,286);
    text(s,"板1103で学習損失に使う重み wᵢ",704,616,501,44,21,grey);
  }
  {
    const s=slide("48エポックの訓練で、どちらの教師にも近づいた",notes(
      "最終採用ラウンドS2。各エポックのhistoryは20例の逐次更新時のlossを平均した値。図はseed 0,1,2のさらに平均。エポック別の検証損失や応力誤差は記録されていない。異なる教師を模倣するlossの絶対値は汎化性能の順位にならない。",model,...["amr","improved"].flatMap(k=>[0,1,2].map(i=>base+"runs/transfer_s2/"+k+"_"+i+"/training.json"))));
    const scaled=k=>history[k].mean.map(v=>Number((1000*v).toFixed(9)));
    const epochs=Array.from({length:48},(_,i)=>i+1);
    s.charts.add("scatter",{position:{left:58,top:158,width:737,height:403},scatterOptions:{style:"line"},hasLegend:false,
      series:[["amr","AMR教師",clay],["improved","採点教師",mint]].map(([k,name,color])=>({name,xValues:epochs,values:scaled(k),line:{fill:color,width:4},marker:{symbol:"none"}})),
      xAxis:{...axis,title:axisTitle("エポック"),min:0,max:50,majorUnit:10,numberFormatCode:"0"},
      yAxis:{...axis,title:axisTitle("重み付きMSE（×10⁻³）"),min:4,max:10,majorUnit:1,numberFormatCode:"0",majorGridlines:grid}});
    [["improved","採点教師",mint],["amr","AMR教師",clay]].forEach(([k,name,color],i)=>{
      const vals=history[k].mean;
      text(s,name,824,157+i*116,365,43,24,color,true);
      text(s,vals[0].toFixed(5)+" から "+vals.at(-1).toFixed(5),824,200+i*116,385,61,29,dark,true);
    });
    text(s,"Adam、学習率0.025。20条件を各1回更新した訓練損失の3シード平均。エポック別の検証損失は未記録。",824,393,380,156,22,grey);
    rule(s,64,582,1144);
    text(s,"教師ごとに正解の場が異なる。新しい板への効果は、予測メッシュを実際に解き、独立した参照解と比較して判定する。",65,602,1144,76,25,mint,true);
  }
  {
    const s=slide("学習・モデル選択・最終試験は、板ごとに分けた",notes(
      "S1は8形状16条件、S2は10形状20条件。訓練内の予測から2回適応更新した16条件はいずれも採点基準を満たさず更新なし。難しい形状の近傍2枚を加えた。主試験は未使用24形状を穴位置で2群、各板に訓練荷重角帯内外を1つずつ。4群各12形状。",base+"runs/holdout_f1/freeze.json",base+"runs/transfer_s2/results.json",base+"scripts/holdout3d.py"));
    [["訓練","10形状","2荷重ずつ、計20条件で教師場を作成。AMR教師と採点教師の両群で同じ板を使った。"],
     ["開発・選択","2形状","4条件で初回と追加学習後を比較。開発成績の高かった10形状のモデルを固定した。"],
     ["最終試験","24形状","各板に角度帯内・外の2荷重。穴配置の範囲内・外と掛け合わせた4群で評価。"]].forEach(([label,n,desc],i)=>{
       const x=66+396*i;
       text(s,label,x,159,360,48,27,grey);
       text(s,n,x,222,366,97,58,mint,true);
       text(s,desc,x,338,357,159,26,dark);
     });
    rule(s,65,532,1140);
    text(s,"全手法は5,000四面体 ±5%。穴周りの最大応力・先端変位・ひずみエネルギーを独立した二次要素解と比較する。",66,553,1142,107,27,dark,true);
  }
  {
    const s=slide("最大応力誤差は、未使用板の4群で平均11～14ポイント減少",notes(
      "強い応力向けAMRは各条件で重み3と10の良い方。各板で3シードの平均を取り、各群12形状を単位に2万回の対応ブートストラップ。95%区間は穴・荷重条件の各群内。基準は参照変動閾値を引いた改善の下限が正、各シードと粗参照でも改善、変位・エネルギーの平均悪化は各1ポイント以内など。",measured));
    const rows=[["穴配置・荷重角","AMR誤差","提案誤差","改善幅［95%信頼区間］","たわみ誤差増"]];
    records.forEach((r,i)=>{const g=r.paired.gain;rows.push([labels[i],pct(r.methods.strong_amr.errors.peak[0])+"%",pct(r.methods.student_improved.errors.peak[0])+"%",pct(g[0])+"  ["+pct(g[1])+", "+pct(g[2])+"]",pct(r.paired.tip_penalty[0])]);});
    table(s,rows,[214,165,165,337,251],73,159,66);
    text(s,"内・外は訓練範囲の内側・外側。改善幅と誤差増の単位はパーセントポイント。各群12形状。",73,503,1129,54,21,grey);
    text(s,"たわみ誤差の増加は群平均0.52～0.76ポイント。個別には48条件のうち6条件が1ポイントを超え、最大は1.30ポイントだった。",73,571,1129,88,25,mint,true);
  }
  {
    const s=slide("教師だけを替えても、最終試験の応力誤差は下がる",notes(
      "訓練入力・10形状・学習器・最適化を固定した対照。AMBERは同じ20個の採点教師メッシュで3シード再学習。棒は各群12形状、各形状でシード平均。実際の荷重で別荷重用のメッシュを解く対照も実施した。",measured,base+"runs/amber_fit_s2/results.json"));
    const series=[["student_amr","AMR教師で学習",clay],["amber","AMBER（採点教師）","#7496aa"],["student_improved","提案（採点教師）",mint]];
    s.charts.add("bar",{position:{left:58,top:159,width:753,height:393},categories:labels,
      hasLegend:true,legend:{position:"bottom",textStyle:{typeface:font,fontSize:17,fill:dark}},
      barOptions:{direction:"column",grouping:"clustered",gapWidth:75},
      series:series.map(([key,name,color])=>({name,values:method(key,"peak").map(v=>Number((100*v).toFixed(9))),fill:color})),
      xAxis:{...axis},yAxis:{...axis,min:0,max:25,majorUnit:5,numberFormatCode:"0",title:axisTitle("最大応力の相対誤差（%）"),majorGridlines:grid}});
    panel(s,"同じモデルで教師を比較","採点教師を使うと、AMR教師で学んだ場合より誤差が"+lohi(records.map(r=>100*r.paired.label_gain[0]))+"ポイント小さい。",839,149,372,127);
    panel(s,"外部の学習法とも比較","同じ教師で学んだAMBERとの差は3.71～10.10ポイント。個別ではAMBERが48条件中2条件で上回った。",839,361,372,152);
    rule(s,64,579,1140);
    text(s,"同じ板で荷重を入れ替え、別の荷重向けに予測したメッシュを使うと、応力誤差が平均8.31～9.68ポイント増えた。",66,598,1140,77,25,grey);
  }
  if(timedDir){
    const methods=[["geometry","幾何ルール"],["amr10","応力向けAMR"],["learned","一発予測"]];
    const rows=[["手法","系列1","系列2","系列3"]];
    for(const [key,name] of methods){
      const counts=await Promise.all([0,1,2].map(async i=>{
        const r=JSON.parse(await fs.readFile(path.join(timedDir,String(i),key,"result.json"),"utf8"));
        if(r.config.series!==i || r.config.method!==key)throw new Error("Unmatched design timing");
        return String(r.choices["600"].n_evaluated);
      }));
      rows.push([name,...counts]);
    }
    const s=slide("600秒で、一発予測は137～138案を解析できた",notes(
      "3つの同一候補列を各手法がそれぞれ順に評価した。各設計は2荷重。60/180/600秒の推薦をトレースから検算した。ここで示すのは処理件数で、実現可能性や質量優位は独立参照待ち。","https://github.com/au-aii/meshb/tree/753ded9/runs/design_d1/timed"));
    text(s,"600秒以内に2方向の荷重を評価し終えた設計案数",70,149,1150,53,26,grey);
    table(s,rows,[348,251,251,282],73,225,67);
    text(s,"一発予測はAMRの約6.9倍の案を評価した。幾何ルールと一発予測が選んだ板は、3系列・3時点のすべてで一致した。応力上限を守るかは独立解析で判定する。",74,548,1125,101,27,dark,true);
  }
}
