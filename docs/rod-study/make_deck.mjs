import fs from 'node:fs/promises';
import {constants as fsConstants} from 'node:fs';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {randomUUID} from 'node:crypto';

const workspace = path.dirname(fileURLToPath(import.meta.url));
const build = path.join(workspace, '.build');
await fs.mkdir(build, {recursive:true});
const helper = filename => pathToFileURL(path.join(process.env.PRESENTATIONS_SKILL_DIR, 'container_tools', filename)).href;
const {importRuntimeModule} = await import(helper('runtime_helpers.mjs'));
const {Presentation, PresentationFile} = await importRuntimeModule('@oai/artifact-tool');
const {defineLayoutSlot, fillLayoutSlot} = await import(helper('native_layout_slots.mjs'));
const {makeSpeakerNotesParagraphs, applyPresentationChartFont, finalizePresentation} = await import(helper('artifact_tool_utils.mjs'));

const font = 'Noto Sans JP';
const ink = '#172D37', muted = '#455E69', paper = '#FAFAF7', dark = '#202020';
const box = (left, top, width, height) => ({left, top, width, height});
const style = (size, color, bold = false) => ({
  typeface: font, fontSize: size + 'pt', bold, color, insets: {left: 0, top: 0, right: 0, bottom: 0},
  verticalAlignment: 'middle', alignment: 'left', wrap: 'none',
});
const deck = Presentation.create({slideSize: {width: 1280, height: 720}});
function layout(name) {
  const master = deck.masters.add(name + ' master');
  const pageLayout = deck.layouts.add(name);
  pageLayout.setParentLayoutId(master.id);
  return pageLayout;
}
function slot(pageLayout, type, name, index, position, textStyle) {
  return defineLayoutSlot(pageLayout, {type, name, index, position, style: textStyle});
}
function textBox(page, name, value, position, textStyle) {
  const shape = page.shapes.add({name, geometry: 'textbox', position, fill: 'none', line: {fill:'none', width:0}});
  shape.text = value;
  shape.text.style = textStyle;
  return shape;
}
function notes(page, cues, sources) {
  page.speakerNotes.text = makeSpeakerNotesParagraphs({cues, sources});
}
function table(page, values, widths, frame, rightAligned = []) {
  const rows = values.length, columns = values[0].length;
  const table = page.tables.add({rows, columns, ...frame, columnWidths: widths, values});
  table.styleOptions = {headerRow: false, bandedRows: false, firstColumn: false};
  for (let i = 0; i < rows; i++) {
    table.rows[i].height = frame.height / rows;
    for (let j = 0; j < columns; j++) {
      const cell = table.getCell(i, j);
      cell.fill = i === 0 ? '#244753' : i % 2 ? '#FFFFFF' : '#EFF3F2';
      cell.text.style = {...style(i === 0 ? 18 : 20, i === 0 ? '#FFFFFF' : ink, i === 0),
          alignment: rightAligned.includes(j) ? 'right' : 'left'};
      table.cells.block({row:i, column:j, rowCount:1, columnCount:1}).assign({
        margins:{left:20, right:20, top:6, bottom:6}, anchor:'center',
      });
    }
  }
  table.borders.assign({style:'solid', fill:'#D2DCD9', width:1});
  return table;
}

const coverLayout = layout('Cover');
const coverTitle = slot(coverLayout, 'title', 'Title', 0, box(60, 204, 490, 180), style(44, '#F8FAFA', true));
const cover = deck.slides.add({layoutId:coverLayout.id});
cover.background.fill = dark;
const preview = await fs.readFile(path.join(workspace, 'preview.png'));
cover.images.add({blob:preview, contentType:'image/png', alt:'組立状態のコネクティングロッドのCAD画像',
  fit:'cover', position:box(550, 0, 730, 720)});
fillLayoutSlot(cover, coverTitle, 'ロッド単体の\n自動メッシュ検証');
textBox(cover, 'Subtitle', '荷重方向を変えた3次元線形静解析', box(64, 401, 471, 54), style(20, '#D8E0DF'));
textBox(cover, 'Image caption', '図は組立状態。解析対象はロッド本体（Rod）のみ。', box(703, 640, 535, 36), style(13, '#D8E0DF'));
notes(cover, ['同じCAD形状を使い、メッシュの切り方で静解析の結果がどれだけ変わるかを調べます。'],
  ['FreeCADモデル cad/connecting-rod/connecting-rod.FCStd、組立画像 cad/connecting-rod/preview.png']);

const bodyLayout = layout('Study');
const bodyTitle = slot(bodyLayout, 'title', 'Title', 0, box(64, 50, 1152, 74), style(34, ink, true));
function body(title) {
  const slide = deck.slides.add({layoutId:bodyLayout.id});
  slide.background.fill = paper;
  fillLayoutSlot(slide, bodyTitle, title);
  return slide;
}
const readResult = async filename => JSON.parse(await fs.readFile(path.resolve(workspace, '../..', filename), 'utf8'));
if (process.argv.includes('--rod1')) {
  const reuseSource = 'runs/rod_reuse/results.json';
  const reuse = await readResult(reuseSource);
  const workflows = reuse.methods;
  const scores = reuse.assessment.scores;
  const worstGap = Math.max(...scores.map(row => row.B_minus_C_pp));
  const speedup = workflows.C.four_query_total_s / workflows.B.four_query_total_s;
  const focus = scores.find(row => row.angle === 7.5 && row.reference === 'P2');
  const stress = id => focus.methods[id].absolute_pct.web_p95_mpa;
  if (!reuse.assessment.B.reuse_candidate || reuse.assessment.A.reuse_candidate || scores.length !== 8 ||
    scores.some(row => Object.values(row.methods).some(m => m.score_pct !== m.absolute_pct.displacement_mm))) {
    throw new Error('Review fixed-mesh accuracy and speed decision.');
  }
  const timing = body('固定適応は精度基準を満たし、学習法の' + speedup.toFixed(2) + '倍高速');
  textBox(timing,'Subtitle','未見4方向で比較。固定適応は0°・90°の粗解から細かい方を選ぶ。学習法は事前に1回学習し、荷重ごとに予測・再メッシュ',
    box(64,120,1152,48),style(14.5,muted));
  const countLabel = n => n.toLocaleString('ja-JP');
  const cCounts = workflows.C.queries.map(q => q.mesh.elements);
  const modes = [
    ['A','一様メッシュを固定',countLabel(workflows.A.mesh.elements)],
    ['B','2方向から作った固定適応',countLabel(workflows.B.mesh.elements)],
    ['C','学習予測で毎回再メッシュ',countLabel(Math.min(...cCounts)) + '〜' + countLabel(Math.max(...cCounts))],
  ];
  table(timing,[['手法','実要素数','準備（秒）','4荷重（秒）','合計（秒）'],...modes.map(([id,name,count]) => [
    name,count,...['preparation_s','online_s','four_query_total_s'].map(key => workflows[id][key].toFixed(2)),
  ])],[373,244,173,176,186],box(64,183,1152,234),[1,2,3,4]);
  textBox(timing,'Registered comparison','4角度×2参照の全8件で、固定適応のスコア悪化は学習法に対し最大' + worstGap.toFixed(2) +
    'ポイント。許容1ポイント、総時間半分以下の両基準を達成。',
    box(64,431,1152,70),{...style(16,ink,true),wrap:'square'});
  const uniformFailures = scores.filter(row => row.angle === 7.5).map(row => row.A_minus_C_pp.toFixed(2));
  textBox(timing,'Uniform exception','固定一様は最速。ただし7.5°でスコアがP1参照で' + uniformFailures[0] +
    'ポイント、P2参照で' + uniformFailures[1] + 'ポイント悪化し、精度基準を超えました。',
    box(64,507,1152,55),{...style(15,ink),wrap:'square'});
  textBox(timing,'Score qualification','スコアは変位とウェブ応力P95のうち大きい方の誤差で、今回は全8件で変位が支配しました。\n応力単独では、7.5°のP2仮参照で固定適応' + stress('B').toFixed(2) +
    '%、学習法' + stress('C').toFixed(2) + '%。差は' + (stress('B')-stress('C')).toFixed(2) + 'ポイントです。',
    box(64,582,1152,82),style(15,muted));
  notes(timing,['固定する2手法はメッシュ生成と剛性行列の因数分解を最初に1回行います。学習法は荷重ごとに予測、再メッシュ、因数分解を行います。',
    '全手法が荷重ごとに変位と応力を計算します。4つの確認角度は7.5°、37.5°、52.5°、82.5°です。'],
    [reuseSource + '（methods.A/B/C の preparation_s、online_s、four_query_total_s）。','runs/rod_reuse/protocol.md（事前比較条件）。']);
}
const setup = body('ロッド単体の解析条件');
table(setup, [
  ['項目', '設定'],
  ['解析対象', 'CADのロッド本体（Rod）のみ'],
  ['ヤング率 E', '210,000 MPa'],
  ['ポアソン比 ν', '0.30'],
  ['静荷重', '小端の穴の内壁に合計 1,000 N を分布させる'],
  ['境界条件', '大端の穴の内壁を完全固定（人工的な境界条件）'],
  ['計時環境', 'Intel Core i7-14700KF、数値ライブラリは1スレッド'],
], [332, 820], box(64, 180, 1152, 420));
textBox(setup, 'Study scope', '実機エンジンの強度や疲労寿命の判定は、この解析の範囲外です。',
  box(64, 620, 1152, 52), style(18, muted));
notes(setup, ['実機への適用を検討する際は、ピンや軸受との接触、荷重の加わり方を別途評価する必要があります。'],
  ['本研究の解析条件（依頼者指定）。材料定数と固定・荷重条件は scripts/rod_solver.py、CADの構成部品は cad/connecting-rod/build.FCMacro を参照。']);

const boundary = body('荷重を加える面と応力を調べる範囲');
boundary.background.fill = '#FFFFFF';
textBox(boundary, 'Subtitle', '小端の内壁に力を加え、大端の内壁を固定し、中央の緑色の領域で応力を評価します',
  box(64, 125, 1152, 48), style(19, muted));
const boundaryImage = await fs.readFile(path.join(workspace, 'boundary.png'));
boundary.images.add({blob:boundaryImage, contentType:'image/png', fit:'contain',
  alt:'橙は小端の分布荷重面、青は大端の固定面、緑はウェブの応力評価領域',
  position:box(88, 185, 1104, 510)});
notes(boundary, ['ウェブの応力は、要素の重心が小端中心から長手方向に30〜105 mmの範囲にある材料で集計します。'],
  ['docs/rod-study/boundary.png（scripts/plot_rod_geometry.py）、scripts/rod_solver.py']);

const methods = {uniform:'均一', bore:'穴周りを細分', web:'ウェブを細分', blend:'穴とウェブを細分', adaptive:'適応細分'};
const officialSource = 'runs/rod1_final/results.json';
if (process.argv.includes('--rod1')) {
  const results = JSON.parse(await fs.readFile(path.resolve(workspace, '../..', officialSource), 'utf8'));
  const scores = Object.entries(results.dev_scores).sort((a, b) => a[1] - b[1]);
  if (scores.length !== Object.keys(methods).length || scores.some(([method, score]) =>
      !Object.hasOwn(methods, method) || !Number.isFinite(score)) || !Object.hasOwn(methods, results.chosen)) {
    throw new Error('Unexpected ROD1 result format: check method names and development scores.');
  }
  const development = body('0°と30°では適応細分の平均誤差が最小');
  textBox(development, 'Subtitle', '各条件で変位とウェブ応力の大きい方の誤差を採り、2角度と2つの要素数予算で平均',
    box(64, 125, 1152, 48), style(18, muted));
  const labels = scores.map(([method]) => methods[method]);
  const values = scores.map(([, value]) => Number((value / 100).toFixed(12)));
  const chart = development.charts.add('bar', {
    position:box(88, 201, 1104, 365), categories:labels,
    series:[{name:'平均誤差', categories:labels, values, valuesFormatCode:'0.00%',
      fill:'#326C78', points:scores.map(([method], idx) => ({idx, fill:method === results.chosen ? '#237759' : '#587885'}))}],
    barOptions:{direction:'column', grouping:'clustered', gapWidth:85}, hasLegend:false,
    yAxis:{min:0, numberFormatCode:'0%', majorGridlines:{fill:'#DDE4E3', width:1}},
    xAxis:{textStyle:{fontSize:'15pt'}},
    dataLabels:{showValue:true, position:'outEnd', numberFormatCode:'0.00%', numberFormatSourceLinked:false,
      textStyle:{fontSize:'15pt', bold:true}},
  });
  applyPresentationChartFont(chart, {fontFamily:font});
  textBox(development, 'Method definition', '適応細分では、粗解のひずみのばらつきが大きい場所ほど細かく分割します。',
    box(64, 601, 1152, 54), style(18, ink));
  notes(development, ['誤差は同じ角度の約10万要素の均一メッシュによる一次要素解に対する差です。小さい値ほど、この参照解に近づきます。'],
    [officialSource + '（dev_scores、chosen）。手法と指標の定義は scripts/rod_study.py、適応細分は scripts/rod_adapt.py を参照。']);
  const distribution = body('適応細分ではウェブに多くの要素を配分');
  distribution.background.fill = '#FFFFFF';
  textBox(distribution, 'Subtitle', '60°・1.2万要素予算。ウェブ内の四面体は均一の3,402個から適応細分の6,427個に増加',
    box(64,125,1152,48), style(18,muted));
  distribution.images.add({blob:await fs.readFile(path.join(workspace,'mesh-comparison.png')),contentType:'image/png',
    fit:'contain',alt:'同一倍率で一様・適応メッシュを比較。ウェブの四面体が増え、大端穴の内壁の三角形は524枚から306枚に減る。',
    position:box(64,181,1152,510)});
  notes(distribution,['拡大枠は同じ箇所と倍率です。ウェブ内の数字は領域全体の四面体数で、大端穴の数字は内壁の表面三角形数です。'],
    ['docs/rod-study/mesh-comparison.png、scripts/plot_rod_mesh_comparison.py']);
  const confirmation = body('60°では1.2万要素でウェブ応力の誤差が増加');
  const candidates = new Set(['uniform', results.chosen]);
  const cases = results.cases.filter(row => row.angle === 60 && candidates.has(row.method))
    .sort((a,b) => a.budget - b.budget || [...candidates].indexOf(a.method) - [...candidates].indexOf(b.method));
  if (cases.length !== 2 * candidates.size || cases.some(row =>
    !Number.isSafeInteger(row.elements) || !Number.isFinite(row.errors_pct.displacement_mm) || !Number.isFinite(row.errors_pct.web_p95_mpa))) {
    throw new Error('Incomplete 60-degree ROD1 cases.');
  }
  const fmt = v => v.toLocaleString('ja-JP');
  const pct = v => v.toFixed(2) + '%';
  textBox(confirmation, 'Subtitle', '各予算の許容幅は±5%。誤差は同じ角度の約10万要素の均一メッシュを基準とします',
    box(64, 125, 1152, 48), style(18, muted));
  table(confirmation, [['要素数予算','手法','実要素数','変位の誤差','ウェブ応力P95の誤差'], ...cases.map(row => [
    fmt(row.budget), methods[row.method], fmt(row.elements), pct(row.errors_pct.displacement_mm), pct(row.errors_pct.web_p95_mpa),
  ])], [185, 255, 195, 215, 302], box(64, 210, 1152, 65 * (cases.length + 1)), [0,2,3,4]);
  const coarse = cases.filter(row => row.budget === 12000);
  const stressChange = coarse[1].errors_pct.web_p95_mpa - coarse[0].errors_pct.web_p95_mpa;
  textBox(confirmation, 'Stress change', '1.2万要素で適応細分にすると、変位の誤差は縮まり、ウェブ応力の誤差は' +
    stressChange.toFixed(2) + 'ポイント増えました。', box(64, 557, 1152, 55), style(17, ink));
  textBox(confirmation, 'Stress definition', 'P95はウェブの体積の95%がその値以下になるミーゼス応力です。',
    box(64, 623, 1152, 42), style(15, muted));
  notes(confirmation, ['変位は荷重方向の面平均、応力はウェブの体積を基準にしたミーゼス応力の95パーセンタイルです。'],
    [officialSource + '（cases の angle=60、elements、errors_pct）。']);
  const hurdle = Math.max(1, results.reference_change_pct['60']);
  const tightSource = 'runs/rod_seeded/validation.json';
  const tight = await readResult(tightSource);
  const decision = body('許容幅を±1%に狭めても低予算は採用基準に未達');
  textBox(decision, 'Subtitle', '採用条件は、60°の両方の要素数予算で、均一メッシュからの誤差の改善幅が' +
    hurdle.toFixed(2) + 'ポイントを超えること', box(64, 125, 1152, 48), style(17, muted));
  const decisions = [12000,24000].flatMap(budget => {
    const group = cases.filter(row => row.budget === budget);
    const gain = results.confirmation_gain_pp[budget];
    if (Math.abs(group[0].score - group[1].score - gain) > 1e-9) throw new Error('Inconsistent improvement');
    const pair = tight.pairs[budget];
    return [[fmt(budget),'±5%',fmt(group[0].elements),fmt(group[1].elements),gain],
      [fmt(budget),'±1%',fmt(pair.elements.uniform),fmt(pair.elements.adaptive),pair.gain_pp]]
      .map(([b,t,u,a,g]) => [b,t,u,a,g.toFixed(2) + 'ポイント',g > hurdle ? '達成' : '未達']);
  });
  table(decision, [['要素数予算','許容幅','均一の要素数','適応の要素数','改善幅','判定'], ...decisions],
    [196,143,205,205,235,168], box(64, 196, 1152, 320), [0,1,2,3,4]);
  textBox(decision, 'Score explanation', '±1%再試験の低予算でも、ウェブ応力単独の誤差は適応細分で' +
    (-tight.pairs[12000].error_reduction_pp.web_p95_mpa).toFixed(2) + 'ポイント悪化。両予算での採用条件は未達です。',
    box(64, 533, 1152, 54), style(16, ink));
  textBox(decision, 'Reference explanation', '60°で参照メッシュを約5万要素から約10万要素にすると、2指標の変化は最大' +
    pct(results.reference_change_pct['60']) + 'でした。', box(64, 604, 1152, 52), style(16, muted));
  notes(decision, ['2.4万要素では基準を超えました。1.2万要素の改善幅は小さく、両予算での採用条件は満たしませんでした。'],
    [officialSource + '（confirmation_gain_pp、reference_change_pct、passed）。閾値は1ポイントと参照変動の大きい方です。',
    tightSource + '（pairs、comparison_threshold_pp、both_gains_exceed_threshold）。']);

  const p2Source = 'runs/rod_p2/results.json';
  const referenceSource = 'runs/rod1_final/60_100000_uniform.json';
  const p2 = await readResult(p2Source);
  const p1Reference = await readResult(referenceSource);
  const [p2Low,p2High] = [12000,24000].map(budget => p2.cases.find(c => c.angle === 60 && c.budget === budget).p2);
  const lowCount = p2.levels['12000'].n_tets, highCount = p2.levels['24000'].n_tets;
  const p2Changes = ['displacement_mm','web_p95_mpa'].map(k => 100 * Math.abs(p2Low[k] / p2High[k] - 1));
  const p1Differences = ['displacement_mm','web_p95_mpa'].map(k => 100 * (p2High[k] / p1Reference.metrics[k] - 1));
  const p2Page = body('参照を変えるとウェブ応力の誤差順位が逆転');
  textBox(p2Page, 'Subtitle', '60°・2.4万要素予算の同じROD1出力を再採点。変位はどちらの参照でも適応細分の誤差が小さい',
    box(64, 125, 1152, 48), style(16, muted));
  const p2Rows = [
    ['P1（ROD1の参照）',p1Reference.elements,p1Reference.metrics],
    ['P2',lowCount,p2Low], ['P2',highCount,p2High],
  ].map(([label,count,m]) => [label,fmt(count),m.displacement_mm.toFixed(5),m.web_p95_mpa.toFixed(4)]);
  const outputs = await Promise.all(['uniform','adaptive'].map(m => readResult('runs/rod1_final/60_24000_' + m + '.json')));
  const relativeError = (actual,ref) => pct(100 * Math.abs(actual / ref - 1));
  const sensitivityRows = [['一次（P1）',p1Reference.metrics],['二次（P2、仮参照）',p2High]].map(([name, ref]) => [
    name,...['web_p95_mpa','displacement_mm'].flatMap(k => outputs.map(row => relativeError(row.metrics[k],ref[k]))),
  ]);
  table(p2Page, [['採点の参照解','応力（均一）','応力（適応）','変位（均一）','変位（適応）'],...sensitivityRows],
    [296,214,214,214,214], box(64,185,1152,160), [1,2,3,4]);
  textBox(p2Page, 'Panel heading', '参照メッシュごとの計算値', box(64,362,1152,45),style(18,ink,true));
  table(p2Page, [['要素の次数','実要素数','荷重方向の変位（mm）','ウェブ応力P95（MPa）'],...p2Rows],
    [278,190,329,355], box(64,410,1152,174), [1,2,3]);
  textBox(p2Page, 'P2 mesh sensitivity',
    'P2の2メッシュ間の差は、細かい方を基準に変位' + p2Changes[0].toFixed(3) + '%、応力' + p2Changes[1].toFixed(3) + '%でした。',
    box(64,587,1152,34),style(15,ink));
  textBox(p2Page, 'P1 reference sensitivity',
    fmt(highCount) + '要素のP2は、' + fmt(p1Reference.elements) + '要素のP1を基準に変位が' +
    p1Differences[0].toFixed(2) + '%、応力が' + p1Differences[1].toFixed(2) + '%高くなりました。',
    box(64,623,1152,34),style(15,ink));
  const lowIntervals = p2.refinements.filter(row => row.fine_tets === lowCount);
  const stressSwings = lowIntervals.map(row => Math.abs(row.coarse_over_fine_pct.web_p95_mpa.p2));
  textBox(p2Page, 'P2 agreement range', '両指標の差が2%以内だったのは4区間中、60°の高解像区間のみ。低解像3方向の応力差は' +
    Math.min(...stressSwings).toFixed(2) + '〜' + Math.max(...stressSwings).toFixed(2) + '%でした。',
    box(64,659,1152,34),style(15,ink,true));
  notes(p2Page, ['事後の感度解析です。比較した2手法の出力は固定し、採点に使う値だけを変更しました。二次要素解も有限メッシュの仮参照で、真値や実機との誤差を保証するものではありません。',
    '変位の近似はP1が一次式、P2が二次式です。ROD1の採用判定は事前に指定したP1参照に基づきます。'],
    [p2Source + '（60°、予算12,000と24,000、14点積分のP95）',referenceSource + '（elements、metrics）',
    'runs/rod1_final/60_24000_uniform.json および 60_24000_adaptive.json の同じ出力を各参照に対して比較。']);

  const sweepSource = 'runs/rod_sweep/results.json';
  const sweep = JSON.parse(await fs.readFile(path.resolve(workspace, '../..', sweepSource), 'utf8'));
  const timing = ['full_rebuild','reuse_factor','superposition'];
  const timeRows = sweep.rounds.map((round, i) => [
    '第' + (i+1) + '回', ...timing.map(key => round.workflows[key].total_s.toFixed(3)),
  ]);
  const checkFields = sweep.rounds.flatMap(r => r.checks.superposition);
  const fieldDifference = Math.max(...checkFields.flatMap(c => ['u','strain','vm'].map(k => c.relative_errors[k])));
  const checksAgree = sweep.rounds.every(r => r.same_mesh && r.equivalence_passed &&
    r.checks.superposition.length === 12 && r.checks.superposition.every(c => c.passed));
  if (!checksAgree || !sweep.summary.same_mesh_across_rounds || sweep.summary.ai_trained || sweep.summary.observed_2x) {
    throw new Error('Unexpected sweep result. Revisit the numerical interpretation.');
  }
  const ratios = sweep.summary.speedup;
  const sweepSlide = body('12荷重の解は一致、因数分解の再利用に対して' +
    ratios.reuse_factor.median_total_ratio.toFixed(3) + '倍');
  textBox(sweepSlide, 'Subtitle', '固定メッシュで0°と90°の変位を重ね合わせ、全12方向を計算。学習は不要で、事前の目標2倍には未達',
    box(64, 125, 1152, 48), style(16, muted));
  textBox(sweepSlide, 'Panel heading', 'CADから全12方向の結果を得るまでの実測時間（秒）',
    box(64, 193, 1152, 42), style(19, ink, true));
  table(sweepSlide, [['計測','毎回組立・分解','因数分解を再利用','2方向の重ね合わせ'], ...timeRows],
    [170, 305, 335, 342], box(64, 246, 1152, 238), [1,2,3]);
  textBox(sweepSlide, 'Time basis', '各回の総時間の比を取り、その中央値で比較。重ね合わせは毎回組立に対して' +
    ratios.full_rebuild.median_total_ratio.toFixed(2) + '倍でした。', box(64, 506, 1152, 53), style(17, ink));
  const differenceText = fieldDifference.toExponential(2).replace('e-13', ' × 10⁻¹³');
  textBox(sweepSlide, 'Field check', '節点変位・要素ひずみ・ミーゼス応力の場の最大相対差は' +
    differenceText + '（許容値 10⁻⁶）。', box(64, 576, 1152, 50), style(16, muted));
  notes(sweepSlide, ['3手法とも同じ11,431要素を使い、0°から165°まで15°刻みで照合しました。重ね合わせるのは変位で、ひずみと応力は各荷重で計算します。',
    '強い対照は剛性行列を一度だけ組み立てて分解し、12個の右辺をまとめて解く方法です。各場の相対差は、最大絶対差を基準場の最大絶対値で割っています。'],
    [sweepSource + '（rounds[].workflows.*.total_s、checks.superposition、summary）、runs/rod_sweep/protocol.md。']);

  const roiSource = 'runs/rod_roi/results.json';
  const roi = await readResult(roiSource);
  const angles = [15,75];
  const evaluated = roi.assessment.angles;
  if (roi.assessment.passed || roi.assessment.comparisons.length !== 4 ||
      roi.assessment.comparisons.some(c => c.status !== 'fail')) throw new Error('Review updated ROD3 decision.');
  const next = body('ROD3のウェブ補正は4比較すべてで採用基準に未達');
  textBox(next, 'Subtitle', '粗解のひずみのばらつきとウェブ形状を半分ずつ重み付けし、ROD1で未使用の2角度で検証',
    box(64, 125, 1152, 48), style(17, muted));
  textBox(next, 'Panel heading', '変位とウェブ応力の大きい方の誤差（要素数予算12,000、±5%）',
    box(64,195,1152,52),style(19,ink,true));
  table(next, [['荷重角度','一様','適応細分','ウェブ補正','必要な改善幅'], ...angles.map(a => [
    a + '°', ...['uniform','adaptive','roi'].map(m => pct(evaluated[a].scores[m].worst_pct)),
    evaluated[a].threshold_pp.toFixed(2) + 'ポイント超',
  ])], [198,175,223,226,330], box(64,258,1152,224), [0,1,2,3,4]);
  const roiGain = (angle,method) => roi.assessment.comparisons.find(c => c.angle === angle && c.comparator === method).gain_pp;
  textBox(next, 'Result interpretation', '一様比の改善は15°で' + roiGain(15,'uniform').toFixed(2) + 'ポイント、75°で' +
    roiGain(75,'uniform').toFixed(2) + 'ポイント。元の適応細分より両角度で誤差が増えました。',
    box(64,515,1152,50),style(17,ink));
  textBox(next, 'Stress interpretation', 'ウェブ応力だけを見ても、ウェブ補正の誤差は両角度で他の2手法を上回りました。',
    box(64,575,1152,50),style(17,muted));
  notes(next, ['12荷重の計時実験に同じ角度が含まれます。ここで未使用とは、ROD1のメッシュ手法の選定と確認に使っていないという意味です。',
    '主判定は2角度それぞれで、一様メッシュと元の適応細分の両方に勝つこと。角度ごとの閾値は1ポイントと参照変動の大きい方です。'],
    [roiSource + '（assessment.angles、comparisons、verdict）','runs/rod_roi/protocol.md（ROD3の事前登録）。']);

  const learnedSource = 'runs/rod_learned/results.json';
  const learned = await readResult(learnedSource);
  const study = learned.assessment;
  const testAngles = learned.provenance.test_angles;
  const modelSlide = body('学習予測の誤差改善は一様比で約0.6ポイント');
  textBox(modelSlide, 'Subtitle', '粗いFEMで求めた6方向のメッシュサイズを学習し、未見の2方向で予測。要素数予算は12,000（±5%）',
    box(64,125,1152,48),style(16,muted));
  const modelMethods = [
    ['uniform','一様'],['adaptive','荷重ごとに粗解'],['linear_adaptive','2方向の粗解を再利用'],['learned','荷重角度から学習予測'],
  ];
  const learnedRows = modelMethods.map(([method,name]) => [
    name,...testAngles.map(angle => study.scores.find(row => row.method === method && row.angle === angle).worst_pct.toFixed(3) + '%'),
    learned.prep_s[method].toFixed(3),study.mean_online_s[method].toFixed(3),
  ]);
  table(modelSlide,[['手法',...testAngles.map(angle => angle + '°の誤差'),'前処理（秒）','1方向平均（秒）'],...learnedRows],
    [336,190,190,193,243], box(64,190,1152,271), [1,2,3,4]);
  const [gainA,gainB] = study.paired_differences.map(row => row.uniform_gain_pp.toFixed(3));
  textBox(modelSlide, 'Accuracy decision', '一様に対する誤差の改善は' + gainA + '、' + gainB + 'ポイント。両角度で1ポイント以上という基準に届きませんでした。',
    box(64,479,1152,49),style(16,ink,true));
  textBox(modelSlide, 'Payback estimate', '前処理を含む累積時間が逆転する推定回数は、毎回の粗解に対し' + study.payback.adaptive.queries +
    '回、2方向の粗解再利用に対し' + study.payback.linear_adaptive.queries + '回です。',box(64,535,1152,47),style(16,ink));
  textBox(modelSlide, 'Timing limitation', '各手法・各角度の計時は1回。2角度を同じ頻度で使うと仮定した外挿で、一様との比較では回収できません。',
    box(64,594,1152,47),style(15,muted));
  notes(modelSlide,['予測対象はメッシュサイズです。予測したサイズでメッシュを生成した後、最終の変位と応力はFEMで計算します。',
    '2方向の粗解を再利用する対照も、最終メッシュは問い合わせのたびに作ります。この表の1方向平均は前処理と参照生成を除くオンライン実測時間です。',
    '誤差は変位とウェブ応力の大きい方です。回収回数は前処理時間の差を、1方向あたりのオンライン時間差で割って切り上げます。'],
    [learnedSource + '（assessment.scores、paired_differences、mean_online_s、payback、prep_s）','runs/rod_learned/protocol.md。']);
}

for (const [i, slide] of deck.slides.items.entries()) {
  const blob = await deck.export({slide, format:'png', scale:1});
  await fs.writeFile(path.join(build, 'slide-' + (i + 1) + '.png'), new Uint8Array(await blob.arrayBuffer()));
}
const candidate = path.join(build, process.argv.includes('--rod1') ? 'rod1-draft.pptx' : 'setup.pptx');
await (await PresentationFile.exportPptx(deck)).save(candidate);
if (process.argv.includes('--validate-draft') || process.argv.includes('--publish-local')) {
  const localDeliverable = process.argv.includes('--publish-local');
  if (!process.argv.includes('--rod1')) throw new Error('Include --rod1 to validate the results deck.');
  const checkDir = path.join(build, randomUUID());
  await fs.mkdir(checkDir);
  const outputDir = path.join(checkDir, 'output');
  await fs.mkdir(outputDir);
  const output = path.join(outputDir, 'rod-study.pptx');
  const nativeTables = [], nativeCharts = [];
  for (const [index, page] of deck.slides.items.entries()) {
    if (page.tables.items.length) nativeTables.push(index + 1);
    if (page.charts.items.length) nativeCharts.push(index + 1);
  }
  const toolDir = path.join(process.env.PRESENTATIONS_SKILL_DIR, 'container_tools');
  await finalizePresentation({
    workspaceDir:build, candidatePath:candidate, finalPath:output,
    pythonExecutable:process.env.PRESENTATIONS_PYTHON,
    integrityValidatorPath:path.join(toolDir,'inspect_presentation_package_integrity.py'),
    layoutValidatorPath:path.join(toolDir,'inspect_presentation_layout_geometry.py'),
    layoutArgs:['--expected-slide-size-emu','12192000,6858000','--validate-bullet-geometry',
      ...nativeTables.flatMap(n => ['--require-native-table-slide',String(n)])],
    requiredNativeTableOwnerSlides:nativeTables, requiredNativeChartOwnerSlides:nativeCharts,
    materializeLiteralChartWorkbooks:true,
    chartSources:{'ppt/slides/charts/chart1.xml':officialSource + ' — dev_scores (0° and 30°, two element budgets).'},
    fontPolicy:{basis:'design',families:[font]}, verifyArtifactToolImport:true,
    receiptPath:path.join(checkDir,'validation.json'),
  });
  if (localDeliverable) await fs.copyFile(output,path.join(workspace,'rod-study.pptx'),fsConstants.COPYFILE_EXCL);
  console.log(localDeliverable ? path.join(workspace,'rod-study.pptx') : output);
}
