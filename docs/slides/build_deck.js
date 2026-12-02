// Build docs/slides/meshb_overview.pptx from docs/research_overview.md's content and runs/*/results.json.
//   NODE_PATH=<folder with pptxgenjs@3.12.0 in node_modules> node docs/slides/build_deck.js
// Run from the repo root. Numbers on the results slide are read from runs/, so they match experiments/LOG.md.
const pptxgen = require("pptxgenjs");
const fs = require("fs");
const path = require("path");

const ROOT = path.resolve(__dirname, "..", "..");
const OUT = path.join(__dirname, "meshb_overview.pptx");
// Optional: writes the palette into the theme and mends a chart attribute PowerPoint would otherwise repair.
const APPLY_THEME = process.env.PPTX_APPLY_THEME;

function frontier(set) {
  const f = JSON.parse(fs.readFileSync(path.join(ROOT, "runs/heuristic_tuned", `frontier_${set}.json`), "utf8"));
  const runs = { "w=0": "unet16", "w=3": "unet16_w3", "w=10": "unet16_w10", "w=30": "unet16_w30" };
  const models = {};
  for (const [k, pre] of Object.entries(runs)) {
    const pts = [0, 1, 2].map((s) => {
      const r = JSON.parse(fs.readFileSync(path.join(ROOT, "runs", `${pre}_s${s}`, "results.json"), "utf8"));
      const v = r[Object.keys(r).find((key) => key.startsWith(set))];
      return [v.energy_err.mean_error.model, v.qoi_err.mean_error.model];
    });
    models[k] = [0, 1].map((j) => pts.reduce((a, p) => a + p[j], 0) / pts.length);
  }
  return { grid: f.grid.map((g) => [g.energy_err, g.qoi_err]), amr: f.amr, models };
}

// Palette: black and white only. Model = black, AMR = mid gray, heuristics = light gray.
const HEX = { ink: "111111", sub: "555555", line: "DDDDDD", tint: "F2F2F2", white: "FFFFFF", accent: "111111", slate: "777777", gray: "BBBBBB" };
const THEME = {
  name: "meshb",
  headFontFace: "Yu Gothic",
  bodyFontFace: "Yu Gothic",
  colors: {
    dk1: HEX.ink, lt1: HEX.white, dk2: HEX.sub, lt2: HEX.tint,
    accent1: HEX.accent, accent2: HEX.slate, accent3: HEX.gray, accent4: HEX.line, accent5: "333333", accent6: "999999",
    hlink: HEX.slate, folHlink: HEX.sub,
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_16x9"; // 10 x 5.625 in
pres.title = "meshb 研究概要";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
// Without the theme step, scheme colors would resolve to Office's stock palette, so use hex then.
const C = APPLY_THEME ? pres.SchemeColor
  : { text1: HEX.ink, text2: HEX.sub, background1: HEX.white, background2: HEX.tint, accent1: HEX.accent, accent2: HEX.slate, accent3: HEX.gray, accent4: HEX.line };
const ACC = C.accent1, GRAY = C.accent3, LINE = C.accent4;

const W = 10, M = 0.6;

pres.defineSlideMaster({
  title: "DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 1.7, w: W - 2 * M, h: 1.2, fontSize: 36, bold: true, color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: M, y: 3.05, w: W - 2 * M, h: 1.6, fontSize: 16, color: C.accent4, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  margin: [0.5, 0.6, 0.5, 0.6],
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: M, y: 0.38, w: W - 2 * M, h: 0.62, fontSize: 26, bold: true, color: C.text1, valign: "top", align: "left", margin: 0 }, text: "" } },
    { text: { text: "meshb｜FEM評価器で学ぶメッシュサイズ予測", options: { x: M, y: 5.22, w: 6, h: 0.25, fontSize: 9, color: C.text2, margin: 0 } } },
  ],
  slideNumber: { x: W - M - 0.5, y: 5.22, w: 0.5, h: 0.25, fontSize: 9, color: C.text2, align: "right", margin: 0 },
});

let n = 0;
const id = (s) => `${s}_${++n}`;
const T = (slide, text, o) => slide.addText(text, { isTextBox: true, margin: 0, color: C.text1, fontSize: 14, lang: "ja-JP", objectName: id("text"), ...o });
const box = (slide, o) => slide.addShape(pres.shapes.ROUNDED_RECTANGLE, { rectRadius: 0.06, fill: { color: C.background2 }, line: { color: C.background2 }, objectName: id("card"), ...o });
const lead = (slide, text) => T(slide, text, { x: M, y: 1.0, w: W - 2 * M, h: 0.4, fontSize: 14, color: C.text2 });
const bullets = (items, o = {}) => items.map((t, i) => ({ text: t, options: { bullet: { indent: 14 }, breakLine: i < items.length - 1, paraSpaceAfter: 6, ...o } }));
const content = (title, section) => { const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section }); s.addText(title, { placeholder: "title" }); return s; };
const dot = (s, x, y, d, color, name) => s.addShape(pres.shapes.OVAL, { x, y, w: d, h: d, fill: { color }, line: { color }, objectName: name || id("dot") });

// 1. Title
pres.addSection({ title: "導入" });
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "導入" });
  s.addText("形状を見て、メッシュを一発で", { placeholder: "title" });
  s.addText("FEM評価器だけで学ぶメッシュサイズ予測（meshb）\n研究概要｜2026-11", { placeholder: "body" });
  dot(s, M, 1.25, 0.22, C.background1, "motif_dot");
  s.addNotes("形状と荷重から、どこを細かく切るべきかを予測するモデルの研究。教師も採点も FEM から作る。");
}

// 2. Summary
{
  const s = content("要旨", "導入");
  const cards = [
    ["課題", "良いメッシュを作るには、解析を何度も回すか（適応細分化）、人の勘に頼るしかない"],
    ["方法", "形状と荷重の画像から U-Net がサイズ場を一発で予測する。教師も採点も FEM の評価器だけで作る"],
    ["結果", "同じ要素数で、人のルール56通りのどれにも、全体の精度とピーク応力の両方で負けない（2D）"],
  ];
  const cw = (W - 2 * M - 2 * 0.3) / 3;
  cards.forEach(([h, b], i) => {
    const x = M + i * (cw + 0.3);
    box(s, { x, y: 1.25, w: cw, h: 3.6 });
    T(s, String(i + 1).padStart(2, "0"), { x: x + 0.3, y: 1.5, w: 1, h: 0.5, fontSize: 28, bold: true, color: ACC });
    T(s, h, { x: x + 0.3, y: 2.1, w: cw - 0.6, h: 0.45, fontSize: 18, bold: true });
    T(s, b, { x: x + 0.3, y: 2.65, w: cw - 0.6, h: 2.0, fontSize: 14, color: C.text2, valign: "top", lineSpacingMultiple: 1.2 });
  });
  s.addNotes("3枚で全体像。結果は単純な2D板での話で、3Dや難しい形状はこれから。");
}

// 3. Why
pres.addSection({ title: "動機" });
{
  const s = content("なぜやるのか", "動機");
  lead(s, "メッシュは解析の精度を決めるのに、作り方はコストか勘のどちらかに頼っている");
  const rows = [
    ["約8割", "解析工程のうちメッシュ関連が占める割合", "幾何整備 約6割＋メッシュ生成 約2割（Blacker の調査とされる。二次情報）"],
    ["7回", "適応細分化（AMR）が1問ごとに回す解析の回数", "誤差推定 → 細分化を繰り返すので、良いメッシュほど高くつく"],
    ["両立なし", "人のルールは「全体」と「ピーク」を同時に良くできない", "56通りの係数を調整しても、片方を良くすると片方が悪くなる（本研究 E4）"],
  ];
  rows.forEach(([stat, h, b], i) => {
    const y = 1.6 + i * 1.17;
    T(s, stat, { x: M, y, w: 2.3, h: 0.9, fontSize: 32, bold: true, color: ACC, valign: "middle" });
    T(s, h, { x: M + 2.5, y: y + 0.08, w: W - 2 * M - 2.5, h: 0.38, fontSize: 16, bold: true });
    T(s, b, { x: M + 2.5, y: y + 0.48, w: W - 2 * M - 2.5, h: 0.4, fontSize: 12, color: C.text2 });
    if (i < rows.length - 1) s.addShape(pres.shapes.LINE, { x: M, y: y + 1.04, w: W - 2 * M, h: 0, line: { color: LINE, width: 0.75 }, objectName: id("rule") });
  });
  s.addNotes("約8割は孫引き。原本（Hughes ら / Blacker）を確認するまでは「通説」として扱う。");
}

// 4. Benefits
{
  const s = content("できると何が嬉しいか", "動機");
  const items = [
    ["解析1回で、AMR並みのメッシュ", "繰り返しの解析を、数十ミリ秒の予測1回に置き換える"],
    ["同じ要素数で、より正確", "あるいは同じ精度を、より少ない要素数で（換算は今後示す）"],
    ["設計探索のループに入る", "形状を大量に変えても、メッシュの作り直しと調整が自動になる"],
    ["形状生成の「批評家」へ（長期）", "学んだ表現を、生成した形状の安価な評価に使う"],
  ];
  const cw = (W - 2 * M - 0.3) / 2, ch = 1.6;
  items.forEach(([h, b], i) => {
    const x = M + (i % 2) * (cw + 0.3), y = 1.2 + Math.floor(i / 2) * (ch + 0.3);
    box(s, { x, y, w: cw, h: ch });
    dot(s, x + 0.3, y + 0.36, 0.16, i === 3 ? GRAY : ACC);
    T(s, h, { x: x + 0.6, y: y + 0.25, w: cw - 0.9, h: 0.4, fontSize: 16, bold: true });
    T(s, b, { x: x + 0.6, y: y + 0.75, w: cw - 0.9, h: 0.65, fontSize: 13, color: C.text2, valign: "top" });
  });
  s.addNotes("4つ目は構想段階。灰色の点で区別している。");
}

// 5. Question and goals
{
  const s = content("問いと目標", "動機");
  box(s, { x: M, y: 1.2, w: W - 2 * M, h: 1.1 });
  T(s, "FEM の評価器だけを教師にしたモデルは、同じ要素数で、人のルールに\n「全体の精度」と「ピーク応力の精度」の両方で勝てるか", { x: M + 0.35, y: 1.3, w: W - 2 * M - 0.7, h: 0.9, fontSize: 16, bold: true, valign: "middle" });
  const goals = [
    ["G1", "2Dで評価器とデータ生成が自動で通る", "済", ACC],
    ["G2", "2Dの未知形状で GapClosed ≥ 0.5、かつピーク応力で勝つ", "単純な板で達成", ACC],
    ["G3", "3Dへ拡張して同じ基準を満たす", "未着手", GRAY],
  ];
  goals.forEach(([g, d, st, col], i) => {
    const y = 2.65 + i * 0.78;
    dot(s, M, y + 0.05, 0.5, col);
    T(s, g, { x: M, y: y + 0.05, w: 0.5, h: 0.5, fontSize: 12, bold: true, color: C.background1, align: "center", valign: "middle" });
    T(s, d, { x: M + 0.75, y, w: 6.4, h: 0.6, fontSize: 14, valign: "middle" });
    T(s, st, { x: M + 7.2, y, w: W - 2 * M - 7.2, h: 0.6, fontSize: 13, bold: true, color: col === GRAY ? C.text2 : ACC, valign: "middle", align: "right" });
  });
  s.addNotes("G2 は単純な板では達成。難しい形状・少ない要素数で基準を引き上げる予定。");
}

// 6. Method
pres.addSection({ title: "手法と評価" });
{
  const s = content("手法：解析を回さずにサイズ場を出す", "手法と評価");
  const steps = [["形状と荷重", "穴・切り欠き\n荷重の向き"], ["7ch 画像", "形状・固定辺\n荷重・座標"], ["U-Net", "小さなモデル\n（モデルB）"], ["サイズ場", "対数スケール\n64×128"], ["メッシュ", "Gmsh で\n要素数 2000"]];
  const bw = 1.45, gap = (W - 2 * M - 5 * bw) / 4;
  steps.forEach(([h, b], i) => {
    const x = M + i * (bw + gap), hl = i === 2;
    box(s, { x, y: 1.35, w: bw, h: 1.5, fill: { color: hl ? ACC : C.background2 }, line: { color: hl ? ACC : C.background2 } });
    T(s, h, { x: x + 0.12, y: 1.5, w: bw - 0.24, h: 0.4, fontSize: 15, bold: true, align: "center", color: hl ? C.background1 : C.text1 });
    T(s, b, { x: x + 0.12, y: 1.95, w: bw - 0.24, h: 0.75, fontSize: 11, align: "center", valign: "top", color: hl ? C.background1 : C.text2 });
    if (i < 4) T(s, "→", { x: x + bw, y: 1.85, w: gap, h: 0.5, fontSize: 18, align: "center", color: C.text2 });
  });
  T(s, "学習のときだけ使うもの", { x: M, y: 3.2, w: 4, h: 0.35, fontSize: 14, bold: true });
  T(s, bullets([
    "教師：適応細分化（ZZ 誤差推定、解析7回）で作ったサイズ場",
    "教師の目的は重み w で変えられる（w を上げるほど穴付近のピーク応力を重視）",
    "人が切ったメッシュは一切使わない。教師も採点も FEM から作る",
  ]), { x: M, y: 3.6, w: W - 2 * M, h: 1.45, fontSize: 13, color: C.text2, valign: "top" });
  s.addNotes("推論時は FEM を回さない。予測1回のあと、評価のために1回だけ解く。");
}

// 7. Evaluation
{
  const s = content("評価：同じ要素数・同じ採点で比べる", "手法と評価");
  const pts = [
    ["同じ要素数", "全手法を予算 2000 ±5% に揃え、FEM を1回だけ解く"],
    ["固定した評価器", "評価器と参照解（約4万要素）はモデルの実験の中で変えない"],
    ["2つの指標", "全体の精度（エネルギーノルム誤差）と、穴・切り欠きのピーク応力誤差"],
    ["強い比較相手", "一様メッシュだけでなく、人のルール56通り（倍率×範囲）と AMR"],
    ["未知の特徴", "test（訓練と同じ分布）と ood（訓練に無い切り欠き）、シード3本"],
  ];
  pts.forEach(([h, b], i) => {
    const y = 1.2 + i * 0.76;
    T(s, String(i + 1), { x: M, y, w: 0.4, h: 0.6, fontSize: 20, bold: true, color: ACC, valign: "middle" });
    T(s, h, { x: M + 0.5, y, w: 2.1, h: 0.6, fontSize: 15, bold: true, valign: "middle" });
    T(s, b, { x: M + 2.7, y, w: W - 2 * M - 2.7, h: 0.6, fontSize: 13, color: C.text2, valign: "middle" });
  });
  s.addNotes("GapClosed＝人のルールから AMR までの差をどれだけ埋めたか。1 なら AMR と同等。");
}

// 8. Related work
pres.addSection({ title: "先行研究" });
{
  const s = content("先行研究：近い研究は実在する", "先行研究");
  const hdr = (t) => ({ text: t, options: { bold: true, color: C.background1, fill: { color: C.text1 } } });
  const rows = [
    [hdr("研究"), hdr("年"), hdr("手法"), hdr("教師"), hdr("評価")],
    ["Chan, Scholz, Takacs", "2022", "画像 → U-Net → 密度", "細かい解との応力差から作る", "同自由度の一様メッシュと比較"],
    ["MeshingNet / 3D", "2020–21", "点ごとの MLP で要素サイズ", "事後誤差推定", "同要素数で一様メッシュと比較"],
    ["LAMG", "2025", "粗い解から一発予測（3D）", "古典 AMR のサイズ値", "誤差と頂点数、実行時間"],
    ["AMBER (NeurIPS)", "2025", "階層 GNN で反復予測", "専門家のメッシュ", "専門家メッシュとの距離が主"],
    ["RL 系（Yang ほか）", "2021–23", "細分化の方策を強化学習", "誤差の報酬", "一発予測ではない"],
  ];
  s.addTable(rows, {
    x: M, y: 1.15, w: W - 2 * M, colW: [1.75, 0.75, 2.45, 1.95, 1.9], fontSize: 11, color: C.text1,
    border: { type: "solid", pt: 0.5, color: HEX.line }, rowH: 0.5, valign: "middle", margin: [0.04, 0.08, 0.04, 0.08], objectName: "related_table",
  });
  T(s, "Chan ら（2022）は問題設定がほぼ同型。「初の学習型サイズ場予測」とは言えない", { x: M, y: 4.45, w: W - 2 * M, h: 0.5, fontSize: 13, bold: true, color: ACC });
  s.addNotes("詳細と未確認事項は docs/related_work.md。引用前に原本で再確認すること。");
}

// 9. Positioning
{
  const s = content("位置づけ：評価を厳密にした研究", "先行研究");
  const cw = (W - 2 * M - 0.3) / 2;
  const col = (x, title, items, dark) => {
    box(s, { x, y: 1.2, w: cw, h: 3.0, fill: { color: dark ? C.text1 : C.background2 }, line: { color: dark ? C.text1 : C.background2 } });
    T(s, title, { x: x + 0.3, y: 1.38, w: cw - 0.6, h: 0.4, fontSize: 15, bold: true, color: dark ? C.background1 : C.text2 });
    T(s, bullets(items), { x: x + 0.3, y: 1.9, w: cw - 0.6, h: 2.15, fontSize: 13, color: dark ? C.background1 : C.text2, valign: "top" });
  };
  col(M, "言えないこと（先行あり）", ["画像 → U-Net → サイズ場", "AMR・誤差推定を教師にした一発予測", "同要素数で一様メッシュと比較", "3D への展開"], false);
  col(M + cw + 0.3, "言えそうなこと", ["同要素数でピーク応力を採点", "人のルール全体とのトレードオフ曲線", "教師の目的 w を評価器の数値で選び直す", "未知の特徴（切り欠き）での評価"], true);
  T(s, "「言えそうなこと」は今回の検索で先行例が見つからなかった点。網羅確認ではない", { x: M, y: 4.45, w: W - 2 * M, h: 0.4, fontSize: 12, color: C.text2 });
  s.addNotes("AMBER 自身が「シミュレーション誤差での評価は future work」と書いており、そこを埋める位置づけ。");
}

// 10. Results chart
pres.addSection({ title: "結果" });
{
  const s = content("結果：どの重みでも人のルールに負けない（w ≤ 30）", "結果");
  const t = frontier("test");
  const pct = (v) => Math.round(v * 1000) / 10;
  const heur = t.grid, models = ["w=0", "w=3", "w=10", "w=30"].map((k) => t.models[k]);
  const xs = [...heur.map((p) => p[0]), ...models.map((p) => p[0]), t.amr[0]].map(pct);
  const nH = heur.length, nM = models.length;
  // One shared X column; each series fills only its own rows.
  const col = (from, pts) => xs.map((_, i) => (i >= from && i < from + pts.length ? pct(pts[i - from][1]) : null));
  s.addChart(pres.charts.SCATTER, [
    { name: "X", values: xs },
    { name: "人のルール（56通り）", values: col(0, heur) },
    { name: "モデルB（w = 0, 3, 10, 30）", values: col(nH, models) },
    { name: "AMR（解析7回）", values: col(nH + nM, [t.amr]) },
  ], {
    x: M, y: 1.1, w: 5.6, h: 3.95, objectName: "frontier_chart",
    lineSize: 0, lineDataSymbol: "circle", lineDataSymbolSize: 7, chartColors: [HEX.gray, HEX.accent, HEX.slate],
    showLegend: true, legendPos: "b", legendFontSize: 10, legendFontFace: "+mn-lt",
    showValAxisTitle: true, valAxisTitle: "ピーク応力誤差（%）", valAxisTitleFontSize: 10, valAxisTitleColor: HEX.sub,
    showCatAxisTitle: true, catAxisTitle: "全体の誤差：エネルギーノルム（%）", catAxisTitleFontSize: 10, catAxisTitleColor: HEX.sub,
    valAxisMinVal: 6, valAxisMaxVal: 26, catAxisMinVal: 6, catAxisMaxVal: 20,
    valAxisLabelFontSize: 9, catAxisLabelFontSize: 9, valAxisLabelColor: HEX.sub, catAxisLabelColor: HEX.sub,
    valAxisLabelFontFace: "+mn-lt", catAxisLabelFontFace: "+mn-lt", catAxisTitleFontFace: "+mn-lt", valAxisTitleFontFace: "+mn-lt",
    valGridLine: { color: HEX.line, size: 0.5 }, catGridLine: { style: "none" },
  });
  const stats = [["0.948", "GapClosed（test）\nAMR との差の9割以上を埋める"], ["97%", "未調整ルールにピーク応力で\n勝つ問題の割合（w = 3）"], ["0 / 56", "両指標でモデル点に勝つ\nルールの数（w ≤ 30）"]];
  stats.forEach(([v, l], i) => {
    const y = 1.15 + i * 1.3;
    T(s, v, { x: 6.55, y, w: 2.85, h: 0.6, fontSize: 30, bold: true, color: i === 2 ? ACC : C.text1 });
    T(s, l, { x: 6.55, y: y + 0.6, w: 2.85, h: 0.6, fontSize: 11, color: C.text2, valign: "top" });
  });
  T(s, "左下ほど良い。test、3シード平均", { x: M, y: 5.0, w: 4, h: 0.2, fontSize: 9, color: C.text2 });
  s.addNotes("数値は LOG の E3（GapClosed）、E5（勝率）、E6（トレードオフ）。ood でも同じ結論。");
}

// 11. Limits and next
{
  const s = content("限界と次の一手", "結果");
  const cw = (W - 2 * M - 0.4) / 2;
  T(s, "まだ取れていない端", { x: M, y: 1.15, w: cw, h: 0.4, fontSize: 16, bold: true });
  T(s, bullets([
    "w = 100 の端では、鋭いサイズ場を写せない",
    "人のルール2設定に、両指標で負ける",
    "損失の重み（E8）と容量の倍増（E9）は不採用",
    "残る候補は解像度（穴の半径が約3セル）",
  ]), { x: M, y: 1.65, w: cw, h: 3.3, fontSize: 13, color: C.text2, valign: "top" });
  const nx = M + cw + 0.4;
  box(s, { x: nx, y: 1.15, w: cw, h: 3.8 });
  T(s, "次にやること", { x: nx + 0.3, y: 1.35, w: cw - 0.6, h: 0.4, fontSize: 16, bold: true });
  const next = ["解像度 64×128 → 128×256", "要素数の予算 800 / 5000", "形状と荷重を難しくする", "先行研究との直接比較", "3D へ拡張（G3）"];
  next.forEach((t, i) => {
    const y = 1.9 + i * 0.58;
    T(s, String(i + 1), { x: nx + 0.3, y, w: 0.35, h: 0.45, fontSize: 16, bold: true, color: ACC, valign: "middle" });
    T(s, t, { x: nx + 0.75, y, w: cw - 1.05, h: 0.45, fontSize: 14, valign: "middle" });
  });
  s.addNotes("実験は1回に1変数、シード3本、評価器の数値で判定。記録は experiments/LOG.md。");
}

// 12. Closing
{
  const s = pres.addSlide({ masterName: "DARK", sectionTitle: "結果" });
  s.addText("同じ要素数で、人のルールより正確に", { placeholder: "title" });
  s.addText("評価器だけを教師にしたモデルは、2Dの板で人のルールに両指標で負けない\n次は、鋭いサイズ場の再現と、難しい形状・3Dへ\n\nGitHub：github.com/au-aii/meshb　｜　文書：docs/research_overview.md", { placeholder: "body" });
  dot(s, M, 1.25, 0.22, C.background1, "motif_dot_end");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (APPLY_THEME) await require(APPLY_THEME).applyTheme(OUT, THEME);
  // Drop folder entries from the zip: cloud viewers (Drive) can fail on them.
  const JSZip = require(require.resolve("jszip", { paths: [require.resolve("pptxgenjs")] }));
  const zip = await JSZip.loadAsync(fs.readFileSync(OUT));
  Object.keys(zip.files).filter((k) => zip.files[k].dir).forEach((k) => zip.remove(k));
  fs.writeFileSync(OUT, await zip.generateAsync({ type: "nodebuffer", compression: "DEFLATE" }));
  console.log("wrote", OUT);
})();
