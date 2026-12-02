"""Draw the physical test, prediction errors and paired policy gains from the recorded data."""
import json

import matplotlib
import numpy as np

from scripts.active_probe_fem import OUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, Rectangle


def main():
    data = json.loads((OUT/"results.json").read_text())
    example = data["rows"][0]["inputs"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    japanese = next((f for f in ("Yu Gothic", "Meiryo", "Noto Sans CJK JP") if f in available), None)
    if japanese:
        plt.rcParams["font.family"] = japanese
    def t(ja, en):
        return ja if japanese else en
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.1), layout="constrained",
                             gridspec_kw=dict(width_ratios=[1, 1.32, 1.05]))
    a = axes[0]
    a.add_patch(Rectangle((0, 0), 100, 50, facecolor="#e1e7e8", edgecolor="#405258"))
    x, yl, yr, radius = example[:4]
    for cx, cy in ((x, yl), (100-x, yr)):
        a.add_patch(Circle((cx, cy), radius, facecolor="white", edgecolor="#405258", lw=1.4))
    for cx, label in [(29, t("左", "Left")), (50, t("中央", "Center")), (71, t("右", "Right"))]:
        color = "#bd6231" if cx == 50 else "#137779"
        a.plot([cx-7, cx+7], [50, 50], lw=3, color=color)
        a.annotate(label, (cx, 51), (cx, 69), ha="center", color=color,
                   arrowprops=dict(arrowstyle="->", color=color))
    a.plot([0, 100], [0, 0], color="#405258", lw=3.5)
    a.text(50, -8, t("下辺は固定", "Clamped lower edge"), ha="center")
    a.set(aspect="equal", xlim=(-4, 104), ylim=(-12, 80),
          title=t("中央を押し、次に左右を選ぶ", "Press the center, then choose one side"))
    a.axis("off")
    a = axes[1]
    keys = ["center_only", "train_best_fixed", "query_side", "physics", "learned", "hindsight"]
    labels = [t("中央のみ", "Center only"), t("訓練で選んだ固定側", "Best fixed from training"),
              t("照会する穴の側", "Queried side"), t("物理モデルが選ぶ", "Physics policy"),
              t("学習モデルが選ぶ", "Learned policy"), t("正解を見て選ぶ", "Hindsight")]
    values = [100*data["policy_errors"][k]["mean"] for k in keys]
    a.barh(range(len(keys)), values, height=.58, color=["#859194", "#879598", "#879598", "#137779", "#315565", "#abb8b3"])
    for i, value in enumerate(values):
        a.text(value+.014*max(values), i, f"{value:.2f}", va="center", fontsize=9)
    a.set_yticks(range(len(keys)), labels)
    a.invert_yaxis()
    a.set(xlim=(0, 1.19*max(values)), xlabel=t("指定穴のひずみ予測誤差 (%)", "Target strain error (%)"),
          title=t("新しい24形状での予測", "Predictions on 24 unseen shapes"))
    a = axes[2]
    pairs = [("physics", "train_best_fixed"), ("physics", "query_side"),
             ("learned", "train_best_fixed"), ("learned", "query_side")]
    for i, (policy, baseline) in enumerate(pairs):
        row = data["paired_gains"][policy][baseline]
        lo, hi = np.array(row["ci95"])*100
        mean = row["mean"]*100
        a.plot([lo, hi], [i, i], lw=2, color="#6c8184")
        a.scatter(mean, i, color="#137779" if policy=="physics" else "#315565", zorder=3)
    a.axvline(0, color="#45555a", ls="--", lw=1)
    a.set_yticks(range(4), [t("物理 対 固定", "Physics vs fixed"), t("物理 対 照会側", "Physics vs queried side"),
                            t("学習 対 固定", "Learned vs fixed"), t("学習 対 照会側", "Learned vs queried side")])
    a.set_ylim(3.5, -.5)
    a.set(xlabel=t("誤差の改善幅 (ポイント)", "Error reduction (percentage points)"),
          title=t("位置選択の効果と95%区間", "Paired gains with 95% intervals"))
    for a in axes[1:]:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT/"comparison.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
