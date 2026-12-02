"""Render #43's measured test errors and training curves from the saved results."""
import json

import matplotlib
import numpy as np

from scripts.spatial_observation_data import OUT

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager


def main():
    r = json.loads((OUT/"results.json").read_text())
    reversal = json.loads((OUT/"reversal.json").read_text())
    names = {font.name for font in font_manager.fontManager.ttflist}
    japanese = next((s for s in ("Yu Gothic", "Meiryo", "Noto Sans CJK JP") if s in names), None)
    if japanese:
        plt.rcParams["font.family"] = japanese
    def label(ja, en):
        return ja if japanese else en
    keys = list(r["arms"])
    labels = [label("全体・配置", "Global, mesh"), label("全体・物理併用", "Global, joint"),
              label("局所・配置", "Local, mesh"), label("局所・物理併用", "Local, joint")]
    colors = ["#786354", "#855623", "#518687", "#006866"]
    fig, axs = plt.subplots(2, 2, figsize=(12.4, 7.8), layout="constrained")
    ax = axs[0, 0]
    for i, (before, after) in enumerate([np.array(r["arms"][k]["response"])[:, 3] for k in keys]
                                        + [np.array(r["inverse_fem_response"])[:, 3]]):
        ax.plot(np.array([before, after])*100, [i, i], color="#aeb7ba", lw=2)
        ax.scatter(before*100, i, facecolor="white", edgecolor="#627279", s=52,
                   label=label("中央のみ", "Center only") if i == 0 else None)
        ax.scatter(after*100, i, color="#116e75", s=54,
                   label=label("左も押す", "Add left probe") if i == 0 else None)
    ax.set_yticks(range(5), labels+[label("物理モデル照合", "Inverse FEM")])
    ax.set(xlim=(0, 55), xlabel=label("右穴の平均ひずみの予測誤差 (%)", "Relative error in right-hole strain (%)"),
           title=label("左を押すと、右穴の予測はどう変わるか", "What does a left probe reveal about the right hole?"))
    ax.set_ylim(5.0, -.45)
    ax.legend(loc="lower right", frameon=False)
    ax = axs[0, 1]
    mesh = [100*r["arms"][k]["mesh"][1][0] for k in keys]
    for i, (v, color) in enumerate(zip(mesh, colors)):
        ax.barh(i, v, color=color, height=.54)
        ax.text(v+.015, i, f"{v:.3f}", va="center", fontsize=9)
    fixed = 100*r["baseline_mesh"]["best_fixed"][1][0]
    ax.axvline(fixed, ls="--", color="#252d34", label=label("右寄せ固定", "Always refine right")+f"  {fixed:.3f}%")
    ax.set_yticks(range(4), labels)
    ax.set(xlim=(0, 2.45), xlabel=label("応力・変位の平均誤差 (%)", "Mean peak-stress and displacement error (%)"),
           title=label("同じ要素数で、どの配置を選べたか", "Selected mesh quality at equal element count"))
    ax.set_ylim(3.8, -.45)
    ax.legend(loc="lower left", framealpha=.95)
    ax = axs[1, 0]
    for k, name, color in zip(keys, labels, colors):
        curves = np.mean([trial["train_curve"] for trial in r["trials"][k]], axis=0)
        ax.plot(curves[:, 0], curves[:, 1], lw=2.2, color=color, marker=".", label=name)
    ax.set(xlabel=label("学習回数", "Epoch"), ylabel=label("配置点数の訓練損失 (標準化MSE)", "Training MSE, standardized mesh scores"),
           title=label("学習中は4方式とも配置の誤差を下げる", "Fitting the mesh scores on training shapes"))
    ax.legend(frameon=False, ncol=2, fontsize=8)
    ax = axs[1, 1]
    names = [label("右に固定", "Always right"), label("荷重で左右を切替", "Follow load direction"),
             label("各板の事後最良", "Best after seeing truth")]
    for i, (k, color) in enumerate(zip(("original_fixed", "reflected_rule", "hindsight"),
                                       ("#879298", "#116e75", "#374953"))):
        v = 100*reversal[k]
        ax.barh(i, v, color=color, height=.5)
        ax.text(v+.03, i, f"{v:.3f}", va="center", fontsize=9)
    ax.set_yticks(range(3), names)
    ax.set(xlim=(0, 3.3), xlabel=label("応力・変位の平均誤差 (%)", "Mean peak-stress and displacement error (%)"),
           title=label("別の12形状で、押す向きを反転", "Reversing the load on 12 further shapes"))
    ax.invert_yaxis()
    for ax in axs.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.title.set_fontsize(12)
    fig.savefig(OUT/"comparison.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
