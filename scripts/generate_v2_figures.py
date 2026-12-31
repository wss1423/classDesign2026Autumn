"""Generate explanatory V2 diagrams from packaged model artifacts and audit data."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "figures"
PAPER, INK, SOFT, GRID = "#fbf8f0", "#142d2a", "#53615d", "#d8d4c7"
PALETTE = ["#d6532f", "#187c74", "#c5973e", "#3d6b9a", "#7c8f4f", "#ad5d78", "#677a80", "#9a6b3f"]


def style(ax):
    ax.set_facecolor(PAPER)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#8a928c")
    ax.tick_params(colors=SOFT, labelsize=9)
    ax.grid(axis="x", color=GRID, linewidth=.7, alpha=.8)
    ax.set_axisbelow(True)


def architecture():
    fig, ax = plt.subplots(figsize=(11.2, 5.2), facecolor=PAPER)
    ax.set_xlim(0, 11.2); ax.set_ylim(0, 4.9); ax.axis("off")
    ax.text(.25, 4.72, "V2 离线拟合：从两套公开题录到可加载的模型产物", fontsize=14, fontweight="bold", color=INK)
    ax.text(.25, 2.58, "在线推理：同一套规范化规则连接模型与页面", fontsize=14, fontweight="bold", color=INK)

    def box(x, y, w, h, title, lines, color, fill):
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=.02,rounding_size=.08", linewidth=1.25, edgecolor=color, facecolor=fill)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h - .22, title, ha="center", va="top", fontsize=10.5, fontweight="bold", color=INK)
        for index, line in enumerate(lines):
            ax.text(x + w / 2, y + h - .58 - index * .24, line, ha="center", va="top", fontsize=8.8, color=SOFT)

    def arrow(x1, y1, x2, y2, color="#8a928c", dashed=False):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=12, linewidth=1.25, color=color, linestyle="--" if dashed else "-"))

    top = [
        (.25, 3.25, 1.65, 1.10, "公开题录", ["OpenAlex 497", "NDLTD 480"], "#187c74", "#eaf2ee"),
        (2.20, 3.25, 1.65, 1.10, "统一题名", ["OpenCC 繁转简", "保留原始题名"], "#c5973e", "#f5ecd9"),
        (4.15, 3.25, 1.65, 1.10, "词级表示", ["jieba 分词", "停用词 + TF-IDF"], "#d6532f", "#faeadf"),
        (6.10, 3.25, 1.65, 1.10, "无监督聚类", ["K-means，K=8", "五个种子复核"], "#3d6b9a", "#eaf0f6"),
        (8.05, 3.25, 1.65, 1.10, "models/v2", ["977 条 · 4069 维", "8 簇 · 版本元数据"], "#142d2a", "#e5ece8"),
    ]
    for item in top:
        box(*item)
    for left, right in zip(top, top[1:]):
        arrow(left[0] + left[2], 3.80, right[0], 3.80)
    bottom = [
        (.25, .62, 1.65, 1.10, "浏览器输入", ["两条标题 / 一条标题"], "#d6532f", "#faeadf"),
        (2.20, .62, 1.65, 1.10, "V2 规范化", ["OpenCC t2s", "与离线口径一致"], "#c5973e", "#f5ecd9"),
        (4.15, .62, 1.65, 1.10, "加载并计算", ["余弦 · 编辑 · Jaccard", "最近簇与代表词"], "#187c74", "#eaf2ee"),
        (7.15, .62, 3.80, 1.10, "Flask + ECharts", ["JSON 接口", "仪表 · 条形 · 散点"], "#3d6b9a", "#eaf0f6"),
    ]
    for item in bottom:
        box(*item)
    for left, right in zip(bottom, bottom[1:]):
        arrow(left[0] + left[2], 1.17, right[0], 1.17)
    arrow(8.875, 3.22, 8.875, 1.75, color="#142d2a", dashed=True)
    ax.text(9.02, 2.43, "启动时加载 V2", ha="left", va="center", fontsize=8.5, color=INK)
    ax.text(.25, .12, "V1 产物继续保留，可通过 TITLE_SIM_MODEL=v1 回滚。", fontsize=8.5, color=SOFT)
    fig.savefig(OUT / "08_v2_model_architecture.png", dpi=210, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)


def clusters():
    meta = json.loads((ROOT / "models/v2/metadata.json").read_text(encoding="utf-8"))
    sizes = {int(k): v for k, v in meta["clustering"]["cluster_sizes"].items()}
    terms = meta["clustering"]["cluster_top_terms"]
    coords = []
    with (ROOT / "models/v2/cluster_coordinates.csv").open(encoding="utf-8-sig", newline="") as handle:
        coords = [(float(r["x"]), float(r["y"]), int(r["cluster_id"])) for r in csv.DictReader(handle)]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6), gridspec_kw={"width_ratios": [1.12, 1]}, facecolor=PAPER)
    ids = sorted(sizes)
    y = np.arange(len(ids))
    axes[0].barh(y, [sizes[i] for i in ids], color=[PALETTE[i] for i in ids], height=.66)
    axes[0].set_yticks(y, [f"簇 {i}" for i in ids]); axes[0].invert_yaxis()
    axes[0].set_xlim(0, 870); axes[0].set_xlabel("标题数量")
    for pos, i in enumerate(ids):
        label = f"{sizes[i]} 条 ｜ " + " · ".join(terms[str(i)][:3])
        axes[0].text(sizes[i] + 14, pos, label, va="center", fontsize=8.3, color=INK)
    axes[0].set_title("各簇规模与高权重词", loc="left", fontsize=12.5, fontweight="bold", pad=12)
    style(axes[0])
    for i in ids:
        pts = [(x, yy) for x, yy, c in coords if c == i]
        axes[1].scatter([p[0] for p in pts], [p[1] for p in pts], s=17, color=PALETTE[i], alpha=.76, label=f"簇 {i}", edgecolors=PAPER, linewidths=.3)
        axes[1].text(float(np.median([p[0] for p in pts])), float(np.median([p[1] for p in pts])), str(i), ha="center", va="center", fontsize=10, fontweight="bold", color=INK, bbox=dict(boxstyle="circle,pad=.22", facecolor=PAPER, edgecolor=PALETTE[i], alpha=.9))
    explained = sum(meta["projection"]["explained_variance_ratio"]) * 100
    axes[1].set_title("SVD 二维投影（仅用于展示）", loc="left", fontsize=12.5, fontweight="bold", pad=12)
    axes[1].set_xlabel("SVD 第 1 分量"); axes[1].set_ylabel("SVD 第 2 分量")
    axes[1].text(.01, .01, f"二维解释方差 {explained:.2f}%", transform=axes[1].transAxes, fontsize=8.5, color=SOFT)
    style(axes[1]); axes[1].grid(axis="y", color=GRID, linewidth=.6, alpha=.5)
    axes[1].legend(frameon=False, ncol=4, fontsize=8, loc="upper right")
    fig.suptitle("V2 在线模型：977 条标题、词级 K=8", x=.07, ha="left", fontsize=15, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "09_v2_clusters.png", dpi=210, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)


def thresholds():
    audit = json.loads((ROOT / "data/results/similarity_audit.json").read_text(encoding="utf-8"))
    labels = ["余弦 P97.5", "余弦 P99", "编辑 P97.5", "编辑 P99", "Jaccard P97.5", "Jaccard P99"]
    rows = []
    for metric in ("cosine", "edit", "jaccard"):
        for q in (0.975, 0.99):
            rows.append(next(x["review_labels_at_or_above"] for x in audit["metrics"][metric]["threshold_candidates"] if x["quantile"] == q))
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(9.2, 4.5), facecolor=PAPER)
    colors = {"close": "#187c74", "related": "#c5973e", "different": "#9da39d"}
    names = {"close": "近似", "related": "相关", "different": "不同"}
    left = np.zeros(len(rows))
    for key in ("close", "related", "different"):
        values = np.array([row[key] for row in rows])
        ax.barh(y, values, left=left, color=colors[key], height=.58, label=names[key], edgecolor=PAPER, linewidth=.8)
        for pos, value in enumerate(values):
            if value >= 3:
                ax.text(left[pos] + value / 2, pos, str(value), ha="center", va="center", fontsize=8.5, color="white" if key != "related" else INK)
        left += values
    ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_xlabel("复核题名对数量")
    ax.set_xlim(0, max(left) + 2)
    for pos, total in enumerate(left): ax.text(total + .35, pos, f"共 {int(total)} 对", va="center", fontsize=8.8, color=SOFT)
    ax.set_title("高分区的题名对构成：分数高不等于研究问题相同", loc="left", fontsize=14, fontweight="bold", pad=16)
    ax.legend(frameon=False, ncol=3, loc="lower right")
    style(ax)
    ax.text(.99, -.23, "数据为原始 497 条语料的分层审阅结果；区间有重叠，不是独立准确率。", transform=ax.transAxes, ha="right", fontsize=8.3, color=SOFT)
    fig.tight_layout()
    fig.savefig(OUT / "10_threshold_review.png", dpi=210, bbox_inches="tight", facecolor=PAPER)
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False, "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK, "figure.facecolor": PAPER})
    OUT.mkdir(parents=True, exist_ok=True)
    architecture(); clusters(); thresholds()
    print("generated 08_v2_model_architecture.png, 09_v2_clusters.png, 10_threshold_review.png")
