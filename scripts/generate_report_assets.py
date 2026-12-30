"""Build reproducible experiment summaries, top-pair tables and report figures."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from title_sim.preprocess import normalize_for_edit  # noqa: E402

RESULT_DIR = ROOT / "data" / "results"
FIGURE_DIR = ROOT / "reports" / "figures"
PALETTE = ["#d6532f", "#187c74", "#c5973e", "#3d6b9a", "#7c8f4f", "#ad5d78", "#677a80"]
PAPER = "#fbf8f0"
INK = "#142d2a"
SOFT = "#53615d"
GRID = "#d8d4c7"


def style(ax) -> None:
    ax.set_facecolor(PAPER)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#8a928c")
    ax.tick_params(colors=SOFT, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=.7, alpha=.7)
    ax.set_axisbelow(True)


def save(fig, name: str) -> None:
    fig.savefig(FIGURE_DIR / name, dpi=210, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def plot_clustering_comparison() -> None:
    comparison = json.loads((RESULT_DIR / "clustering_comparison.json").read_text(encoding="utf-8"))
    expanded = comparison["corpora"]["expanded"]
    panels = (
        ("silhouette", "轮廓系数（越高越好）"),
        ("max_cluster_share", "最大簇占比"),
        ("davies_bouldin", "Davies–Bouldin 指数（越低越好）"),
        ("stability_mean_ari", "跨种子平均 ARI（越高越稳定）"),
    )
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.1), layout="constrained")
    for ax, (field, label) in zip(axes.flat, panels):
        style(ax)
        ax.set_title(label, loc="left", fontsize=12)
        ax.set_xlabel("K")
        ax.set_xticks(comparison["protocol"]["k_values"])
        for representation, name, color in (("word", "词级", PALETTE[0]), ("character", "字符级", PALETTE[1])):
            model = expanded[representation]
            xs = [item["k"] for item in model["candidates"]]
            ys = [item[field] for item in model["candidates"]]
            ax.plot(xs, ys, marker=".", color=color, label=name)
            chosen = model["selected"]
            ax.scatter(chosen["k"], chosen[field], s=58, facecolors=PAPER, edgecolors=color, zorder=4)
        if field == "max_cluster_share":
            ax.axhline(comparison["protocol"]["max_cluster_share"], color=SOFT, linestyle="--", linewidth=1)
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[0, 0].legend(frameon=False)
    fig.suptitle(f"扩展语料（{expanded['title_count']} 条）上的聚类对照", fontsize=15, fontweight="bold")
    save(fig, "07_clustering_representation_comparison.png")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "Microsoft YaHei", "axes.unicode_minus": False, "text.color": INK,
        "axes.labelcolor": INK, "axes.titlecolor": INK, "figure.facecolor": PAPER,
    })
    if sys.argv[1:] == ["--clustering-comparison"]:
        plot_clustering_comparison()
        return 0
    meta = json.loads((ROOT / "models" / "v1" / "metadata.json").read_text(encoding="utf-8"))
    benchmark = json.loads((RESULT_DIR / "benchmark.json").read_text(encoding="utf-8"))
    with (ROOT / "models" / "v1" / "titles.csv").open(encoding="utf-8-sig", newline="") as handle:
        titles = list(csv.DictReader(handle))
    with (RESULT_DIR / "pairwise_similarities.csv").open(encoding="utf-8-sig", newline="") as handle:
        pairs = list(csv.DictReader(handle))
    title_by_id = {row["title_id"]: row for row in titles}
    cos = np.array([float(row["cosine_similarity"]) for row in pairs])
    edit_dist = np.array([int(row["edit_distance"]) for row in pairs])
    edit = np.array([float(row["edit_similarity"]) for row in pairs])
    years = Counter(int(row["publication_year"]) for row in titles)
    lengths = [len(normalize_for_edit(row["raw_title"])) for row in titles]

    # 1. Dataset overview.
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), facecolor=PAPER)
    years_sorted = sorted(years)
    axes[0].bar([str(y) for y in years_sorted], [years[y] for y in years_sorted], color="#187c74", width=.68)
    axes[0].set_title("标题的年份分布", loc="left", fontsize=13, fontweight="bold", pad=14)
    axes[0].set_ylabel("标题数量")
    axes[0].tick_params(axis="x", rotation=55, labelsize=8)
    style(axes[0])
    axes[1].hist(lengths, bins=range(min(lengths), max(lengths) + 3, 2), color="#d6532f", edgecolor=PAPER, linewidth=1.2)
    axes[1].axvline(float(np.median(lengths)), color=INK, linestyle="--", linewidth=1.2, label=f"中位数 {np.median(lengths):.0f}")
    axes[1].set_title("规范化标题长度分布", loc="left", fontsize=13, fontweight="bold", pad=14)
    axes[1].set_xlabel("字符数（去空白与标点后）")
    axes[1].set_ylabel("标题数量")
    axes[1].legend(frameon=False, fontsize=9)
    style(axes[1])
    fig.suptitle("图 1  语料概况：497 条真实中文论文标题", x=.065, ha="left", fontsize=15, fontweight="bold", y=1.04)
    fig.tight_layout()
    save(fig, "01_dataset_overview.png")

    # 2. Similarity distributions (positive values; zeros reported separately).
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), facecolor=PAPER)
    for ax, values, color, name, zeros in [
        (axes[0], cos[cos > 0], "#d6532f", "余弦相似度（非零值）", int((cos == 0).sum())),
        (axes[1], edit[edit > 0], "#187c74", "编辑距离相似度（非零值）", int((edit == 0).sum())),
    ]:
        ax.hist(values, bins=34, color=color, edgecolor=PAPER, linewidth=.8)
        ax.axvline(float(values.mean()), color=INK, linestyle="--", linewidth=1.1)
        ax.text(.98, .92, f"均值 {values.mean():.3f}\n零分对 {zeros:,}", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=SOFT)
        ax.set_title(name, loc="left", fontsize=13, fontweight="bold", pad=14)
        ax.set_xlabel("相似度")
        ax.set_ylabel("标题对数量")
        ax.set_xlim(0, 1)
        style(ax)
    fig.suptitle("图 2  两种相似度的非零分数分布", x=.065, ha="left", fontsize=15, fontweight="bold", y=1.04)
    fig.tight_layout()
    save(fig, "02_similarity_distributions.png")

    # 3. Agreement and disagreement between methods.
    cmap = LinearSegmentedColormap.from_list("atlas", ["#f3ead8", "#e6a886", "#d6532f", "#7b2717"])
    fig, ax = plt.subplots(figsize=(7.4, 5.4), facecolor=PAPER)
    hb = ax.hexbin(cos, edit, gridsize=42, extent=(0, 1, 0, 1), bins="log", cmap=cmap, mincnt=1, linewidths=.25, edgecolors=PAPER)
    rho = float(spearmanr(cos, edit).statistic)
    ax.text(.03, .96, f"Spearman 秩相关 ρ = {rho:.3f}\n123,256 组标题对", transform=ax.transAxes, va="top", fontsize=10, color=INK, bbox=dict(boxstyle="round,pad=.55", facecolor=PAPER, edgecolor=GRID))
    ax.set_xlabel("余弦相似度")
    ax.set_ylabel("编辑距离相似度")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("图 3  两种度量的一致与分歧", loc="left", fontsize=15, fontweight="bold", pad=16)
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=.7, alpha=.7)
    colorbar = fig.colorbar(hb, ax=ax, pad=.025)
    colorbar.set_label("标题对数量（对数色阶）", color=SOFT)
    colorbar.ax.tick_params(colors=SOFT, labelsize=8)
    save(fig, "03_method_comparison.png")

    # 4. K-means diagnostics.
    candidates = meta["clustering"]["candidate_metrics"]
    ks = [item["k"] for item in candidates]
    chosen_k = meta["clustering"]["k"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), facecolor=PAPER)
    axes[0].plot(ks, [item["inertia"] for item in candidates], color="#d6532f", marker="o", linewidth=2)
    axes[0].scatter([chosen_k], [next(item["inertia"] for item in candidates if item["k"] == chosen_k)], s=90, color=INK, zorder=4)
    axes[0].annotate(f"选定 K={chosen_k}", xy=(chosen_k, next(item["inertia"] for item in candidates if item["k"] == chosen_k)), xytext=(chosen_k + .4, 483.5), arrowprops=dict(arrowstyle="->", color=INK), fontsize=9)
    axes[0].set_title("肘部法：簇内平方和", loc="left", fontsize=13, fontweight="bold", pad=14)
    axes[0].set_xlabel("聚类数 K")
    axes[0].set_ylabel("Inertia")
    axes[0].set_xticks(ks)
    style(axes[0])
    colors = ["#d6532f" if k == chosen_k else "#b9d9d2" for k in ks]
    axes[1].bar(ks, [item["silhouette"] for item in candidates], color=colors, width=.65)
    axes[1].set_title("轮廓系数（越大越好）", loc="left", fontsize=13, fontweight="bold", pad=14)
    axes[1].set_xlabel("聚类数 K")
    axes[1].set_ylabel("Silhouette")
    axes[1].set_xticks(ks)
    axes[1].text(.02, .95, "整体接近 0\n簇边界较弱", transform=axes[1].transAxes, ha="left", va="top", fontsize=9, color=SOFT)
    style(axes[1])
    fig.suptitle("图 4  K-means 聚类数诊断", x=.065, ha="left", fontsize=15, fontweight="bold", y=1.04)
    fig.tight_layout()
    save(fig, "04_clustering_k_selection.png")

    # 5. SVD display-only projection.
    coordinates = {}
    with (ROOT / "models" / "v1" / "cluster_coordinates.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            coordinates[row["title_id"]] = (float(row["x"]), float(row["y"]), int(row["cluster_id"]))
    fig, ax = plt.subplots(figsize=(9, 6.2), facecolor=PAPER)
    for cid in sorted({v[2] for v in coordinates.values()}):
        points = [(v[0], v[1]) for v in coordinates.values() if v[2] == cid]
        ax.scatter([p[0] for p in points], [p[1] for p in points], s=22, color=PALETTE[cid % len(PALETTE)], alpha=.78, label=f"簇 {cid}（{len(points)}）", edgecolors=PAPER, linewidths=.35)
        ax.text(float(np.median([p[0] for p in points])), float(np.median([p[1] for p in points])), str(cid), fontsize=14, fontweight="bold", color=INK, ha="center", va="center", bbox=dict(boxstyle="circle,pad=.25", facecolor=PAPER, edgecolor=PALETTE[cid % len(PALETTE)], alpha=.9))
    explained = sum(meta["projection"]["explained_variance_ratio"]) * 100
    ax.set_title("图 5  K-means 簇在二维 SVD 投影中的位置", loc="left", fontsize=15, fontweight="bold", pad=16)
    ax.set_xlabel("SVD 第 1 分量")
    ax.set_ylabel("SVD 第 2 分量")
    ax.text(.01, .01, f"前两分量解释方差 {explained:.1f}%；二维图仅供展示，聚类使用原始 TF-IDF 向量。", transform=ax.transAxes, fontsize=8.5, color=SOFT)
    ax.legend(frameon=False, ncol=4, fontsize=8.5, loc="upper right")
    style(ax)
    ax.grid(axis="x", color=GRID, linewidth=.6, alpha=.5)
    save(fig, "05_clustering_projection.png")

    # 6. Runtime comparison.
    labels = ["余弦矩阵", "编辑距离", "合计"]
    base_ms = [benchmark["baseline"]["cosine_ms"], benchmark["baseline"]["edit_ms"], benchmark["baseline"]["total_ms"]]
    fast_ms = [benchmark["optimized"]["cosine_ms"], benchmark["optimized"]["edit_ms"], benchmark["optimized"]["total_ms"]]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(9, 4.7), facecolor=PAPER)
    breadth = .34
    b1 = ax.bar(x - breadth / 2, base_ms, breadth, color="#a7a99c", label="基线实现")
    b2 = ax.bar(x + breadth / 2, fast_ms, breadth, color="#d6532f", label="优化实现")
    ax.set_yscale("log")
    ax.set_xticks(x, labels)
    ax.set_ylabel("耗时 / 毫秒（对数刻度）")
    ax.set_title("图 6  123,256 组标题对的相似度计算耗时", loc="left", fontsize=15, fontweight="bold", pad=20)
    for bars in (b1, b2):
        for bar in bars:
            value = bar.get_height()
            text = f"{value:,.1f} ms" if value >= 100 else f"{value:.1f} ms"
            ax.annotate(text, xy=(bar.get_x() + bar.get_width() / 2, value), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax.text(.98, .95, f"合计加速约 {benchmark['speedup']['total']:,.0f}×\n基线 1 次，优化取 5 次中位数", transform=ax.transAxes, ha="right", va="top", fontsize=9, color=SOFT, bbox=dict(boxstyle="round,pad=.55", facecolor="#f1e8d5", edgecolor=GRID))
    ax.set_ylim(1, 300000)
    ax.legend(frameon=False, loc="upper left")
    style(ax)
    save(fig, "06_benchmark_comparison.png")

    # Summaries and representative pair tables.
    def describe(values: np.ndarray) -> dict:
        return {
            "mean": round(float(values.mean()), 6), "std": round(float(values.std()), 6),
            "min": round(float(values.min()), 6), "p50": round(float(np.quantile(values, .5)), 6),
            "p95": round(float(np.quantile(values, .95)), 6), "p99": round(float(np.quantile(values, .99)), 6),
            "max": round(float(values.max()), 6), "zero_count": int((values == 0).sum()), "positive_count": int((values > 0).sum()),
        }

    top_tables = {}
    for metric, key in [("cosine_similarity", "cosine"), ("edit_similarity", "edit")]:
        top = sorted(pairs, key=lambda row: (float(row[metric]), -int(row["edit_distance"])), reverse=True)[:20]
        top_tables[key] = top
        with (RESULT_DIR / f"top20_{key}_pairs.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            fields = ["rank", "title_a", "title_b", "cosine_similarity", "edit_distance", "edit_similarity"]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for rank, row in enumerate(top, 1):
                writer.writerow({"rank": rank, "title_a": title_by_id[row["title_id_a"]]["raw_title"], "title_b": title_by_id[row["title_id_b"]]["raw_title"], "cosine_similarity": row["cosine_similarity"], "edit_distance": row["edit_distance"], "edit_similarity": row["edit_similarity"]})

    summary = {
        "dataset": {"titles": len(titles), "pairs": len(pairs), "years": [min(years), max(years)], "title_length_median": float(np.median(lengths)), "title_length_min": min(lengths), "title_length_max": max(lengths)},
        "similarity": {"cosine": describe(cos), "edit_similarity": describe(edit), "edit_distance": describe(edit_dist.astype(float)), "spearman_rho": round(rho, 6)},
        "levels": {"cosine_thresholds": meta["score_thresholds"]["cosine"], "edit_thresholds": meta["score_thresholds"]["edit"]},
        "clustering": meta["clustering"],
        "benchmark": benchmark,
        "figures": sorted(path.name for path in FIGURE_DIR.glob("*.png")),
    }
    (RESULT_DIR / "analysis_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"figures": summary["figures"], "cosine": summary["similarity"]["cosine"], "edit": summary["similarity"]["edit_similarity"], "rho": round(rho, 4), "top_edit": [(row["edit_similarity"], title_by_id[row["title_id_a"]]["raw_title"], title_by_id[row["title_id_b"]]["raw_title"]) for row in top_tables["edit"][:5]]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
