"""Build the evaluation and index-snapshot figures in docs/figures/.

Reads eval/results/ (from run_eval.py) and the pinned snapshot's articles.json
(from eval/snapshot.py). Also writes eval/results/index_sentiment_by_sector.csv.

Usage:
    python eval/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.snapshot import ensure_snapshot  # noqa: E402

RESULTS = ROOT / "eval" / "results"
FIG_DIR = ROOT / "docs" / "figures"

TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b3b3b3"


def style() -> None:
    """Repo-wide chart style: white, recessive grid, left titles."""
    mpl.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.edgecolor": GRID,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": TEXT,
            "axes.titlesize": 14,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlepad": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "legend.frameon": False,
            "savefig.dpi": 200,
            "savefig.bbox": "tight",
        }
    )


def save(fig, name: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.png")
    plt.close(fig)


def fig_retrieval_by_set(summary: dict) -> None:
    """Hit@1, hit@5 and MRR for direct vs paraphrased questions."""
    r = summary["retrieval"]
    metrics = [("hit_at_1", "Hit@1"), ("hit_at_5", "Hit@5"), ("mrr", "MRR")]
    sets = [("direct", f"Direct wording (n={r['direct']['questions']})", BLUE),
            ("paraphrased", f"Paraphrased (n={r['paraphrased']['questions']})", ORANGE)]
    x = np.arange(len(metrics))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, (key, label, color) in enumerate(sets):
        vals = [r[key][m] for m, _ in metrics]
        bars = ax.bar(x + (i - 0.5) * (w + 0.02), vals, width=w, color=color, label=label)
        for b, v in zip(bars, vals, strict=True):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center", color=TEXT, fontsize=10)
    ax.set_xticks(x, [name for _, name in metrics])
    ax.set_ylim(0, 1.3)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", ncols=2)
    ax.set_title("Retrieval: near-perfect on direct wording, weaker on paraphrases")
    fig.text(0.01, -0.03, "Hand-labeled questions against a pinned 100-article snapshot of the live index; top 5 retrieved.",
             color=MUTED, fontsize=9)
    save(fig, "eval_retrieval_by_set")


def fig_grader() -> None:
    """Best-match similarity per question, by set, against the grader threshold."""
    df = pd.read_csv(RESULTS / "retrieval_per_question.csv")
    summary = json.loads((RESULTS / "summary.json").read_text())
    thr = summary["retrieval"]["grader"]["threshold_pct"]
    order = [("direct", "Direct"), ("paraphrased", "Paraphrased"), ("out_of_corpus", "Out of corpus\n(no answer in index)")]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for i, (key, _) in enumerate(order):
        vals = df.loc[df["set"] == key, "best_similarity_pct"].to_numpy()
        jitter = rng.uniform(-0.12, 0.12, size=len(vals))
        wrong = vals < thr if key != "out_of_corpus" else vals >= thr
        ax.scatter(np.full(len(vals), i) + jitter, vals, s=46, color=np.where(wrong, ORANGE, BLUE),
                   edgecolor="white", linewidth=1.5, zorder=3)
    ax.axhline(thr, color=TEXT, lw=1.2, ls="--")
    ax.text(-0.45, thr + 1.2, f"grader threshold {thr}%", ha="left", color=TEXT, fontsize=9)
    ax.set_xticks(range(len(order)), [lbl for _, lbl in order])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel("Best-match similarity (%)")
    ax.grid(axis="x", visible=False)
    g = summary["retrieval"]["grader"]
    ax.set_title("Retrieval grader: flags weak evidence, with some overlap")
    fig.text(0.01, -0.04,
             f"Orange = graded wrongly. Answerable questions graded sufficient: "
             f"{g['answerable_graded_sufficient']:.0%}; out-of-corpus graded insufficient: "
             f"{g['out_of_corpus_graded_insufficient']:.0%}. Insufficient triggers the date-widening retry.",
             color=MUTED, fontsize=9)
    save(fig, "eval_retrieval_grader")


def fig_index_sentiment() -> None:
    """Sentiment mix of the pinned index snapshot by sector (FinBERT labels)."""
    articles = json.loads((ensure_snapshot() / "articles.json").read_text())
    df = pd.DataFrame(articles)
    t = pd.crosstab(df["sector"], df["sentiment_label"])[["positive", "neutral", "negative"]]
    t["n"] = t.sum(axis=1)
    t = t.sort_values("n")
    t.to_csv(RESULTS / "index_sentiment_by_sector.csv")
    dates = pd.to_datetime(df["published_date"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    left = np.zeros(len(t))
    for col, color in [("positive", BLUE), ("neutral", GRAY), ("negative", ORANGE)]:
        ax.barh(t.index, t[col], left=left, height=0.6, color=color, label=col.title(),
                edgecolor="white", linewidth=2)
        left += t[col].to_numpy()
    for i, n in enumerate(t["n"]):
        ax.text(n + 0.4, i, f"{n}", va="center", color=TEXT, fontsize=10)
    ax.set_xlabel("Articles in the index")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncols=3)
    ax.set_title("What the live index holds: 100 articles, sector-balanced by quota")
    fig.text(0.01, -0.03, f"Snapshot of {dates.min():%b %d} to {dates.max():%b %d, %Y}; sentiment from FinBERT. "
             "The index is rebuilt weekly.", color=MUTED, fontsize=9)
    save(fig, "index_sentiment_by_sector")


def main() -> None:
    """Build every figure."""
    style()
    summary = json.loads((RESULTS / "summary.json").read_text())
    fig_retrieval_by_set(summary)
    fig_grader()
    fig_index_sentiment()
    print("Wrote figures to docs/figures/")


if __name__ == "__main__":
    main()
