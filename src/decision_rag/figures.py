"""Static figures for the README (light background, fixed colour per model)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {
    "first-stage": "#9a9a9a",
    "mminilm": "#257de0",
    "bge-m3": "#f47230",
    "nemotron-8b": "#00b894",
    "d1-2b": "#f2a600",
    "d1-600m": "#ee7fac",
    "gemini-decision-2": "#008a17",
}
NAMES = {
    "first-stage": "No reranking",
    "mminilm": "mMiniLM cross-encoder",
    "bge-m3": "bge-reranker-v2-m3",
    "d1-600m": "d1-omni 600M",
    "d1-2b": "d1 2B",
    "nemotron-8b": "Nemotron 3.5 Decision 8B",
    "gemini-decision-2": "Gemini Decision 2",
}
TITLES = {"boe": "Spanish law (BOE)", "wikipedia": "Spanish Wikipedia (NoMIRACL)"}


def _axes(n: int, height: float = 3.8):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": INK,
            "axes.labelcolor": MUTED,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
        }
    )
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, height), squeeze=False)
    for ax in axes[0]:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    return fig, axes[0]


def _save(fig, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def _label(row) -> str:
    return NAMES[row.model] + (" (list)" if row.prompt == "listwise" else "")


def reranking(df, path: Path) -> None:
    corpora = list(df.corpus.unique())
    fig, axes = _axes(len(corpora), 0.42 * df.groupby("corpus").size().max() + 1.2)
    for ax, corpus in zip(axes, corpora, strict=True):
        d = df[df.corpus == corpus].sort_values("ndcg@10").reset_index(drop=True)
        for i, r in d.iterrows():
            ax.plot([r.ndcg_lo, r.ndcg_hi], [i, i], color=COLORS[r.model], lw=2)
            ax.plot(r["ndcg@10"], i, "o", ms=8, color=COLORS[r.model], mec="white", mew=1.5)
            ax.text(r.ndcg_hi + 0.006, i, f"{r['ndcg@10']:.2f}", va="center", fontsize=9)
        ax.set_yticks(range(len(d)), [_label(r) for r in d.itertuples()], color=INK)
        ax.grid(axis="y", visible=False)
        ax.margins(x=0.12)
        ax.set_title(TITLES[corpus], loc="left", fontsize=11, weight="bold")
        ax.set_xlabel("nDCG@10, 95% bootstrap interval")
    _save(fig, path)


def reliability(curves: dict, corpus: str, path: Path, bins: int = 10) -> None:
    models = [k[2] for k in curves if k[0] == "calibration" and k[1] == corpus]
    fig, axes = _axes(len(models), 4.2)
    for ax, model in zip(axes, models, strict=True):
        raw, cal, y = curves["calibration", corpus, model]
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=1, ls="--")
        for p, label, style in ((raw, "raw score", "-"), (cal, "after Platt scaling", ":")):
            parts = np.array_split(np.argsort(p, kind="stable"), bins)
            x, z = [p[b].mean() for b in parts], [y[b].mean() for b in parts]
            face = COLORS[model] if style == "-" else "white"
            ax.plot(x, z, style, color=COLORS[model], lw=2, marker="o", ms=6, mfc=face, label=label)
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel="Predicted probability")
        ax.set_title(NAMES[model], loc="left", fontsize=11, weight="bold")
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("Share of passages that are relevant")
    _save(fig, path)


def risk_coverage(curves: dict, path: Path) -> None:
    corpora = list(dict.fromkeys(k[1] for k in curves if k[0] == "risk"))
    fig, axes = _axes(len(corpora), 4.2)
    for ax, corpus in zip(axes, corpora, strict=True):
        for key, curve in curves.items():
            if key[0] != "risk" or key[1] != corpus or key[3] != "pointwise":
                continue
            coverage, risk = curve
            keep = coverage >= 0.05
            ax.plot(coverage[keep], risk[keep], color=COLORS[key[2]], lw=2, label=NAMES[key[2]])
        ax.set(xlim=(0, 1), ylim=(0, None), xlabel="Share of questions answered")
        ax.set_title(TITLES[corpus], loc="left", fontsize=11, weight="bold")
        ax.legend(frameon=False, loc="upper left", fontsize=9)
    axes[0].set_ylabel("Error rate among answered")
    _save(fig, path)


def cascade(df, path: Path) -> None:
    corpora = list(df.corpus.unique())
    fig, axes = _axes(len(corpora), 4)
    for ax, corpus in zip(axes, corpora, strict=True):
        d = df[df.corpus == corpus]
        x = d.escalated * 100
        ax.plot(x, d["ndcg@10"], color=COLORS["nemotron-8b"], lw=2, marker="o", ms=6)
        ax.plot(x, d["random_ndcg@10"], color="#9a9a9a", lw=1.5, ls="--")
        mid = d.iloc[4]
        ax.annotate(
            "least certain first",
            (40, mid["ndcg@10"]),
            (0, 8),
            textcoords="offset points",
            ha="right",
        )
        ax.annotate(
            "chosen at random",
            (40, mid["random_ndcg@10"]),
            (6, -12),
            textcoords="offset points",
            color=MUTED,
        )
        ax.set_xlabel("Questions escalated to the 8B model (%)")
        ax.set_title(TITLES[corpus], loc="left", fontsize=11, weight="bold")
    axes[0].set_ylabel("nDCG@10")
    _save(fig, path)


def draw(result: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    tables, curves = result["tables"], result["curves"]
    reranking(tables["reranking"], out / "reranking.png")
    for corpus in TITLES:
        if any(k[:2] == ("calibration", corpus) for k in curves):
            reliability(curves, corpus, out / f"calibration_{corpus}.png")
    if any(k[0] == "risk" for k in curves):
        risk_coverage(curves, out / "risk_coverage.png")
    if "cascade" in tables:
        cascade(tables["cascade"], out / "cascade.png")
