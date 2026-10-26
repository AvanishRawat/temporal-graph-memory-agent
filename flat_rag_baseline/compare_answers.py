"""Compare answer quality across systems: one F1/BLEU-1 table and one chart.

Scores every predictions file with answer_scoring.evaluate_answers, so all
systems go through exactly the same scorer. The system name comes from the
file name (predictions_<system>_<conversations>.jsonl -> <system>_<conversations>),
or set it with name=path.

Run:
    python compare_answers.py results/predictions_flat_tfidf_all.jsonl \
        full=../agent/results/predictions_full_all.jsonl \
        no_router=../agent/results/predictions_full_norouter_all.jsonl

Writes results/answer_comparison.csv, .md and .png.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from answer_scoring import evaluate_answers

CATEGORIES = ["single-hop", "multi-hop", "temporal", "open-domain", "adversarial", "ALL (excl. adversarial)"]
# Validated categorical palette (dataviz reference palette, slots 1-5, fixed order).
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, INK_2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def parse_inputs(items: list[str]) -> dict[str, Path]:
    out = {}
    for item in items:
        name, _, path = item.rpartition("=") if "=" in item else ("", "", item)
        name = name or Path(path).stem.replace("predictions_", "")
        if name in out:
            raise SystemExit(f"two inputs are both named {name!r}; use name=path")
        out[name] = Path(path)
    return out


def compare(inputs: dict[str, Path]) -> pd.DataFrame:
    """Rows: categories. Columns: (system, metric) for metric in questions, f1, bleu1."""
    tables, question_sets = {}, {}
    for name, path in inputs.items():
        scored, summary = evaluate_answers(path)
        tables[name] = summary
        question_sets[name] = set(zip(scored.conversation_id, scored.qa_index))
    first = next(iter(question_sets.values()))
    if any(s != first for s in question_sets.values()):
        sizes = {n: len(s) for n, s in question_sets.items()}
        print(f"warning: systems were scored on different question sets {sizes}; compare with care")
    table = pd.concat(tables, axis=1)
    return table.reindex([c for c in CATEGORIES if c in table.index])


def to_markdown(table: pd.DataFrame) -> str:
    systems = list(dict.fromkeys(table.columns.get_level_values(0)))
    head = "| Category | Questions | " + " | ".join(f"{s} F1 | {s} BLEU-1" for s in systems) + " |"
    rule = "|---|---:|" + "---:|---:|" * len(systems)
    rows = []
    for cat, r in table.iterrows():
        cells = [f"{r[(s, 'f1')]:.2f} | " + ("-" if pd.isna(r[(s, 'bleu1')]) else f"{r[(s, 'bleu1')]:.2f}")
                 for s in systems]
        rows.append(f"| {cat} | {int(r[(systems[0], 'questions')])} | " + " | ".join(cells) + " |")
    note = "\nF1 and BLEU-1 on a 0-100 scale. Adversarial F1 = share of questions where the system abstained."
    return "\n".join([head, rule, *rows]) + "\n" + note + "\n"


def plot(table: pd.DataFrame, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    systems = list(dict.fromkeys(table.columns.get_level_values(0)))
    if len(systems) > len(COLORS):
        raise SystemExit(f"at most {len(COLORS)} systems per chart (got {len(systems)}); split into two charts")
    # Adversarial F1 measures abstention, a different quantity, so it stays in the table only.
    cats = [c for c in table.index if c != "adversarial"]
    labels = [c.replace("ALL (excl. adversarial)", "Overall") for c in cats]

    fig, ax = plt.subplots(figsize=(7.5, 3.6), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    group = 0.8
    width = group / len(systems)
    gap = width * 0.08  # thin surface gap between adjacent bars
    x = np.arange(len(cats))
    for i, s in enumerate(systems):
        vals = table.loc[cats, (s, "f1")].to_numpy(float)
        xs = x - group / 2 + width * (i + 0.5)
        ax.bar(xs, vals, width - gap, color=COLORS[i], label=s, zorder=3)
        # value labels on the Overall group only (the headline comparison); the table has the rest
        ax.text(xs[-1], vals[-1] + 1, f"{vals[-1]:.1f}", ha="center", va="bottom", fontsize=7, color=INK_2)

    ax.set_xticks(x, labels, fontsize=8, color=INK)
    ax.set_ylabel("F1 (0-100)", fontsize=8, color=INK_2)
    ax.set_ylim(0, max(10, float(np.nanmax(table.loc[cats].xs("f1", axis=1, level=1).to_numpy())) * 1.15))
    ax.tick_params(axis="y", labelsize=7, colors=INK_2, length=0)
    ax.tick_params(axis="x", length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_title("Answer F1 by question category (LoCoMo)", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=7, ncol=min(len(systems), 5), loc="upper left",
              bbox_to_anchor=(0, -0.12), labelcolor=INK)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("predictions", nargs="+", help="predictions files, optionally as name=path")
    ap.add_argument("--out", default="results/answer_comparison", help="output path without extension")
    a = ap.parse_args()

    table = compare(parse_inputs(a.predictions))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out.with_suffix(".csv"))
    out.with_suffix(".md").write_text(to_markdown(table), encoding="utf-8")
    plot(table, out.with_suffix(".png"))
    print(to_markdown(table))
    print(f"wrote {out}.csv, .md, .png")
