"""Pick a cutoff for each link-filtering method on the tune half (best F1), then report it on the test half."""
import csv

with open("ingestion/out/labeled_links_150_scored.csv", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))
for r in rows:
    r["y"] = r["correct"] == "y"
    for c in ("name_score", "sent_score", "nli_score"):
        r[c] = float(r[c])
    r["two_word"] = len(r["shared_words"].split(";")) >= 2

tune = [r for r in rows if r["split"] == "tune"]
test = [r for r in rows if r["split"] == "test"]

def stats(part, keep):
    """kept, correct kept, precision, recall, F1 for a keep(row) rule."""
    kept = [r for r in part if keep(r)]
    tp = sum(r["y"] for r in kept)
    total_y = sum(r["y"] for r in part)
    p = tp / len(kept) if kept else 0
    rec = tp / total_y
    f1 = 2 * p * rec / (p + rec) if p + rec else 0
    return len(kept), tp, p, rec, f1

def best_cutoff(score, first=lambda r: True):
    """Cutoff on `score` with the best F1 on the tune half (only among rows passing `first`)."""
    candidates = sorted({r[score] for r in tune})
    return max(candidates, key=lambda t: stats(tune, lambda r: first(r) and r[score] >= t)[4])

methods = {
    "current linker (keep all)": lambda r: True,
    "2-word rule": lambda r: r["two_word"],
    "names >= 0.6 (Monday's pick)": lambda r: r["name_score"] >= 0.6,
}
for s in ("name_score", "sent_score", "nli_score"):
    t = best_cutoff(s)
    methods[f"{s} >= {t:.3f}"] = lambda r, s=s, t=t: r[s] >= t

# Cascade: low embedding cutoff first (keeps almost all correct links), then NLI decides
t = best_cutoff("nli_score", first=lambda r: r["name_score"] >= 0.4)
methods[f"names >= 0.4, then nli >= {t:.3f}"] = lambda r, t=t: r["name_score"] >= 0.4 and r["nli_score"] >= t

print(f"{'method':38} | {'TUNE kept/correct  P     R     F1':34} | {'TEST kept/correct  P     R     F1'}")
for name, keep in methods.items():
    a = stats(tune, keep)
    b = stats(test, keep)
    print(f"{name:38} | {a[0]:4}/{a[1]:<4}  {a[2]:.0%}  {a[3]:.0%}  {a[4]:.2f}"
          f"        | {b[0]:4}/{b[1]:<4}  {b[2]:.0%}  {b[3]:.0%}  {b[4]:.2f}")