"""Raters per item from each processed file's human targets (`human.n_raters`), by split and for groups of splits.

    uv run python scripts/rater_counts.py --data data/processed/koniq10k.jsonl data/processed/crema_d.jsonl \
        [--groups train+gold_test gold_test all] [--out results/rater_counts.md]

An item is one source item (`lineage.source_id`: a clip, object or photo), counted once even if several rows or questions
carry it; its rater count is the largest n_raters over its questions (the report says where questions differ). Items
with no human target are counted separately. Read-only: no model, no GPU.
"""
import argparse, collections, pathlib

import numpy as np

from decisivelm.data.dataset import load_records


def describe(v) -> str:
    if not v:
        return "| 0 | — | — | — | — |"
    v = np.asarray(v)
    return f"| {len(v):,} | {np.median(v):g} | {v.mean():.1f} | {v.min()} | {v.max()} |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=pathlib.Path, nargs="+", required=True)
    ap.add_argument("--groups", nargs="+", default=["train+gold_test", "gold_test", "all"],
                    help="split groups to summarise, splits joined by '+'; 'all' is every split")
    ap.add_argument("--out", type=pathlib.Path)
    a = ap.parse_args()
    lines = ["# Raters per item", "",
             "From each processed file's human targets (`human.n_raters`), one count per source item (clip, object or "
             "photo; `lineage.source_id`), its largest over questions. Produced by:", "", "```",
             "uv run python scripts/rater_counts.py --data " + " ".join(str(p) for p in a.data)
             + " --groups " + " ".join(a.groups) + (f" --out {a.out}" if a.out else ""), "```", ""]
    for path in a.data:
        items = {}            # source_id -> (split, n_raters or None)
        split_of, differ, unrated, splits_seen = {}, 0, 0, collections.Counter()
        for r in load_records(path):
            sid = r.lineage.source_id
            ns = [t.human.n_raters for t in r.targets.values() if t.human is not None and t.human.n_raters]
            if len(set(ns)) > 1:
                differ += 1
            n = max(ns) if ns else None
            if sid in items:
                assert items[sid][0] == r.split, f"{path.stem}: {sid} in two splits"
                prev = items[sid][1]
                n = max(x for x in (prev, n) if x is not None) if (prev or n) else None
            items[sid] = (r.split, n)
        by_split = collections.defaultdict(list)
        for split, n in items.values():
            splits_seen[split] += 1
            if n is None:
                unrated += 1
            else:
                by_split[split].append(n)
        lines += [f"## {path.stem}", "",
                  "Items per split: " + ", ".join(f"{s} {c:,}" for s, c in sorted(splits_seen.items())) + ".", "",
                  "| Items | n items | median raters | mean | min | max |", "|---|---|---|---|---|---|"]
        for s in sorted(by_split):
            lines.append(f"| {s} " + describe(by_split[s]))
        for g in a.groups:
            members = sorted(by_split) if g == "all" else g.split("+")
            lines.append(f"| **{g.replace('+', ' + ')}** " + describe([n for s in members for n in by_split[s]]))
        notes = []
        if unrated:
            notes.append(f"{unrated:,} item(s) with no human rater count, left out above.")
        if differ:
            notes.append(f"{differ:,} row(s) whose questions have different rater counts (the largest is used).")
        lines += [""] + ([" ".join(notes), ""] if notes else [])
    text = "\n".join(lines)
    print(text)
    if a.out:
        a.out.write_text(text)


if __name__ == "__main__":
    main()
