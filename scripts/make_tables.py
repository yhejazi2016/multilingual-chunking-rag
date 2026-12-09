#!/usr/bin/env python
"""Build the results table, Kendall's tau across languages, and paired significance tests.

    python scripts/make_tables.py results/smoke

Every number in a report should come from this script's output.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mlchunk.evaluate.stats import holm, kendall_tau_b, paired_randomization  # noqa: E402


def main(run_dir: Path, level: str, metric: str, ref_lang: str) -> str:
    rows = json.loads((run_dir / "metrics.json").read_text(encoding="utf-8"))
    pq = json.loads((run_dir / "per_query.json").read_text(encoding="utf-8"))
    sanity = json.loads((run_dir / "sanity.json").read_text(encoding="utf-8"))
    rows = [r for r in rows if r["level"] == level]
    datas = list(dict.fromkeys(r["data"] for r in rows))
    systems = list(dict.fromkeys(r["system"] for r in rows))
    metrics = [k for k in rows[0] if "@" in k]
    get = {(r["data"], r["system"]): r for r in rows}
    out = [f"## Results ({level}-level labels)\n"]
    head = "| system | " + " | ".join(f"{d} {m}" for d in datas for m in metrics) + " |"
    out += [head, "|" + "---|" * (1 + len(datas) * len(metrics))]
    for s in systems:
        cells = [f"{get[(d, s)][m]:.3f}" if (d, s) in get else "-" for d in datas for m in metrics]
        out.append(f"| {s} | " + " | ".join(cells) + " |")
    out.append("\nqueries per dataset: " + ", ".join(f"{d}={get[(d, systems[0])]['n_queries']}" for d in datas))

    dense = [s for s in systems if s.startswith("dense:") and "+" not in s]  # "+..." = ablation variants
    ref = next((d for d in datas if d.endswith(f"_{ref_lang}")), None)
    if ref and len(dense) >= 3:
        out.append(f"\n## Does the strategy ranking transfer? Kendall's tau-b vs {ref} ({metric}, dense strategies)\n")
        x = [get[(ref, s)][metric] for s in dense]
        for d in datas:
            if d != ref:
                y = [get[(d, s)][metric] for s in dense]
                out.append(f"- {d}: tau = {kendall_tau_b(x, y):.2f} (n = {len(dense)} strategies; "
                           "with this few strategies tau is very coarse)")

    out.append(f"\n## Paired randomization tests on {metric} (Holm-corrected within each dataset)\n")
    for d in datas:
        pvals, diffs = {}, {}
        for a, b in itertools.combinations(dense, 2):
            ka, kb = f"{d}|{a}|{level}", f"{d}|{b}|{level}"
            qs = sorted(set(pq[ka][metric]) & set(pq[kb][metric]))
            va = np.array([pq[ka][metric][q] for q in qs])
            vb = np.array([pq[kb][metric][q] for q in qs])
            pvals[(a, b)] = paired_randomization(va, vb)
            diffs[(a, b)] = va.mean() - vb.mean()
        adj = holm(pvals)
        out.append(f"**{d}**\n")
        for (a, b), p in adj.items():
            out.append(f"- {a} - {b}: diff = {diffs[(a, b)]:+.3f}, p_holm = {p:.3f}")
        out.append("")

    out.append("## Sanity checks (label projection and chunk lengths)\n")
    out.append("| dataset | chunker | size | chunks | tokens mean [p10, p90] | gold spans projected |")
    out.append("|---|---|---|---|---|---|")
    for d, s in sanity.items():
        for c, st in s["chunkers"].items():
            out.append(f"| {d} | {c} | {st['size']} | {st['n_chunks']} | {st['tokens_mean']:.0f} "
                       f"[{st['tokens_p10']:.0f}, {st['tokens_p90']:.0f}] | {st['projection_rate']:.1%} |")
    text = "\n".join(out)
    (run_dir / f"tables_{level}.md").write_text(text, encoding="utf-8")
    return text


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--level", default="article", choices=["article", "chunk"])
    ap.add_argument("--metric", default="ndcg@10")
    ap.add_argument("--ref-lang", default="en")
    a = ap.parse_args()
    print(main(a.run_dir, a.level, a.metric, a.ref_lang))
