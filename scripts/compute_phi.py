#!/usr/bin/env python
"""Estimate phi_L = tokens(L) / tokens(en) on parallel (human-translated) MLQA questions.

    python scripts/compute_phi.py --langs ar de en --n 1000

Questions are short; a better estimate would use a parallel corpus of full sentences such as FLORES-200,
which also covers Finnish (not in MLQA). That is not implemented yet.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from transformers import AutoTokenizer  # noqa: E402

from mlchunk.data.mlqa import parallel_questions  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", nargs="+", default=["ar", "de", "en"])
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--model", default="BAAI/bge-m3")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model)
    par = parallel_questions(a.langs, n=a.n)
    count = {l: sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts) for l, texts in par.items()}
    phi = {l: round(count[l] / count["en"], 3) for l in a.langs}
    print(json.dumps({"n_parallel_questions": len(par["en"]), "tokens": count, "phi": phi}, indent=1))
    print("\nPaste into an experiment config:\nphi: " + json.dumps(phi))
