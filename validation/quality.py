"""Compare recorded Qwen4 logits at identical prefixes. Requires numpy."""
import argparse
import json
from pathlib import Path
import numpy as np

def read(path):
    row = np.fromfile(path, dtype="<f4").astype(np.float64)
    if row.shape != (248320,) or not np.isfinite(row).all():
        raise ValueError(f"Invalid logits in {path}")
    return row

def probability(row):
    p = np.exp(row - row.max())
    return p / p.sum()

def compare(reference, candidate):
    rows = []
    for case, turn in [("code", 0), ("text", 0), ("agent", 0), ("agent", 1)]:
        for step in range(16):
            name = f"{case}-{turn}-{step}.f32"
            ref = reference / name
            if not ref.exists():
                ref = reference / f"validation-{case}" / f"logits-{turn}-{step}.f32"
            a, b = read(ref), read(candidate / name)
            p, q = probability(a), probability(b)
            norm = np.sqrt(np.sum(a*a) * np.sum(b*b))
            if norm == 0:
                raise ValueError("Undefined cosine")
            rows.append(dict(case=f"{case}-{turn+1}", cosine=float(np.sum(a*b)/norm),
                             same=int(a.argmax() == b.argmax()),
                             top5=int(np.count_nonzero(b > b[a.argmax()]) < 5),
                             tv=float(np.abs(p-q).sum()/2)))
    def summary(group):
        return dict(steps=len(group), mean_cosine=np.mean([r["cosine"] for r in group]),
                    minimum_cosine=min(r["cosine"] for r in group),
                    top1=sum(r["same"] for r in group), top5=sum(r["top5"] for r in group),
                    mean_total_variation=np.mean([r["tv"] for r in group]))
    return {"overall":summary(rows),**{key:summary([r for r in rows if r["case"]==key])
                                     for key in sorted(set(r["case"] for r in rows))}}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.candidate), indent=2))
