"""
aggregate.py – combine run_summary.json files across seeds and compare methods.

    python scripts/aggregate.py <dir> [<dir> …] --by scorer tier --metric acc_test --paired-ref scorer=l1

Every run_summary.json under the given directories is read. Runs are grouped by the --by fields; for each group
the script prints n, mean, standard deviation and a 95% confidence interval (Student t) of --metric. With
--paired-ref field=value, it also prints, per group, the mean paired difference to the reference group over the
seeds both have, with its 95% CI (the paired comparison the study's success criterion uses).
Writes aggregate.csv next to the first directory.
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats


def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float("nan"), float("nan")
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def main():
    # The table header prints "Δ", which a Windows console's default encoding (cp1252) cannot encode.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--by", nargs="+", default=["scorer", "tier"])
    ap.add_argument("--metric", default="acc_test")
    ap.add_argument("--paired-ref", help="field=value identifying the reference group, e.g. scorer=l1")
    args = ap.parse_args()

    runs = []
    for d in args.dirs:
        for p in Path(d).rglob("run_summary.json"):
            s = json.loads(p.read_text(encoding="utf-8"))
            s["_path"] = str(p.parent)
            runs.append(s)
    if not runs:
        raise SystemExit("no run_summary.json found")

    groups = defaultdict(dict)
    for r in runs:
        if args.metric not in r:
            continue
        groups[tuple(r.get(b) for b in args.by)][r["seed"]] = r[args.metric]

    ref = None
    if args.paired_ref:
        f, _, v = args.paired_ref.partition("=")
        i = args.by.index(f)
        ref = {k: g for k, g in groups.items() if str(k[i]) == v}

    rows = []
    print(f"{' / '.join(args.by):40s} {'n':>3s} {'mean':>8s} {'std':>7s} {'95% CI':>18s}" +
          ("   paired Δ vs ref [95% CI]" if ref else ""))
    for key, by_seed in sorted(groups.items(), key=lambda kv: str(kv[0])):
        x = np.array(list(by_seed.values()))
        lo, hi = ci95(x)
        row = dict(zip(args.by, key), n=len(x), mean=x.mean(), std=x.std(ddof=1) if len(x) > 1 else 0.0,
                   ci_lo=lo, ci_hi=hi)
        line = f"{' / '.join(map(str, key)):40s} {len(x):3d} {x.mean():8.3f} {row['std']:7.3f} [{lo:7.3f}, {hi:7.3f}]"
        if ref:
            i = args.by.index(args.paired_ref.partition("=")[0])
            rk = [k for k in ref if all(k[m] == key[m] for m in range(len(key)) if m != i)]
            if rk:
                rs = ref[rk[0]]
                seeds = sorted(set(by_seed) & set(rs))
                d = np.array([by_seed[s] - rs[s] for s in seeds])
                if len(d):
                    dlo, dhi = ci95(d)
                    row.update(paired_n=len(d), paired_mean=d.mean(), paired_lo=dlo, paired_hi=dhi)
                    line += f"   {d.mean():+.3f} [{dlo:+.3f}, {dhi:+.3f}] (n={len(d)})"
        print(line)
        rows.append(row)

    out = Path(args.dirs[0]) / "aggregate.csv"
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader(); w.writerows(rows)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
