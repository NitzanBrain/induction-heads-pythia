# Paired (K-only - V-only) path-patch drop with a 95% percentile bootstrap CI over windows (10000 resamples, seed 0).
# Reads the per-window rows '<n> q=.. k=.. v=.. qk=.. all=..' of an icl_qkv.py log, one block per '== <text>' header.
# Run: python -I paired_kv.py results/r59.log
import re, sys, numpy as np
for blk in open(sys.argv[1]).read().split("== ")[1:]:
    rows = [dict(re.findall(r"(\w+)=(-?[\d.]+)", l)) for l in blk.splitlines() if re.match(r"^\d+ q=", l)]
    k, v, a = (np.array([float(r[x]) for r in rows]) for x in ("k", "v", "all"))
    idx = np.random.default_rng(0).integers(0, len(k), (10000, len(k)))
    d = k - v; lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    print(f"{blk.split()[0]} n={len(k)} K-V={d.mean():.3f} [{lo:.3f}, {hi:.3f}] K/all={k.mean() / a.mean():.2f}")
