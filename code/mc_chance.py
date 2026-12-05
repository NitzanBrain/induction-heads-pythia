"""Monte Carlo check of the exact chance level used by compose_map.py EXACT=1 (2026-12-05).
Random centred Gaussian writers are rotation-invariant within the centred subspace, so mean(score^2)*(D-1) should be 1.
usage: python -I mc_chance.py <model_dir> [n]"""
import sys, os, numpy as np
n = int(sys.argv[2]) if len(sys.argv) > 2 else 400
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "compose.py")).read(); src = src[:src.index("rng = np.random")]
sys.argv = ["compose.py", sys.argv[1], "0"]; g = {}; exec(compile(src, "compose.py", "exec"), g)
D, hd = g["D"], g["hd"]; rng = np.random.default_rng(1)
print(f"# model={os.path.abspath(sys.argv[1])} D={D} n={n}")
for (l, h) in [(17, 11), (18, 8), (12, 3)]:
    r = g["heads"](l)[h]; g["prep_reader"](r)
    s = np.array([g["scores"](*g["prep_writer"](rng.standard_normal((D, hd)), rng.standard_normal((hd, D))), r) for _ in range(n)])
    m = (s ** 2).mean(0) * (D - 1); se = (s ** 2).std(0) * (D - 1) / np.sqrt(n)
    print(f"reader L{l}H{h}: mean score^2*(D-1)  K {m[0]:.3f}±{se[0]:.3f}  Q {m[1]:.3f}±{se[1]:.3f}  V {m[2]:.3f}±{se[2]:.3f}")
