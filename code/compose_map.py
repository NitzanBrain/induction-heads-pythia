"""Layer x layer map of mean Q/K/V composition ratio (score/chance), reusing compose.py definitions. 2026-12-05.
usage: python -I compose_map.py <model_dir> [nrand]  -> prints K/V tilt matrix and saves compose_map.npy (DUMP env)"""
import sys, os, numpy as np
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "compose.py")).read()
src = src[:src.index("rng = np.random")]
g = {"__name__": "compose_lib"}; exec(compile(src, "compose.py", "exec"), g)
L, nh, D, hd = g["L"], g["nh"], g["D"], g["hd"]
rng = np.random.default_rng(0)
H = {l: g["heads"](l) for l in range(L)}
for l in H:
    for r in H[l]: g["prep_reader"](r)
EXACT = bool(os.environ.get("EXACT"))  # squared score x (D-1): exact chance = 1 under Haar rotation on the centred stream (Wang 2026, Prop. 5)
rand = [] if EXACT else [g["prep_writer"](rng.standard_normal((D, hd)), rng.standard_normal((hd, D))) for _ in range(g["NR"])]
chance = {(l, h): (np.ones(3) if EXACT else np.mean([g["scores"](*w, r) for w in rand], 0)) for l in range(1, L) for h, r in enumerate(H[l])}
f = (lambda s: np.array(s) ** 2 * (D - 1)) if EXACT else np.array
M = np.full((L, L, 3), np.nan)
for l1 in range(L - 1):
    pw = [g["prep_writer"](w["o"], w["v"]) for w in H[l1]]
    for l2 in range(l1 + 1, L):
        M[l1, l2] = np.mean([f(g["scores"](*w, r)) / chance[(l2, h)] for w in pw for h, r in enumerate(H[l2])], 0)
np.save(os.environ.get("DUMP", "compose_map.npy"), M)
print(f"# model={os.path.abspath(sys.argv[1])} L={L} nh={nh} D={D} EXACT={int(EXACT)} NOROT={int(g['NOROT'])} NR={g['NR']} ratio={'score^2*(D-1)' if EXACT else 'score/mean(random-writer score)'}")
for i, m in enumerate(["K", "Q", "V", "K/V", "Q/V"]):
    X = M[..., i] if i < 3 else M[..., 0 if m == "K/V" else 1] / M[..., 2]
    print(f"\n{m} (rows writer layer, cols reader layer)\n     " + " ".join(f"{c:>4}" for c in range(L)))
    for r in range(L - 1):
        print(f"{r:>4} " + " ".join("   ." if np.isnan(X[r, c]) else f"{X[r, c]:4.2f}" for c in range(L)))
