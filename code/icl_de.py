# Hydra-style test for §29 (2026-12-03): direct effect (DE) vs total effect (TE) of an attention band on distant-context ICL.
# Same windows/targets as icl2.py (own context vs foreign far context; targets = positions 450..511).
# Metric: centred target logit (logit[y] - mean logit), like McGrath et al. 2023.
#   G      = mean over targets of clogit(own) - clogit(mix)            (ICL gain in centred logit)
#   TE     = G(base) - G(band mean-ablated)                             (total effect of the band)
#   DE     = what the band's attention outputs add DIRECTLY to G, through the frozen final LayerNorm and unembedding,
#            relative to their mean-ablated value (so DE = TE if nothing downstream reacted).
#   DE - TE > 0  → downstream compensation (Hydra).  DE - TE < 0 → downstream amplification.
# Run: <venv>/bin/python -I icl_de.py <model dir> <text file> <n_windows> "<layers>"   e.g. "8 9 10 11"
import sys, pathlib, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).parent))
md, tf, NW, BAND = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(x) for x in sys.argv[4].split()]
src = open(pathlib.Path(__file__).parent / "icl.py").read()
sys.argv = [sys.argv[0], md, "1", "10", "none"]
import json, re, os
import induction as M
exec(src[src.index("tj = json.load"):src.index("starts =")])
starts = np.linspace(0, len(ids) - 513, NW).astype(int)
nh = M.nh
# mean z per head (same reference windows as icl2.py MEAN=1)
acc = []
for r0 in np.linspace(256, len(ids) - 769, 8).astype(int):
    col = []; M.forward(np.array(ids[r0:r0 + 512]), (), col); acc.append(np.stack(col))
mz = np.mean(acc, 0)                                  # [L, nh, hd]
ABL_L = [int(x) for x in os.environ.get("ABLAYERS", "").split()] or BAND   # path mode: ablate ABLAYERS, read DE of BAND
AB = {(l, h): mz[l, h] for l in ABL_L for h in range(nh)}
W = M.W; g = W["gpt_neox.final_layer_norm.weight"]; _U = M.U.astype(np.float32); Uc = _U - _U.mean(0)  # fp32 centring (12-06; KEEP16 keeps U fp16)   # centred unembedding
att_mean = {l: mz[l].reshape(-1) @ W[f"gpt_neox.layers.{l}.attention.dense.weight"].T + W[f"gpt_neox.layers.{l}.attention.dense.bias"] for l in BAND}

def run(seq, ablate):
    M.ATT_COLLECT = {}
    lg = M.forward(seq, ablate)[0]; C = M.ATT_COLLECT; M.ATT_COLLECT = None
    y = seq[450:512]; t = np.arange(449, 511)
    cl = lg[t, y] - lg[t].mean(-1)                     # centred target logit
    x = C['x'][t]; sd = np.sqrt(((x - x.mean(-1, keepdims=True)) ** 2).mean(-1) + M.eps)
    de = 0
    for l in BAND:
        v = C[l][t] - att_mean[l]; v = v - v.mean(-1, keepdims=True)
        de = de + ((v / sd[:, None]) * g * Uc[y]).sum(-1)   # direct contribution to centred target logit
    return cl, de

rows = []
for w, s0 in enumerate(starts):
    own = np.array(ids[s0:s0 + 512]); f0 = starts[(w + NW // 2) % NW]
    mix = own.copy(); mix[:400] = np.array(ids[f0:f0 + 400])
    ca, da = run(own, ()); cb, db = run(mix, ())
    ka, dka = run(own, AB); kb, dkb = run(mix, AB)
    G = (ca - cb).mean(); Gab = (ka - kb).mean(); DE = (da - db).mean()
    rows.append((G, G - Gab, DE, DE - (dka - dkb).mean()))   # last = drop in BAND's direct effect when ABL_L ablated (path A->B)
r = np.array(rows); rng = np.random.default_rng(0)
if os.environ.get("DUMP"): np.save(os.environ["DUMP"], r)
def ci(a):
    b = [rng.choice(a, len(a)).mean() for _ in range(2000)]; return f"{a.mean():.3f} [{np.quantile(b, .025):.3f}, {np.quantile(b, .975):.3f}]"
print(f"ablate={ABL_L} band={BAND} windows={NW} G={ci(r[:,0])} TE={ci(r[:,1])} DE={ci(r[:,2])} DE-TE={ci(r[:,2]-r[:,1])} "
      f"TE/G={r[:,1].mean()/r[:,0].mean():.2f} DE/G={r[:,2].mean()/r[:,0].mean():.2f} pathDrop={ci(r[:,3])} pathDrop/TE={r[:,3].mean()/r[:,1].mean():.2f}")
