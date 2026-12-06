# Per-head version of icl_de.py path mode (2026-12-03): ablate ABLAYERS (mean), read each head's direct effect (DE) in BAND
# on the centred-logit ICL gain, in base and ablated runs. pathDrop_h = DE_h(base) - DE_h(ablated).
# Run: <venv>/bin/python -I icl_heads.py <model dir> <text> <n_windows> "<band layers>" ; env ABLAYERS="8 9 10 11"
import sys, pathlib, numpy as np, os
sys.path.insert(0, str(pathlib.Path(__file__).parent))
md, tf, NW, BAND = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(x) for x in sys.argv[4].split()]
src = open(pathlib.Path(__file__).parent / "icl.py").read()
sys.argv = [sys.argv[0], md, "1", "10", "none"]
import json, re
import induction as M
exec(src[src.index("tj = json.load"):src.index("starts =")])
starts = np.linspace(0, len(ids) - 513, NW).astype(int); nh, hd = M.nh, M.hd
acc = []
for r0 in np.linspace(256, len(ids) - 769, 8).astype(int):
    col = []; M.forward(np.array(ids[r0:r0 + 512]), (), col); acc.append(np.stack(col))
mz = np.mean(acc, 0)
ABL_L = [int(x) for x in os.environ["ABLAYERS"].split()]
AB = {(l, h): mz[l, h] for l in ABL_L for h in range(nh)}
W = M.W; g = W["gpt_neox.final_layer_norm.weight"]; _U = M.U.astype(np.float32); Uc = _U - _U.mean(0)  # fp32 centring (12-06; KEEP16 keeps U fp16)
WO = {l: W[f"gpt_neox.layers.{l}.attention.dense.weight"] for l in BAND}   # [D, D], column block h*hd:(h+1)*hd = head h
def run(seq, ablate):
    M.ATT_COLLECT = {}; M.forward(seq, ablate); C = M.ATT_COLLECT; M.ATT_COLLECT = None
    y = seq[450:512]; t = np.arange(449, 511)
    x = C['x'][t]; sd = np.sqrt(((x - x.mean(-1, keepdims=True)) ** 2).mean(-1) + M.eps)
    out = np.zeros((len(BAND), nh))
    for i, l in enumerate(BAND):
        z = C[(l, 'z')][:, t]                                   # [nh, 62, hd]
        for h in range(nh):
            v = (z[h] - mz[l, h]) @ WO[l][:, h * hd:(h + 1) * hd].T   # relative to the head's mean output
            v = v - v.mean(-1, keepdims=True)
            out[i, h] = ((v / sd[:, None]) * g * Uc[y]).sum(-1).mean()
    return out
R = []
for w, s0 in enumerate(starts):
    own = np.array(ids[s0:s0 + 512]); f0 = starts[(w + NW // 2) % NW]
    mix = own.copy(); mix[:400] = np.array(ids[f0:f0 + 400])
    base = run(own, ()) - run(mix, ()); abl = run(own, AB) - run(mix, AB)
    R.append(np.stack([base, abl]))
R = np.array(R)                                                 # [NW, 2, band, nh]
if os.environ.get("DUMP"): np.save(os.environ["DUMP"], R)
de, drop = R[:, 0].mean(0), (R[:, 0] - R[:, 1]).mean(0)
rng = np.random.default_rng(0)
order = np.dstack(np.unravel_index(np.argsort(-drop.ravel()), drop.shape))[0]
print(f"ablate={ABL_L} band={BAND} windows={NW} total pathDrop={drop.sum():.3f} total DE={de.sum():.3f}")
for i, h in order[:12]:
    d = R[:, 0, i, h] - R[:, 1, i, h]; b = [rng.choice(d, len(d)).mean() for _ in range(1000)]
    print(f"L{BAND[i]}H{h}: pathDrop {d.mean():+.3f} [{np.quantile(b,.025):+.3f}, {np.quantile(b,.975):+.3f}]  DE(base) {de[i,h]:+.3f}")
