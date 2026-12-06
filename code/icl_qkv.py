# 2026-12-04 §30 follow-up: does the L8–11 -> L16–19 route enter L16–19 attention through Q, K or V?
# For each layer l in BAND, recompute its attention output with q/k/v taken from the residual of the run where ABLAYERS are
# mean-ablated, the rest from the clean run; read its direct effect on the centred target logit (clean final LN scale).
# pathDrop_X = DE(clean) - DE(X from ablated), on G = own - mix. 'all' should be close to r43's L16–19 pathDrop.
# Run: ABLAYERS="8 9 10 11" <venv>/bin/python -I icl_qkv.py <model dir> <text> <n_windows> "16 17 18 19"
import sys, pathlib, numpy as np, os
sys.path.insert(0, str(pathlib.Path(__file__).parent))
md, tf, NW, BAND = sys.argv[1], sys.argv[2], int(sys.argv[3]), [int(x) for x in sys.argv[4].split()]
src = open(pathlib.Path(__file__).parent / "icl.py").read()
sys.argv = [sys.argv[0], md, "1", "10", "none"]
import json, re
import induction as M
exec(src[src.index("tj = json.load"):src.index("starts =")])
starts = np.linspace(0, len(ids) - 513, NW).astype(int)
nh, hd, W = M.nh, M.hd, M.W
acc = []
for r0 in np.linspace(256, len(ids) - 769, 8).astype(int):
    col = []; M.forward(np.array(ids[r0:r0 + 512]), (), col); acc.append(np.stack(col))
mz = np.mean(acc, 0)
ABL_L = [int(x) for x in os.environ.get("ABLAYERS", "8 9 10 11").split()]
AB = {(l, h): mz[l, h] for l in ABL_L for h in range(nh)}
g = W["gpt_neox.final_layer_norm.weight"]; _U = M.U.astype(np.float32); Uc = _U - _U.mean(0)  # fp32 centring (12-06; KEEP16 keeps U fp16)
T = 512; mask = np.triu(np.full((T, T), -1e10, np.float32), 1)

def qkv_of(x, l):
    p = f"gpt_neox.layers.{l}."; h = M.ln(x, p + "input_layernorm")
    a = (h @ W[p + "attention.query_key_value.weight"].T + W[p + "attention.query_key_value.bias"]).reshape(T, nh, 3 * hd).transpose(1, 0, 2)
    return M.rope(a[..., :hd], T), M.rope(a[..., hd:2 * hd], T), a[..., 2 * hd:]

def att_out(l, q, k, v):
    s = q @ k.transpose(0, 2, 1) / np.sqrt(hd) + mask
    s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
    p = f"gpt_neox.layers.{l}."
    return (s @ v).transpose(1, 0, 2).reshape(T, -1) @ W[p + "attention.dense.weight"].T + W[p + "attention.dense.bias"]

VAR = {"q": (1, 0, 0), "k": (0, 1, 0), "v": (0, 0, 1), "qk": (1, 1, 0), "all": (1, 1, 1)}
def run(seq):
    M.RESID_COLLECT = {}; M.ATT_COLLECT = {}; M.forward(seq, ()); Rc = M.RESID_COLLECT; xf = M.ATT_COLLECT['x']
    M.RESID_COLLECT = {}; M.ATT_COLLECT = None; M.forward(seq, AB); Ra = M.RESID_COLLECT; M.RESID_COLLECT = None
    y = seq[450:512]; t = np.arange(449, 511)
    x = xf[t]; sd = np.sqrt(((x - x.mean(-1, keepdims=True)) ** 2).mean(-1) + M.eps)
    def de(a):
        v = a[t]; v = v - v.mean(-1, keepdims=True); return ((v / sd[:, None]) * g * Uc[y]).sum(-1).mean()
    out = {k: 0.0 for k in ["clean"] + list(VAR)}
    for l in BAND:
        c = qkv_of(Rc[l], l); a = qkv_of(Ra[l], l)
        out["clean"] += de(att_out(l, *c))
        for k, m in VAR.items():
            out[k] += de(att_out(l, *[a[i] if m[i] else c[i] for i in range(3)]))
    return out

rows = []
for w, s0 in enumerate(starts):
    own = np.array(ids[s0:s0 + 512]); f0 = starts[(w + NW // 2) % NW]
    mix = own.copy(); mix[:400] = np.array(ids[f0:f0 + 400])
    o, m = run(own), run(mix)
    G = {k: o[k] - m[k] for k in o}
    rows.append([G["clean"] - G[k] for k in VAR])
    print(w, " ".join(f"{k}={r:.3f}" for k, r in zip(VAR, rows[-1])), flush=True)
r = np.array(rows); rng = np.random.default_rng(0)
if os.environ.get("DUMP"): np.save(os.environ["DUMP"], r)
def ci(a):
    b = [rng.choice(a, len(a)).mean() for _ in range(2000)]; return f"{a.mean():.3f} [{np.quantile(b, .025):.3f}, {np.quantile(b, .975):.3f}]"
print(f"ablate={ABL_L} band={BAND} windows={NW} " + " ".join(f"pathDrop_{k}={ci(r[:, i])}" for i, k in enumerate(VAR)))
