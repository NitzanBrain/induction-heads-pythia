# 2026-12-04 per-head version (icl_qkv_heads.py): K-route pathDrop per L16–19 head.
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
    z = s @ v; WO = W[f"gpt_neox.layers.{l}.attention.dense.weight"]
    return np.stack([z[h] @ WO[:, h * hd:(h + 1) * hd].T for h in range(nh)])   # [nh, T, D], bias dropped (cancels)

VAR = {"q": (1, 0, 0), "k": (0, 1, 0), "v": (0, 0, 1), "qk": (1, 1, 0), "all": (1, 1, 1)}
def run(seq):
    M.RESID_COLLECT = {}; M.ATT_COLLECT = {}; M.forward(seq, ()); Rc = M.RESID_COLLECT; xf = M.ATT_COLLECT['x']
    M.RESID_COLLECT = {}; M.ATT_COLLECT = None; M.forward(seq, AB); Ra = M.RESID_COLLECT; M.RESID_COLLECT = None
    y = seq[450:512]; t = np.arange(449, 511)
    x = xf[t]; sd = np.sqrt(((x - x.mean(-1, keepdims=True)) ** 2).mean(-1) + M.eps)
    def de(a):   # a [nh,T,D] -> per-head DE [nh]
        v = a[:, t]; v = v - v.mean(-1, keepdims=True); return ((v / sd[None, :, None]) * g * Uc[y][None]).sum(-1).mean(-1)
    out = {"clean": [], "k": [], "q": []}
    for l in BAND:
        c = qkv_of(Rc[l], l); a = qkv_of(Ra[l], l)
        out["clean"].append(de(att_out(l, *c)))
        out["k"].append(de(att_out(l, c[0], a[1], c[2])))
        out["q"].append(de(att_out(l, a[0], c[1], c[2])))
    return {k: np.concatenate(v) for k, v in out.items()}

rows = []
for w, s0 in enumerate(starts):
    own = np.array(ids[s0:s0 + 512]); f0 = starts[(w + NW // 2) % NW]
    mix = own.copy(); mix[:400] = np.array(ids[f0:f0 + 400])
    o, m = run(own), run(mix)
    Gc = o["clean"] - m["clean"]
    rows.append(np.stack([Gc - (o["k"] - m["k"]), Gc - (o["q"] - m["q"])]))   # [2, heads]
    print(w, f"k_total={rows[-1][0].sum():.3f} q_total={rows[-1][1].sum():.3f}", flush=True)
r = np.array(rows)   # [W, 2, H]
if os.environ.get("DUMP"): np.save(os.environ["DUMP"], r)
rng = np.random.default_rng(0)
for j, nm in enumerate(["K", "Q"]):
    mean = r[:, j].mean(0); order = np.argsort(-mean); tot = mean.sum()
    print(f"{nm}: total {tot:.3f}; top5 share {mean[order[:5]].sum()/tot:.2f}; top10 {mean[order[:10]].sum()/tot:.2f}; positive {int((mean>0).sum())}/{len(mean)}")
    for h in order[:8]:
        b = [rng.choice(r[:, j, h], len(r)).mean() for _ in range(1000)]
        print(f"  L{BAND[h // nh]}H{h % nh}: {mean[h]:.4f} [{np.quantile(b,.025):.4f}, {np.quantile(b,.975):.4f}]")
