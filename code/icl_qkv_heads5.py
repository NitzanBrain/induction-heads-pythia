# 2026-12-08 r65 (icl_qkv_heads5.py): Q-only and Q+K routes per head, to confirm the r64 Q-side effect directly.
# 2026-12-07 r63 (icl_qkv_heads3.py): per-head K vs QK vs ALL pathDrop, to localise the 1B K>all puzzle.
# 2026-12-04 per-head version (icl_qkv_heads.py): K-route pathDrop per L16–19 head.
# 2026-12-04 §30 follow-up: does the L8–11 -> L16–19 route enter L16–19 attention through Q, K or V?
# For each layer l in BAND, recompute its attention output with q/k/v taken from the residual of the run where ABLAYERS are
# mean-ablated, the rest from the clean run; read its direct effect on the centred target logit (clean final LN scale).
# pathDrop_X = DE(clean) - DE(X from ablated), on G = own - mix. 'all' should be close to r43's L16–19 pathDrop.
# Run (template from icl_qkv.py; 1B runs used KEEP16=1 ABLAYERS="5 6 7" and band "11 12"): ABLAYERS="8 9 10 11" <venv>/bin/python -I icl_qkv_heads5.py <model dir> <text> <n_windows> "16 17 18 19"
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
    out = {"clean": [], "k": [], "q": [], "qk": [], "kv": [], "all": []}
    for l in BAND:
        c = qkv_of(Rc[l], l); a = qkv_of(Ra[l], l)
        out["clean"].append(de(att_out(l, *c)))
        out["k"].append(de(att_out(l, c[0], a[1], c[2])))
        out["q"].append(de(att_out(l, a[0], c[1], c[2])))
        out["qk"].append(de(att_out(l, a[0], a[1], c[2])))
        out["kv"].append(de(att_out(l, c[0], a[1], a[2])))
        out["all"].append(de(att_out(l, *a)))
    return {k: np.concatenate(v) for k, v in out.items()}

rows = []
for w, s0 in enumerate(starts):
    own = np.array(ids[s0:s0 + 512]); f0 = starts[(w + NW // 2) % NW]
    mix = own.copy(); mix[:400] = np.array(ids[f0:f0 + 400])
    o, m = run(own), run(mix)
    Gc = o["clean"] - m["clean"]
    rows.append(np.stack([Gc - (o[x] - m[x]) for x in ("k", "q", "qk", "kv", "all")]))   # [5, heads]
    print(w, " ".join(f"{x}={rows[-1][i].sum():.3f}" for i, x in enumerate(("k", "q", "qk", "kv", "all"))), flush=True)
r = np.array(rows)   # [W, 5, H]
if os.environ.get("DUMP"): np.save(os.environ["DUMP"], r)
rng = np.random.default_rng(0)
# per-head K - all difference (the puzzle): which heads carry K > all?
dka = r[:, 0] - r[:, 4]; mean = dka.mean(0); order = np.argsort(-np.abs(mean))
print(f"K-all: total {mean.sum():.4f}; top5 |share| {np.abs(mean[order[:5]]).sum()/np.abs(mean).sum():.2f}; positive {int((mean>0).sum())}/{len(mean)}")
for h in order[:8]:
    b = [rng.choice(dka[:, h], len(dka)).mean() for _ in range(1000)]
    print(f"  K-all L{BAND[h // nh]}H{h % nh}: {mean[h]:.4f} [{np.quantile(b,.025):.4f}, {np.quantile(b,.975):.4f}]  (K {r[:,0,h].mean():.4f}, q {r[:,1,h].mean():.4f}, qk {r[:,2,h].mean():.4f}, kv {r[:,3,h].mean():.4f}, all {r[:,4,h].mean():.4f})")
for j, nm in enumerate(["K", "Q", "QK", "KV", "ALL"]):
    mean = r[:, j].mean(0); order = np.argsort(-mean); tot = mean.sum()
    print(f"{nm}: total {tot:.3f}; top5 share {mean[order[:5]].sum()/tot:.2f}; top10 {mean[order[:10]].sum()/tot:.2f}; positive {int((mean>0).sum())}/{len(mean)}")
    for h in order[:8]:
        b = [rng.choice(r[:, j, h], len(r)).mean() for _ in range(1000)]
        print(f"  L{BAND[h // nh]}H{h % nh}: {mean[h]:.4f} [{np.quantile(b,.025):.4f}, {np.quantile(b,.975):.4f}]")
for nm in ("L12H0", "L11H0"):
    l, hh = int(nm[1:3]), int(nm.split("H")[1]); h = BAND.index(l) * nh + hh
    print(nm, " ".join(f"{x}={r[:, j, h].mean():.4f}" for j, x in enumerate(("k", "q", "qk", "kv", "all"))), f"q+k-qk={r[:,1,h].mean()+r[:,0,h].mean()-r[:,2,h].mean():.4f}")
