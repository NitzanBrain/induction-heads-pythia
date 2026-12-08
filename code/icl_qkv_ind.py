# icl_qkv_ind.py (2026-12-06): attention MASS on induction targets (j<i with ids[j-1]==ids[i]) at target queries 449..510, L11-12 heads averaged.
# Reports clean mass and drop (clean - variant) for q, k, qk. Prediction (logged before run): drop_k > drop_qk on Sherlock.
# Derived from icl_qkv_kl.py: attention-pattern shift test for the K>all puzzle (RESULT-1B.md). Same setup as icl_qkv.py.
# For each layer in BAND, KL(clean pattern || patched pattern) at target queries 449..510, averaged over heads, own-context windows only.
# Variants: q, k, qk (all = qk pattern; V does not change the pattern). Hypothesis: KL(k) > KL(qk).
# Original header: 2026-12-04 §30 follow-up: does the L8–11 -> L16–19 route enter L16–19 attention through Q, K or V?
# For each layer l in BAND, recompute its attention output with q/k/v taken from the residual of the run where ABLAYERS are
# mean-ablated, the rest from the clean run; read its direct effect on the centred target logit (clean final LN scale).
# pathDrop_X = DE(clean) - DE(X from ablated), on G = own - mix. 'all' should be close to r43's L16–19 pathDrop.
# Run (template from icl_qkv.py; 1B runs used KEEP16=1 ABLAYERS="5 6 7" and band "11 12"): ABLAYERS="8 9 10 11" <venv>/bin/python -I icl_qkv_ind.py <model dir> <text> <n_windows> "16 17 18 19"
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


def pat(q, k):
    s = q @ k.transpose(0, 2, 1) / np.sqrt(hd) + mask
    s = np.exp(s - s.max(-1, keepdims=True)); return s / s.sum(-1, keepdims=True)
t = np.arange(449, 511)
def mass(p, seq):
    tot, n = 0.0, 0
    for i in t:
        js = [j for j in range(1, i + 1) if seq[j - 1] == seq[i]]   # NOTE (review 2026-12-08): includes j=i when seq[i-1]==seq[i] (a repeated token attending to itself); the header says j<i. Kept as run for r62; fix = range(1, i).
        if js: tot += p[:, i, js].sum(-1).mean(); n += 1
    return tot / max(n, 1)
VAR = {"q": (1, 0), "k": (0, 1), "qk": (1, 1)}
rows = []
for w, s0 in enumerate(starts):
    seq = np.array(ids[s0:s0 + 512])
    M.RESID_COLLECT = {}; M.ATT_COLLECT = {}; M.forward(seq, ()); Rc = M.RESID_COLLECT
    M.RESID_COLLECT = {}; M.ATT_COLLECT = None; M.forward(seq, AB); Ra = M.RESID_COLLECT; M.RESID_COLLECT = None
    row = [0.0] * (len(VAR) + 1)
    for l in BAND:
        c = qkv_of(Rc[l], l); a = qkv_of(Ra[l], l); mc = mass(pat(c[0], c[1]), seq)
        row[0] += mc / len(BAND)
        for i, (k, m) in enumerate(VAR.items()):
            row[i + 1] += (mc - mass(pat(a[0] if m[0] else c[0], a[1] if m[1] else c[1]), seq)) / len(BAND)
    rows.append(row); print(w, f"clean={row[0]:.4f} " + " ".join(f"{k}={r:.4f}" for k, r in zip(VAR, row[1:])), flush=True)
r = np.array(rows); rng = np.random.default_rng(0); idx = rng.integers(0, len(r), (10000, len(r)))
def ci(a): lo, hi = np.percentile(a[idx].mean(1), [2.5, 97.5]); return f"{a.mean():.4f} [{lo:.4f}, {hi:.4f}]"
print(f"ablate={ABL_L} band={BAND} windows={NW} mass_clean={ci(r[:, 0])} " + " ".join(f"drop_{k}={ci(r[:, i + 1])}" for i, k in enumerate(VAR)) + f" drop_k-drop_qk={ci(r[:, 2] - r[:, 3])}")
