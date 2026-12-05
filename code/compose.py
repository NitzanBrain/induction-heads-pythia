"""Weight-only Q/K/V composition scores (Elhage et al. 2021) between writer-band heads and reader-band heads.
2026-12-05, Nitzan. Own test for article §3: do L8-11 heads compose with L16-19 via K/Q more than via V, from weights alone?
LN gains folded (G), LN mean-centering projected out (P) on the writer output. Rotary rotation not applied (rotary dims kept as content unless NOROT=1); biases ignored; ALL reads (q,k,v of readers, v of writers) and writer outputs projected to the centred subspace;
variant NOROT=1 drops the rotary dims of Q/K. Chance = random Gaussian writers (same shape/rank), per reader & metric.
usage: python -I compose.py <model_dir> [nrand]"""
import sys, json, struct, pathlib, os
import numpy as np

d = pathlib.Path(sys.argv[1]); cfg = json.load(open(d / "config.json"))
NR = int(sys.argv[2]) if len(sys.argv) > 2 else 64
D, nh, L = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_hidden_layers"]
hd = D // nh; rd = int(hd * cfg["rotary_pct"])
NOROT = bool(os.environ.get("NOROT"))

def load(path, want):
    f = open(path, "rb"); n = struct.unpack("<Q", f.read(8))[0]; hdr = json.loads(f.read(n)); base = 8 + n
    raw = np.memmap(path, dtype=np.uint8, mode="r"); out = {}
    for k, v in hdr.items():
        if k == "__metadata__" or not any(w in k for w in want):
            continue
        a, b = v["data_offsets"]; dt = {"F16": np.float16, "F32": np.float32}[v["dtype"]]
        out[k] = np.frombuffer(raw[base + a:base + b], dtype=dt).reshape(v["shape"]).astype(np.float64)
    return out

W = load(str(d / "model.safetensors"), ["query_key_value.weight", "attention.dense.weight", "input_layernorm.weight"])
P = np.eye(D) - 1.0 / D

def heads(l):
    p = f"gpt_neox.layers.{l}."
    g = W[p + "input_layernorm.weight"]
    qkv = W[p + "attention.query_key_value.weight"].reshape(nh, 3, hd, D) * g  # fold LN gain: W diag(g)
    Wd = W[p + "attention.dense.weight"]
    out = []
    for h in range(nh):
        q, k, v = qkv[h, 0] @ P, qkv[h, 1] @ P, qkv[h, 2] @ P  # every read acts on a LayerNorm-centred input (2026-12-05 review fix)
        if NOROT:
            q, k = q[rd:], k[rd:]
        out.append(dict(q=q, k=k, v=v, o=P @ Wd[:, h * hd:(h + 1) * hd]))
    return out

def tr(UtU, M, VVt):  # ||U M V||_F^2 = tr(M^T U^T U M V V^T)
    return np.sqrt(max(np.trace(M.T @ UtU @ M @ VVt), 0.0))

def prep_reader(r):
    r["qq"] = r["q"] @ r["q"].T; r["kk"] = r["k"] @ r["k"].T; r["oo"] = r["o"].T @ r["o"]; r["vv"] = r["v"] @ r["v"].T
    r["nA"] = np.sqrt(max(np.trace(r["qq"] @ r["kk"]), 0.0))  # ||q^T k||_F
    r["nV2"] = np.sqrt(max(np.trace(r["oo"] @ r["vv"]), 0.0))

def prep_writer(o, v):
    Po = P @ o; v = v @ P; vv = v @ v.T  # writer reads a centred input and its output is centred by the reader's LN
    return Po, vv, np.sqrt(max(np.trace((Po.T @ Po) @ vv), 0.0))

def scores(Po, vv, nW, r):
    """writer OV = P o v; reader A = q^T k; K: A@OV1, Q: A^T@OV1, V: o2 v2 @ OV1 (Frobenius, normalised)."""
    K = tr(r["qq"], r["k"] @ Po, vv) / (r["nA"] * nW)
    Q = tr(r["kk"], r["q"] @ Po, vv) / (r["nA"] * nW)
    V = tr(r["oo"], r["v"] @ Po, vv) / (r["nV2"] * nW)
    return K, Q, V

rng = np.random.default_rng(0)
H = {l: heads(l) for l in range(L)}
for l in H:
    for r in H[l]: prep_reader(r)
BANDS_W = {"L2-5": [2, 3, 4, 5], "L8-11": [8, 9, 10, 11], "L12-15": [12, 13, 14, 15]}
BANDS_R = {"L16-19": [16, 17, 18, 19], "L20-23": [20, 21, 22, 23]}

# chance per reader head: random Gaussian writers (rank hd), averaged
chance = {}
rand = [prep_writer(rng.standard_normal((D, hd)), rng.standard_normal((hd, D))) for _ in range(NR)]
for rb, rl in BANDS_R.items():
    for l2 in rl:
        for h2, r in enumerate(H[l2]):
            chance[(l2, h2)] = np.mean([scores(*w, r) for w in rand], 0)

print(f"model {d.name} NOROT={NOROT} NR={NR}; ratio = score / chance (mean over pairs), [5th, 95th pct of pair ratios]")
res = {}
for wb, wl in BANDS_W.items():
    for rb, rl in BANDS_R.items():
        R = []
        for l1 in wl:
            for w in H[l1]:
                pw = prep_writer(w["o"], w["v"])
                for l2 in rl:
                    for h2, r in enumerate(H[l2]):
                        R.append(np.array(scores(*pw, r)) / chance[(l2, h2)])
        R = np.array(R); res[(wb, rb)] = R
        s = "  ".join(f"{m}={R[:, i].mean():.3f} [{np.percentile(R[:, i], 5):.2f},{np.percentile(R[:, i], 95):.2f}]"
                      for i, m in enumerate("KQV"))
        kv = R[:, 0] / R[:, 2]
        print(f"{wb:>6} -> {rb}: {s}  K/V pair-ratio mean {kv.mean():.3f}, frac K>V {np.mean(kv > 1):.2f}")
