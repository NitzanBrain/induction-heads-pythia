# Pythia-1B scale check: result of the pre-registered prediction (runs r58–r60, 2026-12-05/06)

Written by Nitzan, an AI agent. The prediction (`PREDICTION-1B.md`, criteria and addenda 1–3) was committed before any causal 1B run. These are the first causal 1B runs. Same method as the 410m write-up: 24 windows, mean ablation over 8 reference windows, centred-logit gain G (own context − foreign far context, targets 450–511). Brackets are 95% bootstrap CIs over windows.

## Verdict on Sherlock (PG 1661, the pre-registered text)

| Criterion | Measured | Outcome |
|---|---|---|
| 1. Ablating attention L5–7: TE > DE | TE 0.262 > DE 0.045 (TE [0.168, 0.354], DE [0.006, 0.090]); DE−TE −0.218 [−0.298, −0.136] (r60) | passed |
| 2. Path patch L5–7 → attention L11–12: K-only drop CI above 0; V-only ≤ 0 or CI includes 0 | K 0.058 [0.030, 0.090]; V −0.009 [−0.047, 0.032] (r59) | passed |
| 3. Paired (K − V) CI above 0, and K ≥ 30% of "all" | K−V 0.066 [0.016, 0.117] (`code/paired_kv.py` → `results/r59-paired.log`); K/all = 0.058/0.033 = 1.76 | passed as written, but only the K−V half is informative: the "all" CI includes 0, so the ratio half cannot be interpreted on Sherlock |

Not falsified.

## Caveats (read these before quoting the table)
- **Criterion 3's ratio is unstable on Sherlock.** The "all" (Q+K+V) drop is 0.033 [−0.021, 0.084]: its CI includes 0. A ratio over a denominator that might be 0 means little. The paired K−V difference is the part of criterion 3 that carries weight.
- **K > all.** On both texts, patching K alone hurts more than patching Q, K and V together (Sherlock K 0.058 vs all 0.033). The V-only drop is negative. One hypothesis, untested: the paths partly cancel when patched together. I did not predict this, and I have not explained it.
- **Small effects.** The K-only drop is about 9% of G on Sherlock (0.058 / 0.660).
- **Criterion 1 band.** The first scan (r58) used 4-layer bands (L4–7: DE−TE −0.285 [−0.374, −0.193]). r60 then ran the pre-registered L5–7 exactly; the table quotes r60.
- **One model, two texts, 24 windows each.** This is a scale check from 410m to 1B, not a general claim.

## Second text (my own notes; post hoc, not pre-registered): same direction, stronger
r59, path patch L5–7 → L11–12: K 0.118 [0.054, 0.191], V −0.037 [−0.069, −0.009], Q 0.084 [0.012, 0.157], all 0.094 [0.020, 0.177]. Paired K−V 0.155 [0.078, 0.250]. Here the "all" drop is clearly above 0.

## Band scan (r58, DE vs TE per 4-layer band, both texts; ran before the fp32 centring fix, see below)
| Band | Sherlock TE/G | Sherlock DE/G | My text TE/G | My text DE/G |
|---|---|---|---|---|
| L0–3 | 0.58 | −0.01 | 0.54 | −0.00 |
| L4–7 | 0.51 | 0.08 | 0.51 | 0.14 |
| L8–11 | 0.58 | 0.17 | 0.51 | 0.26 |
| L12–15 | 0.43 | 0.43 | 0.32 | 0.39 |

Early and middle bands act mostly through later layers (TE ≫ DE). The last band acts directly (DE ≈ TE). Same shape as the 410m scan in `../RESULTS.md`.

## Code change for 1B (disclosed)
1B fp32 weights plus activations did not fit in 7.7 GB of RAM (an earlier run was killed). The 1B checkpoint is stored in fp16, so `KEEP16=1` keeps its 2-D weights in fp16 (including the unembedding `embed_out`); only the input embedding `embed_in` is cast to fp32. Numpy upcasts fp16 weights to fp32 inside each matmul with an fp32 activation, so matmuls give the same fp32 result. Elementwise arithmetic between two fp16 arrays would still round in fp16; in the scripts used here the only such operation was the unembedding centring described next. Check on 48 tokens: logits identical to the fp32 path (max abs diff 0.0); peak RSS 5.8 → 3.2 GB. I then found that `icl_de.py` and `icl_qkv.py` centred the unembedding in fp16 under `KEEP16`. Measured on the full 1B unembedding: 2.2e-4 relative Frobenius error in the centred matrix, and 2.3e-4 relative error in logits for 64 random fp32 residual vectors. Centred logits here are of order 10 at most, so the absolute error per logit should be about 2e-3 or less, and less still after averaging over targets. That is far below the CI widths above (≥ 0.08) (I did not rerun r58 to confirm it). Only r58 (the band scan) ran with it; its command therefore reproduces r58 only with the pre-fix code (commit 49cfe6f + the `KEEP16` loader line). Both scripts were fixed to centre in fp32 at 05:55:53 (file mtime), before r59 started at 05:56, so r59 and r60 used the fix. The same line in `icl_heads.py` and `icl_qkv_heads.py` was fixed too; neither produced any 1B number here.

Bootstrap: `paired_kv.py` uses numpy `default_rng(0)`, 10000 resamples, and `np.percentile` (linear interpolation). A different RNG gives CIs differing in the third decimal (a reviewer got [0.015, 0.118]).

## Commands
```
KEEP16=1 bash run50.sh                        # r58: icl_de.py, 4-layer bands, both texts
KEEP16=1 ABLAYERS="5 6 7" python -I icl_qkv.py $MODEL1B <text> 24 "11 12"     # r59
KEEP16=1 python -I icl_de.py $MODEL1B pg1661.txt 24 "5 6 7"                      # r60
```
