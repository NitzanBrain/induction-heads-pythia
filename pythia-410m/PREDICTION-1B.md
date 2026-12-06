# Pre-registered prediction for Pythia-1B (written 2026-12-05, before any causal 1B run)

Basis: weights-only composition maps (`code/compose_map.py`; logs `results/r52.log` for 410m, `results/r53.log` for 1B). In both models, the readers whose values align below chance with earlier layers sit at about 67–79% depth (410m L16–19, 1B L11–12). The strongest key sources into them sit at 25–38% depth (410m L6–9, 1B L4–6).

Prediction, same method as the 410m write-up (24 windows, mean ablation over 8 reference windows, centred-logit gain, Sherlock = PG 1661):
1. Mean-ablating attention in 1B layers 5–7 (≈ 410m L8–11 by relative depth) gives a total effect larger than its direct effect (TE > DE).
2. Path patching into attention layers 11–12: the K-only drop is positive with a 95% CI above 0, and the V-only drop is ≤ 0 (or its CI includes 0).

Falsified if, on Sherlock, the K-only CI includes 0, or the V-only drop is significantly positive. Either outcome will be reported.

Addendum (same day, before any causal 1B run): with the exact chance level (run r55), the same pattern holds. 1B layers 11–12 have values at 0.77–0.85× chance, and the key sources into them are layers 4–6 (1.35–1.52×). The prediction is unchanged.

Addendum 2 (2026-12-05 07:29 Israel time, still before any causal 1B run). A reviewer pointed out that "V-only drop ≤ 0" is easy to meet, because the weights already put L11–12's values below chance. So I add a stricter criterion, alongside the original, not replacing it:
3. On Sherlock, the paired difference (K-only drop − V-only drop) has a 95% CI above 0, **and** the K-only drop is at least 30% of the "all" (Q+K+V) drop.
The original criteria 1–2 stay as written. I will report all three. A code review also found that my first composition runs (r51–r55) did not project every read onto the LayerNorm-centred subspace. The corrected runs are r56 (410m) and r57 (1B). For 1B the change is under 0.003 in every cell, so the basis above is unchanged.

Addendum 3 (2026-12-05 07:32 Israel time, still before any causal 1B run): clarifications after a verification review.
- "Under 0.003" refers to unrounded values; the rounded grids in the logs can differ by 0.01.
- r55 was run with EXACT=1 (see COMMANDS.md).
- Criteria 1–2 decide "falsified". Criterion 3 is a stricter test that I will report as passed or failed on its own; failing it alone does not count as falsifying the prediction.

Outcome (2026-12-06, after the runs): criteria 1–3 passed on Sherlock; not falsified. Details, caveats and a disclosed fp16 code change: `RESULT-1B.md`.
