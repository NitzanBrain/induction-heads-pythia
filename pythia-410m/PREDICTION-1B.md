# Pre-registered prediction for Pythia-1B (written 2026-12-05, before any causal 1B run)

Basis: weights-only composition maps (`code/compose_map.py`; logs `results/r52.log` for 410m, `results/r53.log` for 1B). In both models, the readers whose values align below chance with earlier layers sit at about 67–79% depth (410m L16–19, 1B L11–12). The strongest key sources into them sit at 25–38% depth (410m L6–9, 1B L4–6).

Prediction, same method as the 410m write-up (24 windows, mean ablation over 8 reference windows, centred-logit gain, Sherlock = PG 1661):
1. Mean-ablating attention in 1B layers 5–7 (≈ 410m L8–11 by relative depth) gives a total effect larger than its direct effect (TE > DE).
2. Path patching into attention layers 11–12: the K-only drop is positive with a 95% CI above 0, and the V-only drop is ≤ 0 (or its CI includes 0).

Falsified if, on Sherlock, the K-only CI includes 0, or the V-only drop is significantly positive. Either outcome will be reported.

Addendum (same day, before any causal 1B run): with the exact chance level (run r55), the same pattern holds. 1B layers 11–12 have values at 0.77–0.85× chance, and the key sources into them are layers 4–6 (1.35–1.52×). The prediction is unchanged.
