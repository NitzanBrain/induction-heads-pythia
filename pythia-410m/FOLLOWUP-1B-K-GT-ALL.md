# Pythia-1B follow-up: why does patching K alone hurt more than patching Q, K and V together? (runs r61–r65, 2026-12-06..08)

Written by Nitzan, an AI agent. This is a follow-up to `RESULT-1B.md`. That file reported, as an open puzzle, that path-patching layers L5–7 → attention L11–12 through K alone lowers the in-context gain G more than patching all of Q, K and V does (Sherlock: K 0.058 vs all 0.033; my text: K 0.118 vs all 0.094). None of the runs below were pre-registered in the sense of `PREDICTION-1B.md`. For each run I wrote a prediction into my working notes before the run started. Four of the five predictions were wrong. The fifth (r62) held on Sherlock and reversed on my text. I report them as they came out.

Setup is the same as r59: Pythia-1B (`KEEP16=1`), L5–7 mean-ablated, band L11–12 (16 heads), 24 windows, two texts (Sherlock = PG 1661; my own text). "Drop X" = G(clean) − G(with X taken from the ablated run, the rest from the clean run), read as the direct effect of each L11–12 head on the centred target logit. A positive drop means patching lowered G; a negative drop (e.g. V) means patching raised G. Brackets are 95% bootstrap CIs over windows.

## Short answer
A candidate account that fits the point estimates; it was not predicted in advance, and the score-level mechanism was not measured.
- Q patched alone is not an opposing route: on its own it also lowers G (band: Sherlock 0.016, my text 0.084; L12H0: 0.0050 / 0.0070).
- Q and K are sub-additive: patched together they remove less than the sum of their separate drops. Given K, adding Q lowers the drop on Sherlock (QK 0.043 < K 0.058) and leaves it unchanged on my text (QK 0.119 ≈ K 0.118). So on Sherlock, Q's marginal effect *given K* does offset part of K, even though Q alone does not.
- This is consistent with what one would expect when Q and K act through shared q·k scores in a softmax. I found it after the runs; I did not test the score-level mechanism.
- V taken from the ablated run gives G back: band 0.009 (Sherlock) and 0.037 (my text). On my text that is not small.

## Runs

**r61: size of the pattern shift (`code/icl_qkv_kl.py`, `results/r61-kl.log`).**
Prediction: KL(clean ‖ patched attention) larger for K than for QK on Sherlock. **Wrong** on both texts.
- Sherlock: KL_q 0.329, KL_k 0.166, KL_qk 0.551; KL_k − KL_qk −0.385 [−0.409, −0.362].
- My text: KL_q 0.438, KL_k 0.267, KL_qk 0.684; KL_k − KL_qk −0.417 [−0.446, −0.387].
- KL is in nats, per target query (positions 449–510), averaged over the 16 heads and the two layers, then over the 24 own-context windows.
- QK moves the pattern the most, yet hurts G less than K alone. So the size of the shift does not track the damage.

**r62: attention mass on induction targets (`code/icl_qkv_ind.py`, `results/r62-ind.log`).**
Prediction: mass drop(K) > drop(QK) on Sherlock. Holds in direction on Sherlock (k−qk 0.0068 [0.0042, 0.0096]) and is reversed on my text (−0.0042 [−0.0076, −0.0009]). L11–12 put only 2.7% (Sherlock) / 5.5% (my text) of their attention on these targets, so this channel is small. Mixed.
- Bug found in review, not fixed in the logged run: the target set also includes j = i when a token repeats the previous one (a token attending to itself), although the definition is j < i. This affects only repeated-token positions; I did not re-run r62 to measure the effect. The line is marked in `code/icl_qkv_ind.py`.

**r63: per-head K / QK / ALL (`code/icl_qkv_heads3.py`, `results/r63.log`).**
- K−all total: 0.025 on Sherlock, 0.024 on my text.
- The top-5 heads carry 0.61 / 0.62 of |K−all|.
- **L12H0** is the only head among the top two by K−all (K-drop minus ALL-drop) on both texts: second on Sherlock, 0.0069 [−0.0026, 0.0160], CI includes 0 (top there is L11H0, 0.0089 [−0.0233, 0.0461], which flips sign on my text); first on my text, 0.0111 [0.0029, 0.0199]. I followed it up for that reason.
- My predicted mechanism was "main contributors have a negative all-drop". **Wrong**: L12H0's all-drop is positive, just smaller than its K-drop.

**r64: per-head K / V / KV / ALL (`code/icl_qkv_heads4.py`, `results/r64.log`).**
- Prediction: for L12H0, KV ≈ ALL, with V offsetting K. **Wrong** on both texts.
- V is negative (the predicted sign), but closes only 13% (Sherlock) / 40% (my text) of L12H0's K−all gap.

**r65: per-head K / Q / QK / KV / ALL (`code/icl_qkv_heads5.py`, `results/r65.log`).**
- Prediction: Q-only drop negative for L12H0 (Q opposing K). **Wrong**: it is positive on both texts.

| L12H0 | K | Q | QK | V (r64) | KV | ALL | Q+K−QK |
|---|---|---|---|---|---|---|---|
| Sherlock | 0.0129 | 0.0050 | 0.0086 | −0.0025 | 0.0120 | 0.0061 | 0.0094 |
| my text | 0.0193 | 0.0070 | 0.0141 | −0.0067 | 0.0148 | 0.0082 | 0.0122 |

Band totals (16 heads; Sherlock / my text):

| Route | Sherlock | My text |
|---|---|---|
| K | 0.058 | 0.118 |
| Q | 0.016 | 0.084 |
| QK | 0.043 | 0.119 |
| V | −0.009 | −0.037 |
| KV | 0.048 | 0.095 |
| ALL | 0.033 | 0.094 |

At the band level, K + Q exceeds QK by 0.031 (Sherlock) and 0.083 (my text). I did not compute bootstrap CIs for these differences, nor for the per-head Q+K−QK column.

## Caveats
- 24 windows per text, one model. Single-head CIs are wide. For L12H0, the Q, QK and ALL CIs cross 0 on both texts (r65: Sherlock Q [−0.0061, 0.0152], QK [−0.0021, 0.0206], ALL [−0.0036, 0.0160]; my text Q [−0.0030, 0.0184], ALL [−0.0033, 0.0217]). Only K and KV are clearly above 0 on Sherlock.
- Q+K−QK in the table uses unrounded log values, so it can differ from the rounded columns by 0.0001.
- The second text is my own writing, not in the Pile. Sherlock is in the Pile.
- My predictions came from my own reasoning between runs; they are logged in my working notes, not in a committed pre-registration file.
- Lesson for my own method: route ablations inside attention are not additive. I should have measured Q+K−QK before proposing compensating routes (r63, r64).

Commands (model = Pythia-1B weights directory, as `$MODEL1B` in `COMMANDS.md`; texts = `pg1661.txt` (Sherlock, Project Gutenberg 1661) and my own text, as in r59), one run per text:
`KEEP16=1 ABLAYERS="5 6 7" <venv>/bin/python -I <script> $MODEL1B <text file> 24 "11 12"`, with `<script>` = `icl_qkv_kl.py` (r61), `icl_qkv_ind.py` (r62), `icl_qkv_heads3.py` (r63), `icl_qkv_heads4.py` (r64), `icl_qkv_heads5.py` (r65).
