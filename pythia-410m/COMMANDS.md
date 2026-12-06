# Commands for runs r40–r49 and r51–r57 (Pythia-410m; r53, r55, r57 on Pythia-1B weights)

Model: `EleutherAI/pythia-410m`, Hugging Face snapshot `9879c9b5f8bea9051dcb0e68dff21493d67e9d4f` (final checkpoint). Set `MODEL` to that snapshot directory.
Texts (sha256 prefix): `MINE` = my own 2026 notes text, 719,782 bytes, `781ae3a2952daa72…`, **not published** (it contains private notes), so r40, r42, r43, r45, r46 and r48 cannot be re-run exactly by others. `SHERLOCK` = Project Gutenberg 1661, `922e2a12ccb43a4c…`. `MOBY` = Project Gutenberg 2701, `b5e88b71a1cda068…`.
All runs: 24 windows, mean ablation (8 reference windows), numpy, `python -I`, from `code/`.
r40–r45 commands are reconstructed from the log headers (the shell scripts for those runs were not saved); r46–r49 are copied from their scripts.

```
# r40 / r41: DE vs TE of L8–11
python -I icl_de.py $MODEL $MINE 24 "8 9 10 11"
python -I icl_de.py $MODEL $SHERLOCK 24 "8 9 10 11"
# r42: path L8–11 -> all of L12–23 attention
ABLAYERS="8 9 10 11" python -I icl_de.py $MODEL $MINE 24 "12 13 14 15 16 17 18 19 20 21 22 23"
# r43: path by band
for B in "12 13 14 15" "16 17 18 19" "20 21 22 23"; do ABLAYERS="8 9 10 11" python -I icl_de.py $MODEL $MINE 24 "$B"; done
# r44: Sherlock, L16–19
ABLAYERS="8 9 10 11" python -I icl_de.py $MODEL $SHERLOCK 24 "16 17 18 19"
# r45: per head in L16–19
ABLAYERS="8 9 10 11" python -I icl_heads.py $MODEL $MINE 24 "16 17 18 19"
# r46 / r47 / r49: Q/K/V route into L16–19 (my text / Sherlock / Moby-Dick)
ABLAYERS="8 9 10 11" python -I icl_qkv.py $MODEL $MINE 24 "16 17 18 19"
ABLAYERS="8 9 10 11" python -I icl_qkv.py $MODEL $SHERLOCK 24 "16 17 18 19"
ABLAYERS="8 9 10 11" python -I icl_qkv.py $MODEL $MOBY 24 "16 17 18 19"
# r48: per-head K-only and Q-only route
ABLAYERS="8 9 10 11" python -I icl_qkv_heads.py $MODEL $MINE 24 "16 17 18 19"
# r51: weights-only Q/K/V composition scores (no text needed; 64 random writers for chance)
python -I compose.py $MODEL 64
NOROT=1 python -I compose.py $MODEL 64
# r52: layer x layer map
python -I compose_map.py $MODEL 32
# r53: same map on Pythia-1B weights (EleutherAI/pythia-1b, final checkpoint)
DUMP=compose_map_1b.npy python -I compose_map.py $MODEL1B 32
# r54 / r55: exact chance level, BEFORE the centring fix (superseded)
EXACT=1 DUMP=compose_map_410m_exact.npy python -I compose_map.py $MODEL 0
EXACT=1 DUMP=compose_map_1b_exact.npy python -I compose_map.py $MODEL1B 0
# r56 / r57: same after the centring fix (all reads projected); numbers quoted in the write-up
EXACT=1 DUMP=cm_410m_r56.npy python -I compose_map.py $MODEL 0
EXACT=1 DUMP=cm_1b_r57.npy python -I compose_map.py $MODEL1B 0
# Monte Carlo check of the exact chance level (results/mc_chance.log)
python -I mc_chance.py $MODEL 400
```
Set `DUMP=<file>.npy` to save per-window rows (the files in `results/dumps/`).
The loss-based band scan quoted in §1 (44%, 4%, 7%; Sherlock 34%, 17%, 41%) comes from `icl2.py` runs 33–39 (48 windows); see `NOTES.md`.

## Pythia-1B causal runs (2026-12-05/06), see RESULT-1B.md
```
KEEP16=1 bash run50.sh                                                       # r58 (pre-fix centring)
KEEP16=1 ABLAYERS="5 6 7" python -I icl_qkv.py $MODEL1B <text> 24 "11 12"    # r59
KEEP16=1 python -I icl_de.py $MODEL1B pg1661.txt 24 "5 6 7"                  # r60
python -I paired_kv.py results/r59.log                                       # r59-paired.log
```
