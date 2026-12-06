#!/bin/bash
# run50 (2026-12-04): Pythia-1B (16 layers x 8 heads) scale check of §30. Step 1: DE vs TE per 4-layer band, Sherlock + my text, 24 windows.
cd /home/brain/brain/projects/induction
F=/home/brain/brain/cache/models/pythia-1b/
PY=/home/brain/brain/cache/venv/bin/python
for T in /home/brain/brain/cache/text/pg1661.txt /home/brain/brain/cache/text/nitzan-knowledge-2026.txt; do
  for B in "0 1 2 3" "4 5 6 7" "8 9 10 11" "12 13 14 15"; do
    echo "== $T $B $(date +%H:%M)"
    KEEP16=1 $PY -I icl_de.py $F $T 24 "$B"
  done
done
