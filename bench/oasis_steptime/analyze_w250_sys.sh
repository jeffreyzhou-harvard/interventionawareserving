#!/bin/bash
# Analysis of the w250 systems test (jobs 63166995 -> w250_sys_a, 63167001 -> w250_sys_b).
# Outputs go to <dir>/analysis/ next to the run records.
set -u
cd "$(dirname "$0")"
S=/n/netscratch/hoffman_lab/Lab/michelleliu/ias
for d in w250_sys_a w250_sys_b; do
  P=$S/$d; O=$P/analysis; mkdir -p $O
  echo "##### $d"
  python analyze.py $P > $O/analyze.txt 2>&1; echo "analyze: $?"; cp $P/summary.json $O/ 2>/dev/null
  python crossover.py $P --json $O/crossover.json > $O/crossover.txt 2>&1; echo "crossover: $?"
  python group_reuse.py $P --json $O/group_reuse.json > $O/group_reuse.txt 2>&1; echo "group_reuse: $?"
  for b in lru evpf; do python rank_pairs.py $O/group_reuse.json --block $b --json $O/rank_pairs_$b.json > $O/rank_pairs_$b.txt 2>&1; echo "rank_pairs $b: $?"; done
  python prefetch_report.py $P --same-work lru evpf > $O/prefetch_report.txt 2>&1; echo "prefetch_report: $?"
done
