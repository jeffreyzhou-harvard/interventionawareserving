#!/bin/bash
# Run job.sh's post-run steps for jobs whose job.sh ended before them (jobs 2-4, 2026-11-07: a sync replaced job.sh
# mid-job). For each OUT: gzip the raw telemetry, drop telemetry/progress if every run has its done.json, write
# env/job_end.json from Slurm's accounting (marked as such), and run analyze.py into summary.txt.
# The replay probe needs the live server and cannot be redone.
# Usage: bash replication/mac/finish_offline.sh OUT [OUT ...]
{
set -uo pipefail
HERE=$(realpath replication/mac)
MAC_ROOT=${MAC_ROOT:-/n/netscratch/hoffman_lab/Lab/$USER/mac}
MAC_PY=${MAC_PY:-$MAC_ROOT/envs/mac-client/bin/python}
for OUT in "$@"; do
  echo "== $OUT"
  for f in "$OUT/telemetry/vllm_metrics.prom" "$OUT/telemetry/host.txt"; do
    [ -f "$f" ] && gzip -f "$f" && echo "gzipped $f"
  done
  missing=0
  while read -r c r; do [ -f "$OUT/${c}_$r/done.json" ] || { echo "no done.json: ${c}_$r"; missing=1; }; done < "$OUT/runs.txt"
  if [ "$missing" = 0 ] && [ -d "$OUT/telemetry/progress" ]; then rm -rf "$OUT/telemetry/progress"; echo "removed progress/"; fi
  id=${OUT##*_}
  end=$(sacct -n -X -j "$id" -o End --parsable2 | head -1)
  [ -f "$OUT/env/job_end.json" ] || echo "{\"t_job_end\": $(date -d "$end" +%s), \"source\": \"sacct End (job.sh ended before writing this)\", \"replay\": \"not run\"}" > "$OUT/env/job_end.json"
  "$MAC_PY" "$HERE/analyze.py" "$OUT" > "$OUT/summary.txt" 2>&1 && echo "summary.txt written" || echo "analyze.py failed (see summary.txt)"
  du -sh "$OUT"
done
exit 0
}
