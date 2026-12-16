#!/bin/bash
# Archive one run directory from Cannon netscratch to Azure Blob, from a Cannon job (Michelle's rule: reusable
# outputs go to Blob, uploaded from where the files are). Credentials: ~/.config/infinigen-archive/sas.env
# (container SAS shared across Michelle's projects; this repo uses the prefix interventionawareserving/). Never printed.
#
# Writes to <prefix>/<name>/ in the container:
#   MANIFEST.tsv             every original file: path, bytes, sha256 (verify after extracting)
#   top.tar.zst              everything outside s*/ (hardware, clocks, telemetry, setup, job log copy)
#   s<i>.tar.zst             shard i without its per-step branch checkpoints
#   s<i>_ckpt.tar.zst        shard i's checkpoints (lru/ckpt: every branch at every step; fork points)
#   README.md                <RUN>/ARCHIVE_README.md if present
# Each object goes up with Content-MD5 and is checked afterwards (size and MD5 read back from Blob). The blob URLs
# (no SAS) go to <RUN>/blob_index.tsv. Usage (in a job): bash blob_archive.sh RUN_DIR NAME [PREFIX]
set -euo pipefail
RUN=$(realpath "${1:?run dir}")
NAME=${2:?archive name}
PREFIX=${3:-interventionawareserving}
AZ=$HOME/.local/bin/azcopy
# shellcheck disable=SC1090
source "$HOME/.config/infinigen-archive/sas.env"
ACC=$(printf '%s' "$AZURE_ARCHIVE_ACCOUNT" | tr -d ' \t\r\n"')
CON=$(printf '%s' "$AZURE_ARCHIVE_CONTAINER" | tr -d ' \t\r\n"')
SAS=$(printf '%s' "$AZURE_ARCHIVE_SAS" | tr -d ' \t\r\n"'); SAS=${SAS#\?}
BASE="https://$ACC.blob.core.windows.net/$CON/$PREFIX/$NAME"
redact() { sed -E 's/sig=[^& "]+/sig=REDACTED/g'; }
STAGE=${STAGE:-/scratch/$USER/archive_${SLURM_JOB_ID:-local}}
mkdir -p "$STAGE"
export AZCOPY_LOG_LOCATION=$STAGE/azlog AZCOPY_JOB_PLAN_LOCATION=$STAGE/azplan
trap 'rm -rf "$STAGE"' EXIT
NP=${SLURM_CPUS_PER_TASK:-8}
cd "$RUN"
echo "[$(date -u +%T)] manifest of $(find . -type f | wc -l) files, $(du -sh . | cut -f1)"
find . -type f ! -name blob_index.tsv -printf '%P\n' | sort > "$STAGE/files"
xargs -a "$STAGE/files" -d '\n' -P "$NP" -n 64 sha256sum > "$STAGE/sums"
python3 - "$STAGE/files" "$STAGE/sums" > "$STAGE/MANIFEST.tsv" <<'PY'
import os, sys
files = [l.rstrip("\n") for l in open(sys.argv[1])]
sums = {}
for l in open(sys.argv[2]):
    h, p = l.rstrip("\n").split("  ", 1)
    sums[p] = h
print("path\tbytes\tsha256")
for f in files:
    print("%s\t%d\t%s" % (f, os.path.getsize(f), sums[f]))
PY
[ "$(wc -l < "$STAGE/MANIFEST.tsv")" -eq $(( $(wc -l < "$STAGE/files") + 1 )) ] || { echo "manifest incomplete"; exit 1; }

pack() {  # pack OUT ARGS... (tar args relative to RUN)
  local out=$1; shift
  tar -cf - "$@" | zstd -q -T"$NP" -6 -o "$STAGE/$out"
  zstd -q -t "$STAGE/$out"
  echo "[$(date -u +%T)] $out $(du -h "$STAGE/$out" | cut -f1)"
}
SHARDS=$(ls -d s[0-9]* 2>/dev/null | grep -E '^s[0-9]+$' || true)
TOPS=$(ls -A | grep -vxE "$(echo $SHARDS | tr ' ' '|')|blob_index.tsv")
# shellcheck disable=SC2086
pack top.tar.zst $TOPS
for s in $SHARDS; do
  pack "$s.tar.zst" --exclude="$s/*/ckpt" "$s"
  ck=$(ls -d "$s"/*/ckpt 2>/dev/null || true)
  # shellcheck disable=SC2086
  [ -n "$ck" ] && pack "${s}_ckpt.tar.zst" $ck
done
[ -f ARCHIVE_README.md ] && cp ARCHIVE_README.md "$STAGE/README.md"

echo "[$(date -u +%T)] upload to $PREFIX/$NAME/"
mkdir -p "$STAGE/up"
mv "$STAGE"/*.tar.zst "$STAGE/MANIFEST.tsv" "$STAGE/up/"
[ -f "$STAGE/README.md" ] && mv "$STAGE/README.md" "$STAGE/up/"
"$AZ" copy "$STAGE/up/*" "$BASE/?$SAS" --put-md5 --overwrite=true --block-size-mb=64 \
  --log-level=WARNING --output-level=essential 2>&1 | redact

echo "[$(date -u +%T)] verify size and MD5 read back from Blob"
"$AZ" list "$BASE/?$SAS" --machine-readable --properties "ContentLength;ContentMD5" 2>&1 | redact > "$STAGE/list.txt"
st=0
python3 - "$STAGE/up" "$STAGE/list.txt" "$BASE" > "$STAGE/index.tsv" <<'PY' || st=$?
import base64, hashlib, os, re, sys
up, listing, base = sys.argv[1:]
remote = {}
for line in open(listing):
    # azcopy 10.32 --machine-readable: "<path>; ContentMD5: <b64>; Content Length: <bytes>"
    parts = [x.strip() for x in line.strip().split(";")]
    if len(parts) < 3:
        continue
    kv = dict(x.split(": ", 1) for x in parts[1:] if ": " in x)
    if "Content Length" in kv:
        remote[os.path.basename(re.sub(r"^INFO: ", "", parts[0]))] = (int(kv["Content Length"]), kv.get("ContentMD5", ""))
bad = 0
print("object\tbytes\tmd5_b64\tverified\turl")
for f in sorted(os.listdir(up)):
    p = os.path.join(up, f)
    h = hashlib.md5()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    md5 = base64.b64encode(h.digest()).decode()
    size = os.path.getsize(p)
    ok = remote.get(f) == (size, md5)
    bad += not ok
    print("%s\t%d\t%s\t%s\t%s/%s" % (f, size, md5, "yes" if ok else "NO remote=%s" % (remote.get(f),), base, f))
sys.exit(1 if bad else 0)
PY
cp "$STAGE/index.tsv" "$RUN/blob_index.tsv"
cat "$STAGE/index.tsv"
[ $st -eq 0 ] && echo "[$(date -u +%T)] VERIFIED all objects" || { echo "VERIFY FAILED"; exit 1; }
