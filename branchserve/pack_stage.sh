#!/usr/bin/env bash
# Node-local copies of the Python envs and the model weights. A network file system is slow at
# opening many small files (server and client start-up took minutes) but fast at one big
# sequential read, so each item is packed once into a .tar.zst and unpacked to local disk per job.
#
#   pack   (CPU job; rerun after changing an env or the model):  bash branchserve/pack_stage.sh pack
#   stage  (job scripts source this file and call stage_all DEST): exports MW_SGL_ENV,
#          MW_CLIENT_ENV and MW_HF_HUB_CACHE, each the node-local copy when its pack is fresh,
#          else the shared-FS original with a warning, and writes DEST/stage.jsonl saying which.
# Env: MW_PACK_DIR (where packs live), MW_PACK_ITEMS (name:source dir lines), HF_HUB_CACHE.
# Freshness: a pack's .stamp hashes its source's directory listing (names and mtimes), which
# changes when packages are installed or removed.
# Venvs stay valid when moved: python finds pyvenv.cfg next to the bin/python it is started as.
# Console-script shebangs still point at the original env; job.sh puts the local bin/ first on PATH.
set -euo pipefail
MW_PACK_DIR=${MW_PACK_DIR:-/n/netscratch/hoffman_lab/Lab/$USER/mw-packs}
HF_HUB=${HF_HUB_CACHE:-$HOME/.cache/huggingface/hub}
# name  source dir (packed as its basename)
MW_PACK_ITEMS=${MW_PACK_ITEMS:-"sgl_env:$HOME/envs/mw-smallville
client_env:$HOME/envs/oasis-client
model:$HF_HUB/models--Qwen--Qwen3-4B-Instruct-2507"}

pack_stamp() { find "$1" -type d -printf '%P %T@\n' | LC_ALL=C sort | sha1sum | cut -c1-40; }

pack_all() {
  mkdir -p "$MW_PACK_DIR"
  local name src t
  while IFS=: read -r name src; do
    t=$(date +%s)
    if [ -f "$MW_PACK_DIR/$name.stamp" ] && [ "$(cat "$MW_PACK_DIR/$name.stamp")" = "$(pack_stamp "$src")" ] \
       && [ -f "$MW_PACK_DIR/$name.tar.zst" ]; then
      echo "[pack] $name up to date"; continue
    fi
    local stamp; stamp=$(pack_stamp "$src")
    tar -C "$(dirname "$src")" -cf - "$(basename "$src")" | zstd -q -T0 -3 -o "$MW_PACK_DIR/$name.tar.zst.tmp"
    zstd -q -t "$MW_PACK_DIR/$name.tar.zst.tmp"
    mv -f "$MW_PACK_DIR/$name.tar.zst.tmp" "$MW_PACK_DIR/$name.tar.zst"
    echo "$stamp" > "$MW_PACK_DIR/$name.stamp"
    echo "[pack] $name: $(du -h "$MW_PACK_DIR/$name.tar.zst" | cut -f1) in $(( $(date +%s) - t )) s"
  done <<< "$MW_PACK_ITEMS"
}

# stage_one NAME SRC DEST -> prints the dir to use (DEST/<basename SRC> or SRC); one JSON line on fd 3
stage_one() {
  local name=$1 src=$2 dest=$3 t; t=$(date +%s)
  local pack=$MW_PACK_DIR/$name.tar.zst why=""
  if [ ! -f "$pack" ] || [ ! -f "$MW_PACK_DIR/$name.stamp" ]; then why="no pack"
  elif [ "$(cat "$MW_PACK_DIR/$name.stamp")" != "$(pack_stamp "$src")" ]; then why="pack stale"
  elif ! { mkdir -p "$dest" && zstd -q -d -T0 -c "$pack" | tar -C "$dest" -xf -; }; then why="unpack failed"
  fi
  if [ -n "$why" ]; then
    echo "[stage] WARNING $name: $why, using NFS $src (rerun pack_stage.sh pack)" >&2
    printf '{"item": "%s", "staged": false, "reason": "%s", "path": "%s"}\n' "$name" "$why" "$src" >&3
    echo "$src"
  else
    printf '{"item": "%s", "staged": true, "seconds": %d, "path": "%s"}\n' "$name" "$(( $(date +%s) - t ))" "$dest/$(basename "$src")" >&3
    echo "$dest/$(basename "$src")"
  fi
}

# stage_all DEST: unpacks the three items in parallel (sequential reads, one core each)
stage_all() {
  local dest=$1 name src; mkdir -p "$dest/hub"
  while IFS=: read -r name src; do
    local d=$dest; [ "$name" = model ] && d=$dest/hub
    ( stage_one "$name" "$src" "$d" > "$dest/.$name.path" 3> "$dest/.$name.json" ) &
  done <<< "$MW_PACK_ITEMS"
  wait
  export MW_SGL_ENV MW_CLIENT_ENV MW_HF_HUB_CACHE
  MW_SGL_ENV=$(cat "$dest/.sgl_env.path"); MW_CLIENT_ENV=$(cat "$dest/.client_env.path")
  local m; m=$(cat "$dest/.model.path")
  # the server reads weights through an HF cache dir; the NFS fallback is the whole cache
  if [ "$m" = "$HF_HUB/models--Qwen--Qwen3-4B-Instruct-2507" ]; then MW_HF_HUB_CACHE=$HF_HUB
  else MW_HF_HUB_CACHE=$dest/hub; fi
  cat "$dest"/.sgl_env.json "$dest"/.client_env.json "$dest"/.model.json > "$dest/stage.jsonl"
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
  case "${1:-}" in
    pack) pack_all ;;
    *) echo "usage: pack_stage.sh pack   (or source it and call stage_all DEST)" >&2; exit 2 ;;
  esac
fi
