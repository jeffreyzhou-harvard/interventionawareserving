#!/bin/bash
# NORMAL-SERVER copy (make_w250_normal_full.py; Michelle 2026-12-14): the sequential full run with deterministic inference off, nothing else changed.
# The full w250 run, sequential (make_w250_full.py, w250_full_job.sh) on one whole `gpu` node:
# 4 x A100-SXM4-80GB, 2 x 32-core Ice Lake, 1 TB, held exclusively so no other user's job shares
# the node's CPUs, memory bandwidth or PCIe (HiCache copies KV between GPU and host memory),
# which would leak into wall times (systems paper; Michelle, 2026-11-24). Every `gpu` node is
# this type (sinfo features intel,icelake,a100,cc8.0), so later runs on another node compare.
# Billing is the whole node, 3464 TRES/s, about 2% above 4 GPUs alone.
#
# Submit from the repo root on Cannon (account rcai_lab, Michelle 2026-11-24):
#   sbatch -A rcai_lab bench/oasis_steptime/w250_normal_full.sbatch
# Resume after a time-out: submit again (same MW_RUN_DIR); shards continue from checkpoints.
#SBATCH -J w250_normal_full_seq
#SBATCH -p gpu
#SBATCH --exclusive
#SBATCH --gres=gpu:4
#SBATCH -c 64
#SBATCH --mem=0
#SBATCH -t 12:00:00
#SBATCH -o logs/%x_%j.out
set -eo pipefail
mkdir -p logs
echo "Node: $(hostname)  Cores: $SLURM_CPUS_PER_TASK  Mem: ${SLURM_MEM_PER_NODE}M  GPUs: ${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi -L
export GIT_REV=${GIT_REV:-unknown}
export PROFILES_DIR=${PROFILES_DIR:-$HOME/projects/interventionawareserving/outputs/profiles/gen_56898427}
export SNAP=${SNAP:-/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_water/worlds/w250/snap}
export MW_RUN_DIR=${MW_RUN_DIR:-/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_normal_full_seq}
# PLAN_PREFIX=bench/oasis_steptime/plans/w250/normal_seeded_full_s for the seeded-sampling variant
bash bench/oasis_steptime/w250_full_job.sh ${PLAN_PREFIX:-bench/oasis_steptime/plans/w250/normal_full_s} 4
