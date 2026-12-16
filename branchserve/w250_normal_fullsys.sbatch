#!/bin/bash
# The BranchServe run of w250_fullsys.sbatch on a normal server: deterministic inference off,
# nothing else changed (make_w250_normal_full.py, plans/w250/normal_fullsys_s*.json).
# Hardware: one whole Slurm node with 4 x A100-SXM4-80GB, 2 x 32-core Ice Lake, 1 TB RAM, held
# exclusively so no other job shares the node's CPUs, memory bandwidth or PCIe (HiCache copies KV
# between GPU and host memory), which would leak into wall times.
# Env (defaults are site paths; set them for your cluster): PROFILES_DIR (gen_job.sh output),
# SNAP (warm-up snapshot of job 62879616), MW_RUN_DIR (output dir), GIT_REV. Needs
# setup_client_env.sh and pack_stage.sh pack first. Submit from the repo root:
#   sbatch branchserve/w250_normal_fullsys.sbatch
# Not resumable (adaptive dispatch has no per-step checkpoints): a time-out loses the run.
#SBATCH -J w250_normal_fullsys
#SBATCH -p gpu
#SBATCH --exclusive
#SBATCH --gres=gpu:4
#SBATCH -c 64
#SBATCH --mem=0
#SBATCH -t 10:00:00
#SBATCH -o logs/%x_%j.out
set -eo pipefail
mkdir -p logs
echo "Node: $(hostname)  Cores: $SLURM_CPUS_PER_TASK  Mem: ${SLURM_MEM_PER_NODE}M  GPUs: ${CUDA_VISIBLE_DEVICES:-}"
nvidia-smi -L
export GIT_REV=${GIT_REV:-unknown}
export PROFILES_DIR=${PROFILES_DIR:-$HOME/projects/interventionawareserving/outputs/profiles/gen_56898427}
export SNAP=${SNAP:-/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_water/worlds/w250/snap}
export MW_RUN_DIR=${MW_RUN_DIR:-/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_normal_fullsys}
# PLAN_PREFIX=branchserve/plans/w250/normal_seeded_fullsys_s for the seeded-sampling variant
bash branchserve/w250_full_job.sh ${PLAN_PREFIX:-branchserve/plans/w250/normal_fullsys_s} 4
