#!/bin/bash
# The w250 ablation runs (make_w250_ablation.py): four configurations of the full run's shard 0
# (63 branches), one per GPU, on the node type and snapshot of the sequential baseline (job 63508559)
# and the BranchServe run (job 64557587). SET=a or SET=b picks the set of four.
# Hardware: one whole Slurm node with 4 x A100-SXM4-80GB, 2 x 32-core Ice Lake, 1 TB RAM, held
# exclusively so no other job shares the node's CPUs, memory bandwidth or PCIe (HiCache copies KV
# between GPU and host memory), which would leak into wall times.
# Env (defaults are site paths; set them for your cluster): PROFILES_DIR (gen_job.sh output),
# SNAP (warm-up snapshot of job 62879616), MW_RUN_DIR (output dir), GIT_REV. Needs
# setup_client_env.sh and pack_stage.sh pack first. Submit from the repo root:
#   sbatch --export=ALL,SET=a branchserve/w250_ablation.sbatch
#   sbatch --export=ALL,SET=b branchserve/w250_ablation.sbatch
# Only set a's s0 (seq_keep) is resumable; the others lose the run on a time-out. Expected runtime:
# seq_keep at most the baseline's 5.7 h, the rest 2.8-4.5 h.
# CPU check first (no GPU): for s in a b; do MW_STUB=1 PROFILES_DIR=... \
#   bash branchserve/w250_full_job.sh branchserve/plans/w250/abl_${s}_stub_s 4; done
#SBATCH -J w250_abl
#SBATCH -p gpu
#SBATCH --exclusive
#SBATCH --gres=gpu:4
#SBATCH -c 64
#SBATCH --mem=0
#SBATCH -t 10:00:00
#SBATCH -o logs/%x_%j.out
set -eo pipefail
SET=${SET:?SET=a or SET=b}
mkdir -p logs
echo "Node: $(hostname)  Cores: $SLURM_CPUS_PER_TASK  Mem: ${SLURM_MEM_PER_NODE}M  GPUs: ${CUDA_VISIBLE_DEVICES:-}  Set: $SET"
nvidia-smi -L
export GIT_REV=${GIT_REV:-unknown}
export PROFILES_DIR=${PROFILES_DIR:-$HOME/projects/interventionawareserving/outputs/profiles/gen_56898427}
export SNAP=${SNAP:-/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_water/worlds/w250/snap}
export MW_RUN_DIR=${MW_RUN_DIR:-/n/netscratch/hoffman_lab/Lab/michelleliu/ias/w250_abl_$SET}
bash branchserve/w250_full_job.sh "branchserve/plans/w250/abl_${SET}_s" 4
