#!/bin/bash
# The w250 ablation runs (make_w250_ablation.py): four configurations of the full run's shard 0 (63 branches), one
# per GPU, on the node type and snapshot of the sequential baseline (job 63508559) and the optimized run
# (job 64557587); see w250_fullsys.sbatch for why the node is held exclusively.
#
# Submit from the repo root on Cannon, once per set:
#   sbatch -A rcai_lab --export=ALL,SET=a bench/oasis_steptime/w250_ablation.sbatch
#   sbatch -A rcai_lab --export=ALL,SET=b bench/oasis_steptime/w250_ablation.sbatch
# Only set a's s0 (seq_keep) is resumable; the others lose the run on a time-out. Expected: seq_keep at most the
# baseline's 5.7 h, the rest 2.8-4.5 h.
# Stub check on the VM first (no GPU): for s in a b; do MW_STUB=1 PROFILES_DIR=... \
#   bash bench/oasis_steptime/w250_full_job.sh bench/oasis_steptime/plans/w250/abl_${s}_stub_s 4; done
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
bash bench/oasis_steptime/w250_full_job.sh "bench/oasis_steptime/plans/w250/abl_${SET}_s" 4
