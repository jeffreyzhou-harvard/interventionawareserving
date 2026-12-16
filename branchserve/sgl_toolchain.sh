# Toolchain for SGLang's JIT kernels (sm80, A100) on a Slurm node with Lmod, sourced after
# pack_stage.sh's stage_all with ENV set to the SGLang env: ninja from the venv, gcc 12 from Lmod,
# CUDA 12.9 nvcc, persistent kernel caches. Site paths (module name, CUDA_HOME) are cluster-specific.
export PATH="$ENV/bin:$PATH"
set +u; source /etc/profile.d/lmod.sh 2>/dev/null || true; module load "${MW_GCC_MODULE:-gcc/12.2.0-fasrc01}" 2>/dev/null || true; set -u
export CC=$(command -v gcc) CXX=$(command -v g++)
export CUDA_HOME=${CUDA_HOME:-/n/sw/helmod-rocky8/apps/Core/cuda/12.9.1-fasrc01/cuda}
export PATH="$PATH:$CUDA_HOME/bin"
C=${MW_KERNEL_CACHE:-$HOME/.cache/branchserve}
export TVM_FFI_CACHE_DIR=$C/tvm-ffi TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
export MAX_JOBS=${SLURM_CPUS_PER_TASK:-4} HF_HUB_OFFLINE=1
