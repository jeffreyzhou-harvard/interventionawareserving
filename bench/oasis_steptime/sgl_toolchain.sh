# Toolchain for SGLang's JIT kernels on Cannon, sourced after pack_stage.sh's stage_all with ENV set
# to the SGLang env (job.sh, prompt_sensitivity_job.sh). The same sm80 kernels serve the full A100
# (ManyWorldSim manyworlds/smallville/cluster/sglang_env.sh, BUILD_LOG 2026-09-30): ninja from the
# venv, gcc 12 from Lmod, CUDA 12.9 nvcc without `module load cuda`, kernel caches shared with
# ManyWorldSim's runs of the same SGLang.
export PATH="$ENV/bin:$PATH"
set +u; source /etc/profile.d/lmod.sh 2>/dev/null || true; module load gcc/12.2.0-fasrc01; set -u
export CC=$(command -v gcc) CXX=$(command -v g++)
export CUDA_HOME=/n/sw/helmod-rocky8/apps/Core/cuda/12.9.1-fasrc01/cuda
export PATH="$PATH:$CUDA_HOME/bin"
C=$HOME/.cache/mw-smallville
export TVM_FFI_CACHE_DIR=$C/tvm-ffi TRITON_CACHE_DIR=$C/triton TORCHINDUCTOR_CACHE_DIR=$C/inductor
export MAX_JOBS=${SLURM_CPUS_PER_TASK:-4} HF_HUB_OFFLINE=1
