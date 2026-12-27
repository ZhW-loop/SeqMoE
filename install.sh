#!/usr/bin/env bash
# Creates the `seqmoe` conda environment and installs SeqMoE with all its dependencies.
#
# Usage: bash install.sh
# Set CONDA_ROOT=/path/to/conda if conda is not detected automatically.
#
# The torch and vLLM builds follow the local CUDA toolkit (nvcc 12.8 or newer). The environment
# pins CUDA_HOME to that toolkit, so all CUDA extensions share one CUDA major version.

ENV_NAME=seqmoe
cd "$(dirname "$0")" || exit 1

# CUDA 12.8 and 12.9 need the cu129 builds; the PyPI builds target CUDA 13.
TORCH_VLLM_CU129="pip install torch==2.11.0+cu129 torchvision==0.26.0+cu129 torchaudio==2.11.0+cu129 torchcodec==0.16.0+cu129 vllm==0.25.0+cu129 --extra-index-url https://download.pytorch.org/whl/cu129 --extra-index-url https://wheels.vllm.ai/0.25.0/cu129"
TORCH_VLLM_CU130="pip install vllm==0.25.0"

STEPS=(
    "conda create -n ${ENV_NAME} python=3.11 -y"
    ""    # torch and vLLM, set after CUDA detection
    "pip install -r requirements.txt"
    "pip install \"mamba-ssm @ git+https://github.com/state-spaces/mamba.git@e9594ce1c732d97440f0332fdc43170a2294dbfa\" --no-build-isolation"
    "pip install causal-conv1d==1.7.0 --no-build-isolation"
    "pip install -e ."
)
N=${#STEPS[@]}

if [[ -t 1 ]]; then
    BOLD=$'\e[1m'; RED=$'\e[1;31m'; CYAN=$'\e[1;36m'; GREEN=$'\e[32m'; YELLOW=$'\e[1;33m'; RESET=$'\e[0m'
fi
LINE="================================================================================"

print_steps() {
    local detected="  ${YELLOW}<- detected${RESET}" m129="" m130=""
    [[ "${VARIANT}" == cu129 ]] && m129="${detected}"
    [[ "${VARIANT}" == cu130 ]] && m130="${detected}"
    echo
    echo "${CYAN}${LINE}${RESET}"
    echo "${CYAN}  INSTALLATION STEPS${RESET}  (run from ${PWD})"
    echo "  Requires CUDA toolkit (nvcc) 12.8 or newer; CUDA_HOME is the toolkit's directory."
    echo "${CYAN}${LINE}${RESET}"
    echo "  ${BOLD}1.${RESET} ${GREEN}${STEPS[0]}${RESET}"
    echo "     ${GREEN}conda activate ${ENV_NAME}${RESET}"
    echo "     ${GREEN}conda env config vars set CUDA_HOME=${CUDA_HOME_DIR:-/path/to/cuda}${RESET}"
    echo "     ${GREEN}conda activate ${ENV_NAME}${RESET}"
    echo "  ${BOLD}2.${RESET} install torch + vllm for the CUDA version:"
    echo "     CUDA 12.8 / 12.9:${m129}"
    echo "     ${GREEN}${TORCH_VLLM_CU129}${RESET}"
    echo "     CUDA 13.x:${m130}"
    echo "     ${GREEN}${TORCH_VLLM_CU130}${RESET}"
    for ((i = 2; i < N; i++)); do
        echo "  ${BOLD}$((i + 1)).${RESET} ${GREEN}${STEPS[$i]}${RESET}"
    done
    echo "${CYAN}${LINE}${RESET}"
    echo
}

fail() {
    echo
    echo "${RED}${LINE}${RESET}"
    echo "${RED}  ERROR: $*${RESET}"
    echo "${RED}  Run the steps below by hand to finish the installation.${RESET}"
    echo "${RED}${LINE}${RESET}"
    print_steps
    exit 1
}

# Look for nvcc in the same order as torch's cpp_extension: $CUDA_HOME, PATH, /usr/local/cuda.
for c in "${CUDA_HOME:+${CUDA_HOME}/bin/nvcc}" "$(command -v nvcc 2>/dev/null)" /usr/local/cuda/bin/nvcc; do
    [[ -n "$c" && -x "$c" ]] && { NVCC="$c"; break; }
done
[[ -n "${NVCC}" ]] || fail "CUDA toolkit not found (no nvcc in \$CUDA_HOME/bin, PATH or /usr/local/cuda/bin); install CUDA 12.8 or newer, or set CUDA_HOME"
# Resolve symlinks (e.g. /usr/local/cuda -> cuda-12.8) to pin this exact toolkit.
CUDA_HOME_DIR=$(cd "$(dirname "$(readlink -f "${NVCC}")")/.." && pwd)
CUDA_VERSION=$("${NVCC}" --version | sed -nE 's/.*release ([0-9]+\.[0-9]+).*/\1/p')
[[ -n "${CUDA_VERSION}" ]] || fail "cannot read the CUDA version from ${NVCC} --version"
CUDA_MAJOR=${CUDA_VERSION%%.*}

if [[ "${CUDA_MAJOR}" == 12 ]] && (( ${CUDA_VERSION#*.} >= 8 )); then
    VARIANT=cu129; STEPS[1]="${TORCH_VLLM_CU129}"
elif [[ "${CUDA_MAJOR}" == 13 ]]; then
    VARIANT=cu130; STEPS[1]="${TORCH_VLLM_CU130}"
else
    fail "CUDA ${CUDA_VERSION} at ${CUDA_HOME_DIR} is not supported; CUDA 12.8 or newer is required"
fi

print_steps
echo "CUDA ${CUDA_VERSION} at ${CUDA_HOME_DIR}: installing the ${VARIANT} build of torch and vllm"

# Locate conda and activate its base environment.
for d in "${CONDA_ROOT}" "$(conda info --base 2>/dev/null)" ~/miniconda3 ~/anaconda3 ~/miniforge3 /opt/conda; do
    [[ -n "$d" && -f "$d/bin/activate" ]] && { CONDA_ROOT="$d"; break; }
done
[[ -f "${CONDA_ROOT}/bin/activate" ]] || fail "conda not found; set CONDA_ROOT=/path/to/conda"
source "${CONDA_ROOT}/bin/activate" || fail "cannot activate conda at ${CONDA_ROOT}"
echo
echo "Using conda at ${CONDA_ROOT}"

# Step 1: create the environment unless it exists, pin CUDA_HOME and activate it.
echo
echo "[1/${N}] ${STEPS[0]}"
if conda env list | awk -v n="${ENV_NAME}" '$1 == n { f = 1 } END { exit !f }'; then
    echo "env '${ENV_NAME}' already exists, skipping creation"
else
    eval "${STEPS[0]}" || fail "step 1 failed: ${STEPS[0]}"
fi
# Set on every activation, so extensions JIT-compiled at run time use the same toolkit.
conda env config vars set -n "${ENV_NAME}" CUDA_HOME="${CUDA_HOME_DIR}" > /dev/null \
    || fail "step 1 failed: conda env config vars set CUDA_HOME=${CUDA_HOME_DIR}"
conda activate "${ENV_NAME}" || fail "step 1 failed: conda activate ${ENV_NAME}"
export CUDA_HOME="${CUDA_HOME_DIR}" PATH="${CUDA_HOME_DIR}/bin:${PATH}"

# Steps 2 to N.
for ((i = 1; i < N; i++)); do
    echo
    echo "[$((i + 1))/${N}] ${STEPS[$i]}"
    eval "${STEPS[$i]}" || fail "step $((i + 1)) failed: ${STEPS[$i]}"
done

# Check that all CUDA packages are linked against the toolkit's CUDA major version.
echo
echo "Checking that torch, vllm, torchcodec, mamba-ssm and causal-conv1d use CUDA ${CUDA_MAJOR}"
python - "${CUDA_MAJOR}" <<'PY' || fail "CUDA version mismatch (see above); the env mixes CUDA runtimes"
import glob, os, re, subprocess, sys, sysconfig, torch
want, bad = sys.argv[1], 0
def report(ok, what):
    global bad
    bad += not ok
    print(f"  {'ok' if ok else 'MISMATCH':8} {what}")
report((torch.version.cuda or "").split(".")[0] == want, f"torch {torch.__version__} (CUDA {torch.version.cuda})")
site = sysconfig.get_paths()["purelib"]
for so in sorted(glob.glob(f"{site}/vllm/*.so") + glob.glob(f"{site}/torchcodec/*.so")
                 + glob.glob(f"{site}/selective_scan_cuda*.so") + glob.glob(f"{site}/causal_conv1d_cuda*.so")):
    m = re.search(r"libcudart\.so\.(\d+)", subprocess.run(["ldd", so], capture_output=True, text=True).stdout)
    if m:
        report(m.group(1) == want, f"{os.path.relpath(so, site)} -> libcudart.so.{m.group(1)}")
sys.exit(1 if bad else 0)
PY

echo
echo "Installation complete. Activate with: conda activate ${ENV_NAME}"
