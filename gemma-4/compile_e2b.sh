#!/bin/bash
# Compile Gemma-4-E2B-it for AWS Neuron (Trainium2)
#
# Usage:
#   bash compile.sh                    # default settings
#   bash compile.sh --seq_len 4096     # custom seq length
#   bash compile.sh --tp_degree 2      # custom TP

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="/opt/aws_neuronx_venv_pytorch_2_9_nxd_inference"

echo "Activating Neuron venv: ${VENV}"
source "${VENV}/bin/activate"

export NEURON_CC_FLAGS="--retry_failed_compilation"

echo "Starting compilation..."
python3 "${SCRIPT_DIR}/compile_e2b.py" \
    --model_path ~/models/gemma-4-E2B-it \
    --compiled_path ~/neuron_models/gemma-4-E2B-it \
    --tp_degree 4 \
    --batch_size 1 \
    --seq_len 2048 \
    "$@"

echo ""
echo "Done! To run inference:"
echo "  source ${VENV}/bin/activate"
echo "  python3 ${SCRIPT_DIR}/example.py --prompt 'Hello, how are you?'"
echo "  python3 ${SCRIPT_DIR}/example.py --interactive"
