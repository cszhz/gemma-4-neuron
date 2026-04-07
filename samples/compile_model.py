#!/usr/bin/env python3
"""
Compile any Gemma-4 variant for AWS Neuron.

Usage:
    python compile_model.py --variant e2b --tp_degree 4 --seq_len 2048
    python compile_model.py --variant 26b --tp_degree 4 --seq_len 2048
    python compile_model.py --variant e2b --tp_degree 2 --seq_len 512 --multimodal
"""

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.expanduser("~/work/gemma-4"))

from neuronx_distributed_inference.models.config import NeuronConfig
from modeling_gemma4 import (
    NeuronGemma4ForCausalLM,
    NeuronGemma4ForConditionalGeneration,
    Gemma4InferenceConfig,
)

VARIANTS = {
    "e2b":  ("~/models/gemma-4-E2B-it",       "~/neuron_models/gemma-4-E2B-it"),
    "e4b":  ("~/models/gemma-4-E4B-it",       "~/neuron_models/gemma-4-E4B-it"),
    "12b":  ("~/models/gemma-4-31B-it",        "~/neuron_models/gemma-4-31B-it"),
    "26b":  ("~/models/gemma-4-26B-A4B-it",    "~/neuron_models/gemma-4-26B-A4B-it"),
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=VARIANTS.keys(), required=True)
    p.add_argument("--tp_degree", type=int, default=4)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--seq_len", type=int, default=2048)
    p.add_argument("--multimodal", action="store_true", help="Compile with vision embedding support")
    p.add_argument("--output", type=str, default=None, help="Override compiled output path")
    return p.parse_args()


def main():
    args = parse_args()
    model_path = os.path.expanduser(VARIANTS[args.variant][0])
    compiled_path = args.output or os.path.expanduser(VARIANTS[args.variant][1])
    if args.multimodal:
        compiled_path += "-multimodal"

    print(f"=== Compiling Gemma-4 {args.variant.upper()} for Neuron ===")
    print(f"  Model:    {model_path}")
    print(f"  Output:   {compiled_path}")
    print(f"  TP:       {args.tp_degree}")
    print(f"  Seq len:  {args.seq_len}")
    print(f"  Multimodal: {args.multimodal}")

    neuron_config = NeuronConfig(
        tp_degree=args.tp_degree,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        max_context_length=args.seq_len,
        torch_dtype=torch.bfloat16,
        save_sharded_checkpoint=True,
        attn_kernel_enabled=False,
    )

    config = Gemma4InferenceConfig.from_pretrained(model_path, neuron_config=neuron_config)

    ModelClass = NeuronGemma4ForConditionalGeneration if args.multimodal else NeuronGemma4ForCausalLM
    model = ModelClass(model_path, config)

    t0 = time.time()
    model.compile(compiled_path)
    print(f"\nDone in {time.time()-t0:.1f}s -> {compiled_path}")


if __name__ == "__main__":
    main()
