#!/usr/bin/env python3
"""
Compile Gemma-4-26B-A4B-it (MoE) for AWS Neuron (Trainium2).

Usage:
    python compile_26b.py [--model_path PATH] [--compiled_path PATH] [--tp_degree N]
                          [--batch_size N] [--seq_len N]
"""

import argparse
import os
import sys
import time

import torch

from neuronx_distributed_inference.models.config import NeuronConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modeling_gemma4 import NeuronGemma4ForCausalLM, Gemma4InferenceConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Compile Gemma4 26B-A4B-it (MoE) for Neuron")
    parser.add_argument("--model_path", type=str, default=os.path.expanduser("~/models/gemma-4-26B-A4B-it"))
    parser.add_argument("--compiled_path", type=str, default=os.path.expanduser("~/neuron_models/gemma-4-26B-A4B-it"))
    parser.add_argument("--tp_degree", type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16"])
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 70)
    print("Gemma-4-26B-A4B-it (MoE) Neuron Compilation")
    print("=" * 70)
    print(f"  Model path:    {args.model_path}")
    print(f"  Compiled path: {args.compiled_path}")
    print(f"  TP degree:     {args.tp_degree}")
    print(f"  Batch size:    {args.batch_size}")
    print(f"  Seq length:    {args.seq_len}")
    print(f"  Dtype:         {args.dtype}")
    print("=" * 70)

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16

    neuron_config = NeuronConfig(
        tp_degree=args.tp_degree,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        max_context_length=args.seq_len,
        torch_dtype=dtype,
        save_sharded_checkpoint=True,
        attn_kernel_enabled=False,
    )

    print("\n[1/3] Loading configuration...")
    config = Gemma4InferenceConfig.from_pretrained(args.model_path, neuron_config=neuron_config)
    print(f"  Hidden size:       {config.hidden_size}")
    print(f"  Num layers:        {config.num_hidden_layers}")
    print(f"  Num heads:         {config.num_attention_heads}")
    print(f"  KV heads:          {config.num_key_value_heads}")
    print(f"  Global KV heads:   {config.num_global_key_value_heads}")
    print(f"  Head dim (cache):  {config.head_dim}")
    print(f"  Global head dim:   {config.global_head_dim}")
    print(f"  Intermediate:      {config.intermediate_size}")
    print(f"  Vocab size:        {config.vocab_size}")
    print(f"  MoE enabled:       {config.enable_moe_block}")
    print(f"  Num experts:       {config.num_experts}")
    print(f"  Top-K experts:     {config.top_k_experts}")
    print(f"  MoE intermediate:  {config.moe_intermediate_size}")
    print(f"  attention_k_eq_v:  {config.attention_k_eq_v}")

    print("\n[2/3] Initializing model...")
    model = NeuronGemma4ForCausalLM(args.model_path, config)

    print("\n[3/3] Compiling for Neuron (this may take a while)...")
    start = time.time()
    model.compile(args.compiled_path)
    elapsed = time.time() - start

    print(f"\nCompilation complete in {elapsed:.1f}s")
    print(f"Compiled model saved to: {args.compiled_path}")


if __name__ == "__main__":
    main()
