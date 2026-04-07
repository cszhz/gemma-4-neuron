#!/usr/bin/env python3
"""
Compile Gemma-4-E4B-it for AWS Neuron (Trainium2).

Usage:
    python compile_e4b.py [--model_path PATH] [--compiled_path PATH] [--tp_degree N]
                          [--batch_size N] [--seq_len N]
"""

import argparse
import os
import sys
import time

import torch

from neuronx_distributed_inference.models.config import NeuronConfig
from neuronx_distributed_inference.utils.hf_adapter import load_pretrained_config

# Add current directory to path for modeling_gemma4
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modeling_gemma4 import NeuronGemma4ForCausalLM, Gemma4InferenceConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Compile Gemma4 E4B-it for Neuron")
    parser.add_argument("--model_path", type=str, default=os.path.expanduser("~/models/gemma-4-E4B-it"),
                        help="Path to HF model directory")
    parser.add_argument("--compiled_path", type=str, default=os.path.expanduser("~/neuron_models/gemma-4-E4B-it"),
                        help="Path to save compiled model")
    parser.add_argument("--tp_degree", type=int, default=4,
                        help="Tensor parallelism degree (default: 4 for trn2.3xlarge)")
    parser.add_argument("--batch_size", type=int, default=1,
                        help="Batch size for compilation")
    parser.add_argument("--seq_len", type=int, default=2048,
                        help="Max sequence length")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        choices=["bfloat16", "float16"],
                        help="Model dtype")
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 70)
    print("Gemma-4-E4B-it Neuron Compilation")
    print("=" * 70)
    print(f"  Model path:    {args.model_path}")
    print(f"  Compiled path: {args.compiled_path}")
    print(f"  TP degree:     {args.tp_degree}")
    print(f"  Batch size:    {args.batch_size}")
    print(f"  Seq length:    {args.seq_len}")
    print(f"  Dtype:         {args.dtype}")
    print("=" * 70)

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16

    # Create NeuronConfig
    neuron_config = NeuronConfig(
        tp_degree=args.tp_degree,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        max_context_length=args.seq_len,
        torch_dtype=dtype,
        save_sharded_checkpoint=True,
        # Disable NKI flash attention kernel: head_dim > 128 not supported
        attn_kernel_enabled=False,
    )

    # Create model config
    print("\n[1/3] Loading configuration...")
    config = Gemma4InferenceConfig.from_pretrained(
        args.model_path,
        neuron_config=neuron_config,
    )
    print(f"  Hidden size:      {config.hidden_size}")
    print(f"  Num layers:       {config.num_hidden_layers}")
    print(f"  Num heads:        {config.num_attention_heads}")
    print(f"  KV heads:         {config.num_key_value_heads}")
    print(f"  Head dim (cache): {config.head_dim}")
    print(f"  Global head dim:  {config.global_head_dim}")
    print(f"  Intermediate:     {config.intermediate_size}")
    print(f"  PLE dim:          {config.hidden_size_per_layer_input}")
    print(f"  Vocab size:       {config.vocab_size}")
    print(f"  KV shared layers: {config.num_kv_shared_layers}")
    print(f"  Double-wide MLP:  {config.use_double_wide_mlp}")

    # Create model
    print("\n[2/3] Initializing model...")
    model = NeuronGemma4ForCausalLM(args.model_path, config)

    # Compile
    print("\n[3/3] Compiling for Neuron (this may take a while)...")
    start = time.time()
    model.compile(args.compiled_path)
    elapsed = time.time() - start

    print(f"\nCompilation complete in {elapsed:.1f}s")
    print(f"Compiled model saved to: {args.compiled_path}")


if __name__ == "__main__":
    main()
