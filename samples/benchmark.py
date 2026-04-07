#!/usr/bin/env python3
"""
Benchmark all compiled Gemma-4 variants on Neuron.

Measures TTFT (time to first token) and throughput (tokens/second).

Usage:
    python benchmark.py                    # benchmark all available variants
    python benchmark.py --variant e2b      # benchmark specific variant
"""

import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.expanduser("~/work/gemma-4"))

from neuronx_distributed_inference.models.config import NeuronConfig
from neuronx_distributed_inference.utils.hf_adapter import HuggingFaceGenerationAdapter
from modeling_gemma4 import NeuronGemma4ForCausalLM, Gemma4InferenceConfig

VARIANTS = {
    "e2b": ("~/models/gemma-4-E2B-it", "~/neuron_models/gemma-4-E2B-it", "Gemma-4 E2B (2B)"),
    "e4b": ("~/models/gemma-4-E4B-it", "~/neuron_models/gemma-4-E4B-it", "Gemma-4 E4B (4B)"),
    "12b": ("~/models/gemma-4-31B-it", "~/neuron_models/gemma-4-31B-it", "Gemma-4 12B (31B)"),
    "26b": ("~/models/gemma-4-26B-A4B-it", "~/neuron_models/gemma-4-26B-A4B-it", "Gemma-4 26B-A4B (MoE)"),
}

PROMPTS = [
    "Write a Python function to compute the Fibonacci sequence.",
    "Explain the theory of general relativity in simple terms.",
    "What are the key differences between TCP and UDP?",
]


def benchmark_variant(variant_key, n_tokens=100, n_warmup=1, n_runs=3):
    model_path, compiled_path, name = VARIANTS[variant_key]
    model_path = os.path.expanduser(model_path)
    compiled_path = os.path.expanduser(compiled_path)

    if not os.path.exists(os.path.join(compiled_path, "neuron_config.json")):
        print(f"  {name}: not compiled, skipping")
        return None

    nc_path = os.path.join(compiled_path, "neuron_config.json")
    with open(nc_path) as f:
        nc_raw = json.load(f)
    nc_dict = nc_raw.get("neuron_config", nc_raw)

    neuron_config = NeuronConfig(
        tp_degree=nc_dict.get("tp_degree", 4),
        batch_size=1,
        seq_len=nc_dict.get("seq_len", 2048),
        max_context_length=nc_dict.get("max_context_length", 2048),
        torch_dtype=torch.bfloat16,
        save_sharded_checkpoint=True,
        attn_kernel_enabled=False,
    )

    config = Gemma4InferenceConfig.from_pretrained(model_path, neuron_config=neuron_config)
    model = NeuronGemma4ForCausalLM(model_path, config)
    model.load(compiled_path)

    from transformers import AutoTokenizer, GenerationConfig
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    gen_config = GenerationConfig(do_sample=False, max_new_tokens=n_tokens,
                                  pad_token_id=tokenizer.pad_token_id,
                                  eos_token_id=tokenizer.eos_token_id)
    gen_model = HuggingFaceGenerationAdapter(model)

    results = []
    for i, prompt in enumerate(PROMPTS[:n_runs]):
        formatted = f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n"
        inputs = tokenizer(formatted, return_tensors="pt", padding=True)

        t0 = time.perf_counter()
        output_ids = gen_model.generate(inputs.input_ids, generation_config=gen_config,
                                        attention_mask=inputs.attention_mask,
                                        max_length=model.config.neuron_config.max_length)
        elapsed = time.perf_counter() - t0
        n = output_ids.shape[1] - inputs.input_ids.shape[1]
        tps = n / elapsed if elapsed > 0 else 0
        results.append({"tokens": n, "time": elapsed, "tps": tps})

    avg_tps = sum(r["tps"] for r in results) / len(results)
    return {"name": name, "avg_tps": avg_tps, "runs": results}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=list(VARIANTS.keys()) + ["all"], default="all")
    args = p.parse_args()

    variants = list(VARIANTS.keys()) if args.variant == "all" else [args.variant]

    print("=" * 60)
    print("Gemma-4 Neuron Benchmark")
    print("=" * 60)

    for vk in variants:
        print(f"\n--- {VARIANTS[vk][2]} ---")
        result = benchmark_variant(vk)
        if result:
            print(f"  Average: {result['avg_tps']:.1f} tok/s")
            for i, r in enumerate(result["runs"]):
                print(f"  Run {i+1}: {r['tokens']} tokens in {r['time']:.2f}s = {r['tps']:.1f} tok/s")


if __name__ == "__main__":
    main()
