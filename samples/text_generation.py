#!/usr/bin/env python3
"""
Text generation sample for all 4 Gemma-4 variants on AWS Neuron.

Supports: E2B, E4B, 12B, 26B-A4B
Usage:
    python text_generation.py --variant e2b --prompt "Explain quantum computing."
    python text_generation.py --variant 26b --prompt "Write a haiku about AI."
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
    "e2b": {
        "model_path": "~/models/gemma-4-E2B-it",
        "compiled_path": "~/neuron_models/gemma-4-E2B-it",
        "name": "Gemma-4 E2B (2B)",
    },
    "e4b": {
        "model_path": "~/models/gemma-4-E4B-it",
        "compiled_path": "~/neuron_models/gemma-4-E4B-it",
        "name": "Gemma-4 E4B (4B)",
    },
    "12b": {
        "model_path": "~/models/gemma-4-31B-it",
        "compiled_path": "~/neuron_models/gemma-4-31B-it",
        "name": "Gemma-4 12B (31B)",
    },
    "26b": {
        "model_path": "~/models/gemma-4-26B-A4B-it",
        "compiled_path": "~/neuron_models/gemma-4-26B-A4B-it",
        "name": "Gemma-4 26B-A4B (MoE)",
    },
}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", choices=VARIANTS.keys(), default="e2b")
    p.add_argument("--prompt", default="Explain quantum computing in simple terms.")
    p.add_argument("--max_new_tokens", type=int, default=200)
    return p.parse_args()


def main():
    args = parse_args()
    v = VARIANTS[args.variant]
    model_path = os.path.expanduser(v["model_path"])
    compiled_path = os.path.expanduser(v["compiled_path"])

    print(f"=== {v['name']} Text Generation ===")

    # Load neuron config from compiled model
    nc_path = os.path.join(compiled_path, "neuron_config.json")
    with open(nc_path) as f:
        nc_dict = json.load(f).get("neuron_config", json.load(open(nc_path)))

    neuron_config = NeuronConfig(
        tp_degree=nc_dict.get("tp_degree", 4),
        batch_size=nc_dict.get("batch_size", 1),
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

    # Format prompt
    messages = [{"role": "user", "content": args.prompt}]
    try:
        formatted = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        formatted = f"<start_of_turn>user\n{args.prompt}<end_of_turn>\n<start_of_turn>model\n"

    inputs = tokenizer(formatted, return_tensors="pt", padding=True)
    gen_config = GenerationConfig(do_sample=False, max_new_tokens=args.max_new_tokens,
                                  pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
    gen_model = HuggingFaceGenerationAdapter(model)

    t0 = time.perf_counter()
    output_ids = gen_model.generate(inputs.input_ids, generation_config=gen_config,
                                    attention_mask=inputs.attention_mask,
                                    max_length=model.config.neuron_config.max_length)
    elapsed = time.perf_counter() - t0

    response = tokenizer.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    n_tokens = output_ids.shape[1] - inputs.input_ids.shape[1]

    print(f"\nPrompt: {args.prompt}")
    print(f"Response: {response}")
    print(f"\n[{n_tokens} tokens in {elapsed:.2f}s, {n_tokens/elapsed:.1f} tok/s]")


if __name__ == "__main__":
    main()
