#!/usr/bin/env python3
"""
Inference example for Gemma-4-E2B-it on AWS Neuron.

Prerequisites:
    1. Run compile.py first (or compile.sh)
    2. Compiled model at ~/neuron_models/gemma-4-E2B-it/

Usage:
    python example.py [--prompt "Your prompt here"]
    python example.py --interactive
"""

import argparse
import json
import os
import sys
import time

import torch
from pathlib import Path
from transformers import AutoTokenizer, GenerationConfig

from neuronx_distributed_inference.models.config import NeuronConfig
from neuronx_distributed_inference.utils.hf_adapter import HuggingFaceGenerationAdapter, load_pretrained_config

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from modeling_gemma4 import NeuronGemma4ForCausalLM, Gemma4InferenceConfig


# Default paths
MODEL_PATH = os.path.expanduser("~/models/gemma-4-E2B-it")
COMPILED_PATH = os.path.expanduser("~/neuron_models/gemma-4-E2B-it")


def load_neuron_config_from_compiled(compiled_path: str) -> dict:
    """Load neuron_config.json from compiled model directory."""
    config_path = Path(compiled_path) / "neuron_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"neuron_config.json not found: {config_path}")
    with open(config_path) as f:
        data = json.load(f)
    return data.get("neuron_config", data)


def create_model(compiled_path: str, model_path: str):
    """Create and load the compiled Neuron model."""
    nc_dict = load_neuron_config_from_compiled(compiled_path)

    dtype_str = nc_dict.get("torch_dtype", "torch.bfloat16")
    if isinstance(dtype_str, str):
        dtype = getattr(torch, dtype_str.split(".")[-1]) if "." in dtype_str else torch.bfloat16
    else:
        dtype = dtype_str

    neuron_config = NeuronConfig(
        tp_degree=nc_dict.get("tp_degree", 4),
        batch_size=nc_dict.get("batch_size", 1),
        seq_len=nc_dict.get("seq_len", 2048),
        max_context_length=nc_dict.get("max_context_length", nc_dict.get("seq_len", 2048)),
        torch_dtype=dtype,
        save_sharded_checkpoint=nc_dict.get("save_sharded_checkpoint", True),
        attn_kernel_enabled=False,
    )

    config = Gemma4InferenceConfig.from_pretrained(model_path, neuron_config=neuron_config)
    model = NeuronGemma4ForCausalLM(model_path, config)
    model.load(compiled_path)
    return model


def format_chat_prompt(tokenizer, user_message: str) -> str:
    """Format using Gemma4 chat template."""
    messages = [
        {"role": "user", "content": user_message},
    ]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    except Exception:
        return f"<start_of_turn>user\n{user_message}<end_of_turn>\n<start_of_turn>model\n"


def main():
    parser = argparse.ArgumentParser(description="Gemma-4-E2B-it Neuron Inference")
    parser.add_argument("--prompt", type=str, default="Explain quantum computing in simple terms.",
                        help="Input prompt")
    parser.add_argument("--max_new_tokens", type=int, default=200, help="Max tokens to generate")
    parser.add_argument("--model_path", type=str, default=MODEL_PATH)
    parser.add_argument("--compiled_path", type=str, default=COMPILED_PATH)
    parser.add_argument("--interactive", action="store_true", help="Interactive chat mode")
    args = parser.parse_args()

    print("Loading tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    except (AttributeError, TypeError):
        from transformers import GemmaTokenizerFast
        tokenizer = GemmaTokenizerFast.from_pretrained(args.model_path, extra_special_tokens={})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print("Loading compiled model...")
    model = create_model(args.compiled_path, args.model_path)
    print("Model loaded successfully!\n")

    # Set up generation config
    generation_config = GenerationConfig(
        do_sample=False,
        max_new_tokens=args.max_new_tokens,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    # Wrap model with HuggingFace generation adapter for proper KV cache management
    generation_model = HuggingFaceGenerationAdapter(model)

    if args.interactive:
        print("=" * 60)
        print("Gemma-4-E2B-it Interactive Chat (type 'quit' to exit)")
        print("=" * 60)
        while True:
            user_input = input("\nYou: ").strip()
            if user_input.lower() in ("quit", "exit", "q"):
                break
            if not user_input:
                continue

            formatted = format_chat_prompt(tokenizer, user_input)
            inputs = tokenizer(formatted, return_tensors="pt", padding=True)

            start = time.perf_counter()
            output_ids = generation_model.generate(
                inputs.input_ids,
                generation_config=generation_config,
                attention_mask=inputs.attention_mask,
                max_length=model.config.neuron_config.max_length,
            )
            elapsed = time.perf_counter() - start

            response = tokenizer.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
            num_tokens = output_ids.shape[1] - inputs.input_ids.shape[1]

            print(f"\nGemma4: {response}")
            print(f"  [{num_tokens} tokens in {elapsed:.2f}s, {num_tokens/elapsed:.1f} tok/s]")
    else:
        formatted = format_chat_prompt(tokenizer, args.prompt)
        inputs = tokenizer(formatted, return_tensors="pt", padding=True)

        print(f"Prompt: {args.prompt}")
        print("-" * 60)

        start = time.perf_counter()
        output_ids = generation_model.generate(
            inputs.input_ids,
            generation_config=generation_config,
            attention_mask=inputs.attention_mask,
            max_length=model.config.neuron_config.max_length,
        )
        elapsed = time.perf_counter() - start

        response = tokenizer.decode(output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
        num_tokens = output_ids.shape[1] - inputs.input_ids.shape[1]

        print(f"Response: {response}")
        print("-" * 60)
        print(f"Generated {num_tokens} tokens in {elapsed:.2f}s ({num_tokens/elapsed:.1f} tok/s)")


if __name__ == "__main__":
    main()
