#!/usr/bin/env python3
"""
Image understanding sample for Gemma-4 on AWS Neuron.

Processes an image through the vision encoder (CPU) and text decoder (Neuron).

Usage:
    python image_understanding.py --image /path/to/image.jpg
    python image_understanding.py  # uses default GoldenGate.png
"""

import argparse
import json
import os
import sys
import time
import urllib.request

import torch

sys.path.insert(0, os.path.expanduser("~/work/gemma-4"))

from neuronx_distributed_inference.models.config import NeuronConfig
from modeling_gemma4 import NeuronGemma4ForConditionalGeneration, Gemma4InferenceConfig
from gemma4_vision_encoder import Gemma4VisionConfig, preprocess_image, load_vision_encoder

DEFAULT_IMAGE = "https://raw.githubusercontent.com/google-gemma/cookbook/refs/heads/main/Demos/sample-data/GoldenGate.png"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--image", default=None, help="Path to image file or URL")
    p.add_argument("--prompt", default="Describe this image in detail.")
    p.add_argument("--model_path", default=os.path.expanduser("~/models/gemma-4-E2B-it"))
    p.add_argument("--compiled_path", default=os.path.expanduser("~/neuron_models/gemma-4-E2B-it-multimodal"))
    p.add_argument("--tp_degree", type=int, default=2)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--max_new_tokens", type=int, default=200)
    return p.parse_args()


def main():
    args = parse_args()

    # Download default image if needed
    if args.image is None:
        local = "/tmp/GoldenGate.png"
        if not os.path.exists(local):
            urllib.request.urlretrieve(DEFAULT_IMAGE, local)
        args.image = local

    print("=== Gemma-4 Image Understanding on Neuron ===")

    # Load configs
    with open(os.path.join(args.model_path, "config.json")) as f:
        raw = json.load(f)
    vision_cfg = Gemma4VisionConfig.from_dict(raw["vision_config"])
    text_hidden = raw["text_config"]["hidden_size"]

    # Vision encode (CPU)
    print("\n[1] Vision encoding...")
    encoder, embedder = load_vision_encoder(args.model_path, vision_cfg, text_hidden)
    pixels, pos_ids, n_soft = preprocess_image(args.image)

    t0 = time.time()
    with torch.no_grad():
        hidden = encoder(pixels.to(torch.bfloat16), pos_ids)
        img_emb = embedder(hidden.unsqueeze(0))
    print(f"  {img_emb.shape[1]} soft tokens, {time.time()-t0:.2f}s")

    # Build input_ids
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(os.path.join(args.model_path, "tokenizer.json"))
    image_token_id = raw["image_token_id"]
    boi_id, eoi_id = raw["boi_token_id"], raw["eoi_token_id"]

    n_img = img_emb.shape[1]
    user_ids = tokenizer.encode("user\n").ids
    prompt_ids = tokenizer.encode("\n" + args.prompt).ids
    model_ids = tokenizer.encode("model\n").ids
    ids = [2, 105] + user_ids + [boi_id] + [image_token_id]*n_img + [eoi_id] + prompt_ids + [106, 107, 105] + model_ids
    input_ids = torch.tensor([ids], dtype=torch.int32)

    if input_ids.shape[1] > args.seq_len:
        print(f"  Input too long ({input_ids.shape[1]}), reduce image quality")
        return

    # Pad and build vision tensors
    padded = torch.nn.functional.pad(input_ids, (0, args.seq_len - input_ids.shape[1]), value=0)
    B, S = padded.shape
    positions = (padded[0] == image_token_id).nonzero(as_tuple=True)[0]
    ve = torch.zeros(B, S, text_hidden, dtype=torch.bfloat16)
    ve[0, :n_img] = img_emb.squeeze(0)[:n_img].to(torch.bfloat16)
    vm = torch.full((B, S, 1), S-1, dtype=torch.int32)
    vm[0, :n_img, 0] = positions.to(torch.int32)

    # Load Neuron model
    print("\n[2] Loading Neuron text decoder...")
    neuron_config = NeuronConfig(tp_degree=args.tp_degree, batch_size=1, seq_len=args.seq_len,
                                  max_context_length=args.seq_len, torch_dtype=torch.bfloat16,
                                  save_sharded_checkpoint=True, attn_kernel_enabled=False)
    config = Gemma4InferenceConfig.from_pretrained(args.model_path, neuron_config=neuron_config)
    model = NeuronGemma4ForConditionalGeneration(args.model_path, config)
    model.load(args.compiled_path)

    # Generate
    print("\n[3] Generating response...")
    from verify_image import generate_with_image
    eos_ids = raw.get("eos_token_id", [1, 106])
    if isinstance(eos_ids, int): eos_ids = [eos_ids]

    t0 = time.time()
    gen_ids = generate_with_image(model, padded, ve, vm,
                                  max_new_tokens=min(args.max_new_tokens, args.seq_len - input_ids.shape[1]),
                                  eos_token_ids=eos_ids, image_token_id=image_token_id)
    elapsed = time.time() - t0

    new_ids = gen_ids[0, args.seq_len:].tolist()
    response = tokenizer.decode(new_ids)
    print(f"\nPrompt: {args.prompt}")
    print(f"Response: {response}")
    print(f"\n[{len(new_ids)} tokens in {elapsed:.2f}s, {len(new_ids)/elapsed:.1f} tok/s]")


if __name__ == "__main__":
    main()
