"""
Create the fresh 4-layer ModernBERT encoder for the conv-stem model.

Saves a plain `ModernBertModel` (config + weights) that ConvStemPolicy /
DoomConvStemClassifier load via `AutoModel.from_pretrained` — no hash embedding, no
depth, no custom modeling file, no trust_remote_code (we feed `inputs_embeds` from
the conv stem, so none of the token-embedding machinery is needed).

  Brain: 4 layers, hidden 128, 4 heads, intermediate 512  (~1.05M params)
  Stem:  ~43K params (added at model-construction time, not saved here)
  Total classifier: ~1.10M params  ("around 1.3M")

Attention layout for 4 layers (`global_attn_every_n_layers=3`): a ModernBERT layer
is GLOBAL when `layer_id % 3 == 0`, else LOCAL. So layers 0 and 3 are global, 1 and 2
local -> two global passes over the full 40x25 grid, and the LAST layer (3) is
global, which is what the attention pool reads.

Usage:
    python cnn_no_fwd/scripts/create_model.py                       # -> models/doom-cnn-4L
"""

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))   # cnn_no_fwd/scripts
CNN = os.path.dirname(HERE)                          # cnn_no_fwd
sys.path.insert(0, CNN)
sys.path.insert(0, HERE)

import torch
from transformers import ModernBertConfig, ModernBertModel

from config import (
    IN_CH, N_FRAMES, N_PREV, N_ACTION_STATES, RES_H, RES_W, GRID_H, GRID_W, N_TOKENS,
)
from model import DoomConvStemClassifier


def main():
    ap = argparse.ArgumentParser(description="Create the conv-stem ModernBERT encoder")
    ap.add_argument("--hidden-size", type=int, default=128)
    ap.add_argument("--num-layers", type=int, default=4,
                    help="4 -> ~1.05M brain (the final version).")
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--intermediate-size", type=int, default=512)
    ap.add_argument("--max-position-embeddings", type=int, default=1536,
                    help="RoPE cap; must be >= N_TOKENS (1000). Not a param table.")
    ap.add_argument("--local-attention", type=int, default=128)
    ap.add_argument("--global-attn-every-n-layers", type=int, default=3)
    ap.add_argument("--vocab-size", type=int, default=32,
                    help="Token-embedding table is dead weight (inputs_embeds only); "
                         "keep the vocab tiny so it costs ~nothing.")
    ap.add_argument("--output", default="models/doom-cnn-4L")
    args = ap.parse_args()

    print("=" * 60)
    print("DOOM Conv-Stem — Encoder Creator")
    print("=" * 60)

    config = ModernBertConfig(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        intermediate_size=args.intermediate_size,
        max_position_embeddings=args.max_position_embeddings,
        model_type="modernbert",
        attention_bias=False,
        attention_dropout=0.0,
        local_attention=args.local_attention,
        global_attn_every_n_layers=args.global_attn_every_n_layers,
        local_rope_theta=10000.0,
        global_rope_theta=160000.0,
        hidden_activation="gelu",
        embedding_dropout=0.0,
        mlp_dropout=0.0,
        layer_norm_eps=1e-5,
        norm_eps=1e-5,
        mlp_bias=False,
        norm_bias=False,
        initializer_range=0.02,
        initializer_cutoff_factor=2.0,
        tie_word_embeddings=False,
        use_cache=False,
        # All unused (we feed inputs_embeds, no tokenizer) — pin to 0 so they stay
        # inside the tiny vocab and don't trip config validation warnings.
        pad_token_id=0, bos_token_id=0, eos_token_id=0,
        cls_token_id=0, sep_token_id=0,
    )

    print(f"\n[1/3] Building encoder ({args.num_layers}L, hidden {args.hidden_size})...")
    encoder = ModernBertModel(config)
    global_layers = [i for i in range(args.num_layers)
                     if i % args.global_attn_every_n_layers == 0]
    print(f"  Global-attention layers: {global_layers}  (last layer global: "
          f"{args.num_layers - 1 in global_layers})")

    print(f"\n[2/3] Saving encoder to {args.output}...")
    os.makedirs(args.output, exist_ok=True)
    encoder.save_pretrained(args.output)
    stem_config = {
        "input_resolution": [RES_H, RES_W], "n_frames": N_FRAMES, "in_channels": IN_CH,
        "n_prev_actions": N_PREV, "n_action_states": N_ACTION_STATES,
        "token_grid": [GRID_H, GRID_W], "n_tokens": N_TOKENS,
        "stem": "Conv2d(9->32,s2) -> ReLU -> Conv2d(32->128,s2) -> ReLU",
    }
    with open(os.path.join(args.output, "stem_config.json"), "w") as f:
        json.dump(stem_config, f, indent=2)

    print(f"\n[3/3] Assembling full classifier to count params...")
    clf = DoomConvStemClassifier(args.output)
    n_total = sum(p.numel() for p in clf.parameters())
    n_stem = sum(p.numel() for p in clf.stem.parameters())
    n_enc = sum(p.numel() for p in clf.encoder.parameters())
    n_heads = n_total - n_stem - n_enc
    torch.save(clf.state_dict(), os.path.join(args.output, "model_init.pt"))

    print("\n" + "=" * 60)
    print(f"  Stem:        {n_stem:>10,} ({n_stem / 1e6:.4f}M)")
    print(f"  Encoder:     {n_enc:>10,} ({n_enc / 1e6:.4f}M)")
    print(f"  Pool+heads:  {n_heads:>10,} ({n_heads / 1e6:.4f}M)")
    print(f"  TOTAL:       {n_total:>10,} ({n_total / 1e6:.4f}M)")
    print("=" * 60)
    print(f"\nEncoder saved to: {args.output}\nNext:")
    print(f"  python cnn_no_fwd/scripts/record_simple_oracle.py --episodes 400 --output data/cnn-oracle")
    print(f"  python cnn_no_fwd/scripts/train_sft.py --data data/cnn-oracle --base-model {args.output} --bf16")


if __name__ == "__main__":
    main()
