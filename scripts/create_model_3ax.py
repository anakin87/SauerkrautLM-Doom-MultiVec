"""
DOOM MultiVec 3-Axis Model Creator
===================================

Creates a fresh ModernBERT+Hash encoder ready to be wrapped by the
3-axis classifier (`DoomMultiVec3AxClassifier`). Encoder architecture is
identical to the original `create_model.py`; the head architecture
differs (three independent heads instead of one joint softmax) and is
defined in this file so `train_classifier_3ax.py` can import it.

Heads:
  turn_head    Linear(hidden, 3)    # turn_left / turn_none / turn_right
  shoot_head   Linear(hidden, 2)    # no_shoot / shoot
  forward_head Linear(hidden, 2)    # no_fwd / fwd

Pool: attention-weighted (same as original `pool_mode='attention'`).

Labels are explicit per-axis integer columns (turn/shoot/forward) emitted
by `record_oracle.py`. There is no soft-score / threshold decoding — this
is the deliberately simplified hard-label pipeline.

Usage:
    python scripts/create_model_3ax.py
    python scripts/create_model_3ax.py --num_layers 5 --output models/doom-multivec-3ax-5L
"""

import argparse
import json
import os
import shutil
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, ModernBertConfig

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from doom_multivec.model.modeling_doom_hash import ModernBertHashModel
from doom_multivec.model.tokenizer import create_ascii_tokenizer, save_tokenizer


# =============================================================================
# Model: 3-axis classifier (encoder + attn pool + 3 heads)
# =============================================================================

class DoomMultiVec3AxClassifier(nn.Module):
    """ModernBERT+Hash encoder with three independent classification heads
    for the MultiDiscrete([3, 2, 2]) action space (turn x shoot x forward).

    Loss is the equal-weight sum of three cross-entropy losses, one per
    head, computed from explicit integer labels (no soft-score decoding).
    """

    TURN_NAMES = ['turn_left', 'turn_none', 'turn_right']
    SHOOT_NAMES = ['no_shoot', 'shoot']
    FWD_NAMES = ['no_fwd', 'fwd']

    def __init__(self, encoder_path, use_flash_attn=False):
        super().__init__()
        self.use_flash_attn = use_flash_attn
        self.encoder = AutoModel.from_pretrained(
            encoder_path, trust_remote_code=True,
        )
        hidden_size = self.encoder.config.hidden_size

        # Attention pool (matches original DoomMultiVecClassifier 'attention' mode)
        self.attn_weight = nn.Linear(hidden_size, 1, bias=False)

        # Three independent heads
        self.turn_head = nn.Linear(hidden_size, 3)
        self.shoot_head = nn.Linear(hidden_size, 2)
        self.forward_head = nn.Linear(hidden_size, 2)

        self.hidden_size = hidden_size

    def enable_flash_attn(self):
        """Enable Flash Attention 2 dispatch.

        Only flips the attention implementation flag; does NOT cast weights
        to bf16. Casting weights to bf16 with AdamW destroys parameter
        updates at LayerNorm-scale weights (bf16's quantization spacing at
        magnitude 1.0 is ~7.8e-3, larger than typical updates of ~3e-4).
        Rely on `torch.amp.autocast(..., dtype=torch.bfloat16)` to feed
        bf16 inputs to FA2 at forward time.
        """
        self.encoder.config._attn_implementation = "flash_attention_2"
        self.encoder.config._attn_implementation_internal = "flash_attention_2"

    def _pool(self, token_embs, attention_mask):
        scores = self.attn_weight(token_embs).squeeze(-1)  # (batch, seq)
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask == 0, float('-inf'))
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (token_embs * weights).sum(dim=1)

    def forward(self, input_ids, attention_mask=None, depth_ids=None,
                turn_labels=None, shoot_labels=None, fwd_labels=None,
                turn_weight=None, shoot_weight=None, fwd_weight=None):
        """Forward pass.

        If hard labels (`turn_labels`, `shoot_labels`, `fwd_labels`) are
        passed, returns the equal-weight sum of three cross-entropy losses
        (plus the per-axis losses); otherwise returns logits only.

        Optional per-axis class-weight tensors (`turn_weight` [3],
        `shoot_weight` [2], `fwd_weight` [2]) rescale the per-class
        contribution via `F.cross_entropy(weight=...)`. In practice only
        `shoot_weight` is used, to counter the ~93/7 no_shoot/shoot imbalance.
        """
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            depth_ids=depth_ids,
        )
        token_embs = outputs.last_hidden_state  # (batch, seq, hidden)
        pooled = self._pool(token_embs, attention_mask)

        turn_logits = self.turn_head(pooled)
        shoot_logits = self.shoot_head(pooled)
        fwd_logits = self.forward_head(pooled)

        result = {
            'turn_logits': turn_logits,
            'shoot_logits': shoot_logits,
            'fwd_logits': fwd_logits,
        }

        if turn_labels is not None:
            loss_turn = F.cross_entropy(turn_logits, turn_labels, weight=turn_weight)
            loss_shoot = F.cross_entropy(shoot_logits, shoot_labels, weight=shoot_weight)
            loss_fwd = F.cross_entropy(fwd_logits, fwd_labels, weight=fwd_weight)
            result['loss_turn'] = loss_turn
            result['loss_shoot'] = loss_shoot
            result['loss_fwd'] = loss_fwd
            result['loss'] = loss_turn + loss_shoot + loss_fwd

        return result


# =============================================================================
# Script: create + save fresh encoder
# =============================================================================

def count_params(model):
    total = 0
    embedding = 0
    transformer = 0
    for name, p in model.named_parameters():
        total += p.numel()
        if "embedding" in name.lower() or "hash" in name.lower() or "tok_embed" in name.lower():
            embedding += p.numel()
        else:
            transformer += p.numel()
    return total, embedding, transformer


def main():
    parser = argparse.ArgumentParser(description="Create fresh encoder for the 3-axis classifier")
    parser.add_argument("--vocab_size", type=int, default=128)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=5)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--intermediate_size", type=int, default=512)
    parser.add_argument("--hash_projections", type=int, default=16)
    parser.add_argument("--max_position_embeddings", type=int, default=1536)
    parser.add_argument("--local_attention", type=int, default=128)
    parser.add_argument("--global_attn_every_n_layers", type=int, default=3)
    parser.add_argument("--output", type=str, default="models/doom-multivec-3ax-5L")
    args = parser.parse_args()

    print("=" * 60)
    print("DOOM MultiVec 3-Axis - Encoder Creator")
    print("=" * 60)

    # 1. Tokenizer
    print("\n[1/4] Creating ASCII tokenizer...")
    tokenizer = create_ascii_tokenizer()
    print(f"  Vocab size: {tokenizer.vocab_size}")
    print(f"  Model max length: {tokenizer.model_max_length}")

    # 2. Config
    print("\n[2/4] Creating model config...")
    config = ModernBertConfig(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_layers,
        num_attention_heads=args.num_heads,
        intermediate_size=args.intermediate_size,
        max_position_embeddings=args.max_position_embeddings,
        model_type="modernbert",
        architectures=["ModernBertHashModel"],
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
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.cls_token_id,
        eos_token_id=tokenizer.sep_token_id,
        cls_token_id=tokenizer.cls_token_id,
        sep_token_id=tokenizer.sep_token_id,
    )
    config.hash_projections = args.hash_projections

    # Depth DISABLED (vision-only). depth_bins=0 -> ModernBertHashModel builds
    # depth_embedding=None and ignores any depth_ids at forward. The dataset
    # (record_oracle.py) carries no depth_ids channel either: depth is privileged
    # scene geometry a screen-only agent wouldn't have, so it's excluded as a
    # "cheat". Set back to 16 to restore the paper's depth recipe.
    config.depth_bins = 0

    config.auto_map = {
        "AutoModel": "modeling_doom_hash.ModernBertHashModel",
    }

    print(f"  Hidden Size:      {args.hidden_size}")
    print(f"  Layers:           {args.num_layers}")
    print(f"  Heads:            {args.num_heads} (head_dim={args.hidden_size // args.num_heads})")
    print(f"  Intermediate:     {args.intermediate_size}")
    print(f"  Hash Projections: {args.hash_projections}")
    print(f"  Max Positions:    {args.max_position_embeddings}")

    # 3. Build encoder
    print("\n[3/4] Building encoder...")
    model = ModernBertHashModel(config)
    total, emb_params, trans_params = count_params(model)
    print(f"  Embeddings:  {emb_params:>10,} ({emb_params / 1e6:.4f}M)")
    print(f"  Transformer: {trans_params:>10,} ({trans_params / 1e6:.4f}M)")
    print(f"  Total:       {total:>10,} ({total / 1e6:.4f}M)")

    # 4. Save
    print(f"\n[4/4] Saving to {args.output}...")
    os.makedirs(args.output, exist_ok=True)
    model.save_pretrained(args.output)
    config.save_pretrained(args.output)
    save_tokenizer(tokenizer, args.output)

    src_modeling = os.path.join(
        os.path.dirname(__file__), "..", "src", "doom_multivec", "model", "modeling_doom_hash.py",
    )
    shutil.copy2(src_modeling, os.path.join(args.output, "modeling_doom_hash.py"))
    print(f"  Copied modeling_doom_hash.py for trust_remote_code")

    hash_config = {
        "projections": args.hash_projections,
        "vocab_size": args.vocab_size,
        "hidden_size": args.hidden_size,
    }
    with open(os.path.join(args.output, "hash_config.json"), "w") as f:
        json.dump(hash_config, f, indent=2)

    info = {
        "model_type": "DOOM-MultiVec-Hash-3Ax",
        "description": "ModernBERT+Hash encoder for 3-axis MultiDiscrete classifier (turn x shoot x forward)",
        "head_architecture": {
            "turn":    {"out_dim": 3, "names": DoomMultiVec3AxClassifier.TURN_NAMES},
            "shoot":   {"out_dim": 2, "names": DoomMultiVec3AxClassifier.SHOOT_NAMES},
            "forward": {"out_dim": 2, "names": DoomMultiVec3AxClassifier.FWD_NAMES},
        },
        "parameters": {
            "total_raw": total,
            "embeddings_raw": emb_params,
            "transformer_raw": trans_params,
        },
        "architecture": {
            "hidden_size": args.hidden_size,
            "num_layers": args.num_layers,
            "num_attention_heads": args.num_heads,
            "intermediate_size": args.intermediate_size,
            "hash_projections": args.hash_projections,
            "max_position_embeddings": args.max_position_embeddings,
            "local_attention": args.local_attention,
            "global_attn_every_n_layers": args.global_attn_every_n_layers,
        },
        "tokenizer": {
            "type": "char-level ASCII",
            "vocab_size": tokenizer.vocab_size,
            "model_max_length": tokenizer.model_max_length,
        },
    }
    with open(os.path.join(args.output, "model_info.json"), "w") as f:
        json.dump(info, f, indent=2)

    print(f"\n  Saved files:")
    for fname in sorted(os.listdir(args.output)):
        fpath = os.path.join(args.output, fname)
        size = os.path.getsize(fpath)
        if size > 1024:
            print(f"    {fname:40s} {size / 1024:.1f} KB")
        else:
            print(f"    {fname:40s} {size} B")

    print(f"\n{'=' * 60}")
    print(f"Encoder saved to: {args.output}")
    print(f"Total parameters: {total:,} ({total / 1e6:.4f}M)")
    print(f"{'=' * 60}")

    print(f"\nNext step:")
    print(f"  python scripts/train_classifier_3ax.py --model {args.output} --data data/oracle-demos --bf16")


if __name__ == "__main__":
    main()
