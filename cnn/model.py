"""
The conv-stem neural architecture: a learned "eye" in front of ModernBERT.

  ConvStem     9-ch frame stack @160x100 -> (B, 1000, 128) sequence
  _StemTrunk   stem + ModernBERT encoder + attention pool -> pooled (B, hidden)
  DoomConvStemClassifier   trunk + 3 heads   (the SFT model)

The stem replaces the ASCII/hash-embedding/tokenizer front-end entirely: it feeds
ModernBERT via `inputs_embeds`, so the brain, the attention pool, and the action
heads keep the roles they had in the 3-axis pipeline — only the way each of the 1000
grid cells' 128 numbers are produced changed. Attention mask is all-ones (every cell
is a valid image patch).

This is the shared-architecture module (the analog of the original
`modeling_doom_hash.py`): the SFT `DoomConvStemClassifier` lives here, and the PPO
`ConvStemPolicy` (in `ppo_core.py`) subclasses `_StemTrunk` from here — so `ConvStem`
is defined exactly once and can't drift between the two. Design: ../future2.md.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from config import IN_CH, RES_H, RES_W, N_PREV, N_ACTION_STATES


# =============================================================================
# The eye
# =============================================================================

class ConvStem(nn.Module):
    """3 RGB frames (9ch) @160x100 -> (B, 1000, hidden) sequence for ModernBERT.

    Two stride-2 3x3 convs downsample 160x100 -> 40x25 (the 1000-token grid). The
    last N_PREV actions are embedded and broadcast-added to every cell so the model
    can discount ego-motion — both the pan from turning and the looming from moving
    forward (in defend_the_center the player moves forward, so a forward press zooms
    the scene; without this cue that looming is indistinguishable from an enemy
    charging). One embedding slot per inter-frame gap, packed into a single table
    with a per-slot index offset so slot order is preserved.
    """

    def __init__(self, in_ch=IN_CH, hidden=128, n_prev=N_PREV,
                 n_action_states=N_ACTION_STATES):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=3, stride=2, padding=1),   # 160x100 -> 80x50
            nn.ReLU(inplace=True),
            nn.Conv2d(32, hidden, kernel_size=3, stride=2, padding=1),  # 80x50  -> 40x25
            nn.ReLU(inplace=True),
        )
        self.n_prev = n_prev
        self.n_action_states = n_action_states
        self.act_emb = nn.Embedding(n_prev * n_action_states, hidden)
        nn.init.normal_(self.act_emb.weight, std=0.02)

    def forward(self, frames, prev_actions):
        """frames: (B, 9, RES_H, RES_W) uint8 or float; prev_actions: (B, N_PREV) long."""
        if frames.dtype == torch.uint8:
            frames = frames.float()
        x = frames / 255.0
        x = self.conv(x)                                # (B, hidden, 25, 40)
        x = x.flatten(2).transpose(1, 2)                # (B, 1000, hidden) row-major
        offsets = torch.arange(self.n_prev, device=prev_actions.device) * self.n_action_states
        act = self.act_emb(prev_actions.long() + offsets).sum(dim=1)   # (B, hidden)
        return x + act[:, None, :]


# =============================================================================
# Shared trunk: stem + encoder + attention pool
# =============================================================================

class _StemTrunk(nn.Module):
    """stem + ModernBERT encoder + learned attention pool -> pooled (B, hidden).

    Subclassed by DoomConvStemClassifier (here) and ConvStemPolicy (in ppo_core.py).
    """

    def __init__(self, encoder_dir):
        super().__init__()
        # Plain ModernBertModel (no hash embedding, no depth). We always feed
        # `inputs_embeds`, so the token-embedding table is unused dead weight — the
        # encoder is created with a tiny vocab in create_model.py to keep it small.
        self.encoder = AutoModel.from_pretrained(encoder_dir)
        hidden = self.encoder.config.hidden_size
        self.stem = ConvStem(hidden=hidden)
        self.attn_weight = nn.Linear(hidden, 1, bias=False)
        self.hidden_size = hidden

    def encode(self, frames, prev_actions):
        embeds = self.stem(frames, prev_actions)                     # (B, 1000, H)
        mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=embeds.device)
        out = self.encoder(inputs_embeds=embeds, attention_mask=mask)
        token_embs = out.last_hidden_state                           # (B, 1000, H)
        scores = self.attn_weight(token_embs).squeeze(-1)            # (B, 1000)
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)         # every cell valid
        return (token_embs * weights).sum(dim=1)                     # (B, H)


# =============================================================================
# SFT classifier
# =============================================================================

class DoomConvStemClassifier(_StemTrunk):
    """Conv-stem ModernBERT with three independent heads for MultiDiscrete([3,2,2]).

    Loss is the equal-weight sum of three per-axis cross-entropies from explicit
    integer labels (turn/shoot/forward). attn_weight + the 3 heads share names with
    ConvStemPolicy, so an SFT checkpoint loads straight in via load_sft_into_policy.
    """

    TURN_NAMES = ['turn_left', 'turn_none', 'turn_right']
    SHOOT_NAMES = ['no_shoot', 'shoot']
    FWD_NAMES = ['no_fwd', 'fwd']

    def __init__(self, encoder_dir):
        super().__init__(encoder_dir)
        self.turn_head = nn.Linear(self.hidden_size, 3)
        self.shoot_head = nn.Linear(self.hidden_size, 2)
        self.forward_head = nn.Linear(self.hidden_size, 2)

    def forward(self, frames, prev_actions, turn_labels=None, shoot_labels=None,
                fwd_labels=None):
        pooled = self.encode(frames, prev_actions)
        turn_logits = self.turn_head(pooled)
        shoot_logits = self.shoot_head(pooled)
        fwd_logits = self.forward_head(pooled)
        result = {'turn_logits': turn_logits, 'shoot_logits': shoot_logits,
                  'fwd_logits': fwd_logits}
        if turn_labels is not None:
            loss_turn = F.cross_entropy(turn_logits, turn_labels)
            loss_shoot = F.cross_entropy(shoot_logits, shoot_labels)
            loss_fwd = F.cross_entropy(fwd_logits, fwd_labels)
            result['loss_turn'] = loss_turn
            result['loss_shoot'] = loss_shoot
            result['loss_fwd'] = loss_fwd
            result['loss'] = loss_turn + loss_shoot + loss_fwd
        return result
