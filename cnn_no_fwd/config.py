"""
Shared constants + numpy helpers for the CNN-stem DOOM pipeline.

Pure-numpy (no torch, no vizdoom) so it is cheap to import everywhere — in the
oracle recorder, the SFT dataset, and every VizDoom subprocess the PPO vector env
spawns.

The design (see ../future2.md): replace the ASCII/tokenizer front-end with a small
learned conv stem. The observation is a stack of `N_FRAMES` RGB frames at
`RES_H x RES_W`; the stem strides that down to the SAME 40x25 = 1000-token grid the
ModernBERT brain reads, so token count / brain compute / latency are unchanged and
only the per-cell features get better (color + salience + motion).
"""

import numpy as np

# --- Conv-stem input geometry -------------------------------------------------
RES_W, RES_H = 160, 100          # conv-stem input resolution (pixels), per future2
N_FRAMES = 3                     # previous 2 frames + current  -> motion
IN_CH = N_FRAMES * 3             # 9 input channels (3 frames x RGB)

# Two stride-2 3x3 convs take 160x100 -> 40x25 exactly (each dim / 4).
GRID_H, GRID_W = RES_H // 4, RES_W // 4   # 25 x 40
N_TOKENS = GRID_H * GRID_W               # 1000  (== ModernBERT sequence length)

FRAME_HWC = (RES_H, RES_W, 3)            # single-frame storage shape, uint8
FRAME_PIXELS = RES_H * RES_W * 3         # 48,000  bytes per stored frame
STACK_PIXELS = IN_CH * RES_H * RES_W     # 144,000 bytes per 9-channel stack

# --- Actions ------------------------------------------------------------------
# MultiDiscrete([3, 2]) = turn(L/none/R) x shoot(no/yes).  (No forward: this is the
# no-fwd variant — the player never moves forward, so the action space drops it.)
# We flatten the 6 combos to a single index for the prev-action embedding, plus a
# START token used for episode-start gaps (and the repeated-frame gap at step 1).
N_ACTION_COMBOS = 3 * 2          # 6
START_ACTION = N_ACTION_COMBOS   # 6  ("no previous action")
N_ACTION_STATES = N_ACTION_COMBOS + 1  # 7

# One prev-action per inter-frame gap: N_FRAMES frames -> N_FRAMES-1 transitions.
# Each transition's ego-motion is explained by the action that caused it, so the
# model gets the last (N_FRAMES-1) actions, oldest-first: [a_{t-2}, a_{t-1}].
N_PREV = N_FRAMES - 1            # 2

# Flat observation for the PPO vector env: the raveled 9-ch stack followed by the
# N_PREV prev-action bytes. Kept as a single uint8 vector so the PPO rollout buffer
# stays one tensor (and small: uint8, not int64).
OBS_LEN = STACK_PIXELS + N_PREV

# --- VizDoom / eval ------------------------------------------------------------
FRAME_SKIP = 4                   # action repeat (matched train+eval; VizDoom convention)
EPISODE_TIMEOUT = 2100
TICS_PER_SECOND = 35

# Seed pools (one role each, all disjoint). See ../notes.md "Seed convention".
SEED_ROLLOUT = 42        # PPO training rollouts
SEED_INLOOP_EVAL = 30000  # in-loop sanity eval (diagnostics only, never selection)
SEED_SELECTION = 50000   # offline snapshot rerank (acknowledged-biased)
SEED_TEST = 10000        # held-out test — the one comparable number


def combine_action(turn, shoot):
    """(turn 0..2, shoot 0..1) -> flat index 0..5."""
    return int(turn) * 2 + int(shoot)


def stack_channels(frames):
    """List of `N_FRAMES` (H, W, 3) uint8 frames (oldest first) -> (9, H, W) uint8.

    Channel order is [f0_RGB, f1_RGB, f2_RGB] with f2 = current frame. The SFT
    dataset and the live env MUST build the stack the same way (they both call
    this) so there is zero train/serve skew.
    """
    hwc = np.concatenate(list(frames), axis=2)   # (H, W, 9)
    return np.ascontiguousarray(hwc.transpose(2, 0, 1))  # (9, H, W)


def pack_obs(stack_u8, prev_actions):
    """(9, H, W) uint8 stack + length-N_PREV prev-action list -> (OBS_LEN,) uint8."""
    obs = np.empty(OBS_LEN, dtype=np.uint8)
    obs[:STACK_PIXELS] = stack_u8.reshape(-1)
    obs[STACK_PIXELS:] = np.asarray(prev_actions, dtype=np.uint8)
    return obs
