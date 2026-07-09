# cnn_no_fwd/ — the learned conv-stem front-end (no-forward variant)

A self-contained reimplementation of the DOOM `defend_the_center` pipeline that
replaces the ASCII/tokenizer front-end with a small **learned convolutional stem**
("the eye") in front of ModernBERT. Design rationale: [`../future2.md`](../future2.md).

**This is the no-forward variant of `../cnn/`.** The champion oracle already never
moved forward, so here the action space **drops forward entirely**: it is
`MultiDiscrete([3, 2])` = turn(L/none/R) × shoot(no/yes), with no forward head, no
forward label, and no `MOVE_FORWARD` button. Everything else is identical to `cnn/`.

**The model brain is unchanged in kind** — a ModernBERT encoder + attention pool +
two MultiDiscrete heads. Only how each of the 1000 grid cells' 128 numbers are
produced changed: instead of hashing brightness ASCII, a conv stem turns a stack of
raw RGB frames into the sequence, fed via `inputs_embeds`. This recovers three things
the ASCII path threw away — **color** (identity), **distant-enemy salience**, and
**motion** — with no extra tokens, so brain compute and latency are unchanged.

This folder is the **final version, no ablation ladder**:

- Input: **3 RGB frames** (previous 2 + current) stacked to **9 channels** @ **160×100**.
- Stem: two stride-2 3×3 convs → **40×25 = 1000 tokens × 128** (≈43K params).
- Brain: **4-layer** ModernBERT, hidden 128, 4 heads, intermediate 512 (≈1.05M).
  Global attention on layers 0 and 3 (`global_attn_every_n_layers=3`) — last layer
  global for the pool.
- **Prev-action cue:** the **last 2 actions** (one per inter-frame transition), each
  embedded and broadcast-added to every cell, so the model can discount **ego-motion**
  — the *pan* from turning (with forward dropped, panning is the only ego-motion; the
  cue lets the model subtract the turn-induced sweep instead of mistaking it for enemy
  movement).
- No cheats: rendered RGB screen only. No depth, no entity/labels overlay.
- Total ≈ **1.10M params** ("around 1.3M").

## Layout

**Library modules** (`cnn_no_fwd/`, import-only — no `main`):

| module | holds | why shared |
|---|---|---|
| `config.py` | geometry contract + numpy helpers (`pack_obs`, `stack_channels`) + seeds | everyone; kept **torch-free** so dataloader workers / the recorder don't import torch |
| `game.py` | `setup_game` + `screen_to_frame` (VizDoom I/O) | the **honest, cheat-free** interface both train and serve share |
| `model.py` | `ConvStem` + trunk + `DoomConvStemClassifier` | the shared architecture (`ConvStem` defined once) |
| `ppo_core.py` | `ConvStemPolicy` + `load_sft` + env + eval loop | the PPO/serving runtime, used by 3 scripts + rollout subprocesses |

**Entrypoints** (`cnn_no_fwd/scripts/`, each has a `main`; none imports another script):

| script | role |
|---|---|
| `create_model.py` | build + save the fresh 4-layer encoder → `models/doom-cnn-4L` |
| `record_simple_oracle.py` | scripted **teacher** (`oracle_action`, privileged) + generate data (`--save-to-dataset` pushes to the HuggingFace Hub) |
| `train_sft.py` | frame-stacking `Dataset` + behavior-clone the oracle (trains the stem too) |
| `train_ppo.py` | PPO refinement (two-LR AdamW, freeze-1 default, `--train-stem` A/B) |
| `eval_model.py` | in-game frags on held-out TEST seeds (SFT dir or PPO `.pt`) |
| `select_ppo_snapshots.py` | offline snapshot selection on a disjoint seed → `policy_best.pt` |

The privileged labels-buffer logic (`oracle_action`) lives only in
`record_simple_oracle.py`, keeping `game.py` cheat-free. The pipeline imports
**nothing** from `src/doom_multivec`.

## Data layout (`record_simple_oracle.py` output)

- `frames.u8` — raw uint8, `N × 100×160×3` bytes, C-order, in record order (memmapped
  at train time, so 100K+ frames never sit in RAM at once).
- `labels.npz` — `turn, shoot, prev0, prev1, ep` int arrays (length N). No `forward`.
- `record_meta.json` — provenance + oracle frag/survival metrics.

## End-to-end

```bash
# 1. Create the fresh 4-layer encoder (prints the param budget)
python cnn_no_fwd/scripts/create_model.py --output models/doom-cnn-4L

# 2. Generate oracle demonstrations (data is cheap — go big)
python cnn_no_fwd/scripts/record_simple_oracle.py --episodes 400 --output data/cnn-oracle

# 3. SFT (behavior-clone the oracle; trains the stem too)
python cnn_no_fwd/scripts/train_sft.py --data data/cnn-oracle --base-model models/doom-cnn-4L \
    --bf16 --output output/cnn-sft

# 4. PPO refine (freeze-1 default; stem frozen — add --train-stem for the A/B)
python cnn_no_fwd/scripts/train_ppo.py --base-model models/doom-cnn-4L \
    --sft-checkpoint output/cnn-sft/best --output output/cnn-ppo

# 5. Pick the best PPO snapshot offline (selection seed 50000)
python cnn_no_fwd/scripts/select_ppo_snapshots.py --output-dir output/cnn-ppo --workers 6

# 6. Report the honest TEST number (seeds 10000+)
python cnn_no_fwd/scripts/eval_model.py  --ckpt output/cnn-ppo/policy_best.pt --episodes 100 --workers 6
```

Seed convention (disjoint pools, from `../notes.md`): train `0+`, PPO rollouts `42`,
in-loop eval `30000`, snapshot selection `50000`, held-out TEST `10000`.

## Sharing the dataset (HuggingFace, Path A)

The recorded dataset is pushed **as-is** (raw `frames.u8` + `labels.npz` +
`record_meta.json`, no format conversion, **no dataset card** — public but bare). This
is folded into the recorder under `--save-to-dataset`, so recording + upload is one
command:

```bash
huggingface-cli login                     # a WRITE token (or set HF_TOKEN)
python cnn_no_fwd/scripts/record_simple_oracle.py --episodes 400 --output data/cnn-oracle \
    --save-to-dataset <user>/doom-dtc-oracle-cnn   # add --private to hide it entirely
```

Reload it anywhere by passing the repo id straight to the trainer — `ConvStemFrameDataset`
`snapshot_download`s a bare repo id and memmaps it exactly like a local dir:

```bash
python cnn_no_fwd/scripts/train_sft.py --data <user>/doom-dtc-oracle-cnn \
    --base-model models/doom-cnn-4L --bf16
```

(Heads-up, once: the frames are rendered DOOM screens — fine to share if VizDoom used
freedoom2.wad, a gray area for a proprietary doom2.wad.)
