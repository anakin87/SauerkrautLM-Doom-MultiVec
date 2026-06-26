"""
Evaluate a trained 3-axis model IN-GAME (frags over a held-out seed set).

Counterpart to `eval_oracle.py`: same scenario, same held-out seeds (10000+), same
vision-only observation — but the game is driven by the MODEL, not the scripted
oracle. So the two numbers are directly comparable: oracle frags = demonstrator
ceiling, model frags = how much the policy recovered.

Works on both kinds of checkpoint, because both load into the same policy:
  - an SFT classifier dir (train_classifier_3ax `best/`, with model.pt) — loaded
    via `load_sft_into_policy` (value head unused for eval); and
  - a PPO snapshot (`policy_best.pt` from eval_ppo_snapshots) — a full policy
    state_dict, loaded directly.

Everything game-side (obs production, tokenization, button mapping) lives in the
shared `DefendCenterMultiVec3AxEnv` (ppo_3ax.py), the exact env PPO trains on — so
there is one observation codepath and zero train/eval skew.

Action decoding (MultiDiscrete([3,2,2])) — all three axes the SAME way:
  --mode argmax : turn/shoot/fwd = argmax(logits)        (greedy, deterministic)
  --mode sampled: turn/shoot/fwd ~ Categorical(logits)   (stochastic policy)
  --mode both   : run both, print both (default)

Parallelism: with --workers>1 the seeds are split into chunks, one subprocess each
with its own env + policy (spawn). Worker-count-invariant: every episode reseeds
torch as `--seed + episode_seed`, so sampled actions are reproducible and
independent of the chunking. Workers default to CPU. NB: device changes the numbers
(MPS vs CPU float + RNG differ), so pin the device for a comparable score.

Usage:
  python scripts/eval_model.py --ckpt output/3ax-vision-bs128-40ep/best --episodes 100
  python scripts/eval_model.py --ckpt output/ppo-3ax-vision/policy_best.pt --workers 10
"""

import argparse
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ppo_3ax import (
    SEED_TEST, DefendCenterMultiVec3AxEnv, MultiDiscrete3AxPolicy,
    load_sft_into_policy, play_episodes, summarize, pick_device,
)


def _is_policy_checkpoint(ckpt):
    """A bare *.pt file is a PPO policy state_dict; a directory is an SFT
    classifier checkpoint (encoder dir + model.pt)."""
    return os.path.isfile(ckpt) and ckpt.endswith(".pt")


def build_policy(ckpt, base_model, device, verbose=True):
    """Load either an SFT classifier dir or a PPO policy .pt into a policy."""
    if _is_policy_checkpoint(ckpt):
        policy = MultiDiscrete3AxPolicy(base_model, unfreeze_blocks=0).to(device)
        sd = torch.load(ckpt, map_location=device, weights_only=True)
        policy.load_state_dict(sd)
    else:
        # SFT classifier dir: build encoder from it, overlay the trained weights.
        policy = MultiDiscrete3AxPolicy(ckpt, unfreeze_blocks=0).to(device)
        load_sft_into_policy(policy, ckpt, device, verbose=verbose)
    policy.eval()
    return policy


def _tokenizer_source(ckpt, base_model):
    """The env needs a dir with a tokenizer. An SFT dir has one; a bare policy .pt
    does not, so fall back to the base encoder dir."""
    return base_model if _is_policy_checkpoint(ckpt) else ckpt


def _worker(payload):
    ckpt, base_model, seeds, mode, device_str, sample_seed = payload
    device = torch.device(device_str)
    policy = build_policy(ckpt, base_model, device, verbose=False)
    env = DefendCenterMultiVec3AxEnv(model_path=_tokenizer_source(ckpt, base_model))
    try:
        return play_episodes(policy, env, device, seeds, mode, sample_seed=sample_seed)
    finally:
        env.close()


def evaluate(ckpt, base_model, seeds, mode, device_str, sample_seed, workers):
    if workers <= 1:
        device = torch.device(device_str)
        policy = build_policy(ckpt, base_model, device)
        env = DefendCenterMultiVec3AxEnv(model_path=_tokenizer_source(ckpt, base_model))
        try:
            parts = [play_episodes(policy, env, device, seeds, mode, sample_seed=sample_seed)]
        finally:
            env.close()
        return summarize(parts)

    n = min(workers, len(seeds))
    chunk = (len(seeds) + n - 1) // n
    chunks = [seeds[i:i + chunk] for i in range(0, len(seeds), chunk)]
    payloads = [(ckpt, base_model, c, mode, device_str, sample_seed) for c in chunks]
    ctx = mp.get_context("spawn")  # fork is unsafe with torch/MPS; spawn works everywhere
    with ProcessPoolExecutor(max_workers=len(chunks), mp_context=ctx) as ex:
        parts = list(ex.map(_worker, payloads))
    return summarize(parts)


def report(mode, m, elapsed):
    print(f"\n[{mode}] frags/episode over {m['n_episodes']} eps  ({elapsed:.1f}s):")
    print(f"  mean={m['mean']:.2f}  std={m['std']:.2f}  min={m['min']:.0f}  "
          f"max={m['max']:.0f}  median={m['median']:.1f}")
    print(f"  survival mean={m['survival_s']:.1f}s  died {m['n_dead']}/{m['n_episodes']} "
          f"({m['death_rate'] * 100:.0f}%)")
    print(f"  policy actions ({m['frames']:,} frames): "
          f"turn L/N/R={m['p_turn'][0]:.3f}/{m['p_turn'][1]:.3f}/{m['p_turn'][2]:.3f}  "
          f"shoot={m['p_shoot']:.3f}  fwd={m['p_fwd']:.3f}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="output/3ax-vision-bs128-40ep/best",
                    help="SFT classifier dir (best/) or a PPO policy .pt file.")
    ap.add_argument("--base-model", default="models/doom-multivec-3ax-5L",
                    help="Encoder dir for a bare policy .pt (tokenizer + config). "
                         "Ignored when --ckpt is an SFT dir.")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed-base", type=int, default=SEED_TEST,
                    help="Held-out TEST seeds seed_base..+episodes-1 (default 10000, "
                         "matches eval_oracle; disjoint from training/selection).")
    ap.add_argument("--mode", default="both", choices=["argmax", "sampled", "both"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    ap.add_argument("--seed", type=int, default=42,
                    help="Base RNG seed for sampled mode; episode uses seed+episode_seed.")
    args = ap.parse_args()

    device = pick_device(args.device, parallel=args.workers > 1)
    seeds = [args.seed_base + i for i in range(args.episodes)]
    print(f"Evaluating MODEL {args.ckpt} on defend_the_center: {args.episodes} eps, "
          f"seeds {seeds[0]}..{seeds[-1]} (held-out), device={device.type}, "
          f"workers={args.workers}, mode={args.mode}")

    modes = ["argmax", "sampled"] if args.mode == "both" else [args.mode]
    for mode in modes:
        t0 = time.time()
        m = evaluate(args.ckpt, args.base_model, seeds, mode, device.type,
                     args.seed, args.workers)
        report(mode, m, time.time() - t0)

    print(f"\nOracle ceiling on the same seeds:")
    print(f"  python scripts/eval_oracle.py --episodes {args.episodes} "
          f"--seed-base {args.seed_base} --forward-prob 0.4")


if __name__ == "__main__":
    main()
