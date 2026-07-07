"""
Evaluate a trained conv-stem model IN-GAME (frags over held-out seeds).

Same scenario / held-out seeds (10000+) / vision-only obs as the oracle, but driven
by the MODEL. Works on both checkpoint kinds (both load into ConvStemPolicy):
  - an SFT dir (train_sft `best/`, with model.pt) -> load_sft_into_policy; and
  - a PPO snapshot (`policy_best.pt`) -> a full policy state_dict, loaded directly.
The encoder architecture always comes from --base-model (models/doom-cnn-4L).

Usage:
  python cnn/scripts/eval_model.py --ckpt output/cnn-sft/best --episodes 100
  python cnn/scripts/eval_model.py --ckpt output/cnn-ppo/policy_best.pt --workers 10
"""

import argparse
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch

HERE = os.path.dirname(os.path.abspath(__file__))   # cnn/scripts
CNN = os.path.dirname(HERE)                          # cnn
sys.path.insert(0, CNN)
sys.path.insert(0, HERE)

from config import SEED_TEST
from ppo_core import (
    DefendCenterConvStemEnv, ConvStemPolicy, load_sft_into_policy,
    play_episodes, summarize, pick_device,
)


def _is_policy_checkpoint(ckpt):
    return os.path.isfile(ckpt) and ckpt.endswith(".pt")


def build_policy(ckpt, base_model, device, verbose=True):
    policy = ConvStemPolicy(base_model, unfreeze_blocks=0).to(device)
    if _is_policy_checkpoint(ckpt):
        sd = torch.load(ckpt, map_location=device, weights_only=True)
        policy.load_state_dict(sd)
    else:
        load_sft_into_policy(policy, ckpt, device, verbose=verbose)
    policy.eval()
    return policy


def _worker(payload):
    ckpt, base_model, seeds, mode, device_str, sample_seed = payload
    device = torch.device(device_str)
    policy = build_policy(ckpt, base_model, device, verbose=False)
    env = DefendCenterConvStemEnv()
    try:
        return play_episodes(policy, env, device, seeds, mode, sample_seed=sample_seed)
    finally:
        env.close()


def evaluate(ckpt, base_model, seeds, mode, device_str, sample_seed, workers):
    if workers <= 1:
        device = torch.device(device_str)
        policy = build_policy(ckpt, base_model, device)
        env = DefendCenterConvStemEnv()
        try:
            parts = [play_episodes(policy, env, device, seeds, mode, sample_seed=sample_seed)]
        finally:
            env.close()
        return summarize(parts)

    n = min(workers, len(seeds))
    chunk = (len(seeds) + n - 1) // n
    chunks = [seeds[i:i + chunk] for i in range(0, len(seeds), chunk)]
    payloads = [(ckpt, base_model, c, mode, device_str, sample_seed) for c in chunks]
    ctx = mp.get_context("spawn")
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
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="output/cnn-sft/best",
                    help="SFT dir (best/) or a PPO policy .pt file.")
    ap.add_argument("--base-model", default="models/doom-cnn-4L",
                    help="Encoder dir (config) to build the policy from.")
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--seed-base", type=int, default=SEED_TEST,
                    help="Held-out TEST seeds (default 10000; disjoint from train/selection).")
    ap.add_argument("--mode", default="both", choices=["argmax", "sampled", "both"])
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    ap.add_argument("--seed", type=int, default=42)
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
    print(f"  python cnn/scripts/eval_oracle.py --episodes {args.episodes} "
          f"--seed-base {args.seed_base} --forward-prob 0.4")


if __name__ == "__main__":
    main()
