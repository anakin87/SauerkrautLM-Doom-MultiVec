"""
Select the best conv-stem PPO snapshot offline (vision-only).

Reads manifest.json (written by train_ppo.py), evaluates each snapshot on a fresh
selection seed set (default 50000 — disjoint from training and from the held-out TEST
seed 10000), ranks them, and **copies the winner to <output-dir>/policy_best.pt**.
Selection is on argmax (the deterministic deployment policy) so the ranking is
worker-count-invariant. The reported number is a deliberately-biased selection
estimate; the honest figure is the TEST-seed number from eval_model.py on the winner.

Usage:
  python cnn_no_fwd/scripts/select_ppo_snapshots.py --output-dir output/cnn-ppo
  python cnn_no_fwd/scripts/select_ppo_snapshots.py --output-dir ... --iters 20-60 --workers 6
"""

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import torch

HERE = os.path.dirname(os.path.abspath(__file__))   # cnn_no_fwd/scripts
CNN = os.path.dirname(HERE)                          # cnn_no_fwd
sys.path.insert(0, CNN)
sys.path.insert(0, HERE)

from config import SEED_SELECTION
from ppo_core import DefendCenterConvStemEnv, ConvStemPolicy, play_episodes, summarize, pick_device


def parse_iters(spec):
    if not spec:
        return None
    out, seen = [], set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            rng = range(int(a), int(b) + 1)
        else:
            rng = [int(part)]
        for v in rng:
            if v not in seen:
                out.append(v); seen.add(v)
    return out


def eval_snapshots(base_model, unfreeze_blocks, train_stem, output_dir, snaps, seeds,
                   mode, device_str, sample_seed, progress=False):
    device = torch.device(device_str)
    policy = ConvStemPolicy(base_model, unfreeze_blocks=unfreeze_blocks,
                            train_stem=train_stem).to(device)
    env = DefendCenterConvStemEnv()
    out = []
    try:
        for s in snaps:
            snap_path = os.path.join(output_dir, s["path"])
            if not os.path.isfile(snap_path):
                continue
            sd = torch.load(snap_path, map_location=device, weights_only=True)
            policy.load_state_dict(sd)
            policy.eval()
            m = summarize([play_episodes(policy, env, device, seeds, mode,
                                         sample_seed=sample_seed)])
            out.append((s["iter"], s["path"], m))
            if progress:
                print(f"  iter {s['iter']:4d}  frags={m['mean']:5.2f} ± {m['std']:.2f}  "
                      f"[{m['min']:.0f}, {m['max']:.0f}]  shoot={m['p_shoot']:.2f}",
                      flush=True)
    finally:
        env.close()
    return out


def _worker(payload):
    (base_model, unfreeze_blocks, train_stem, output_dir, snaps, seeds, mode,
     device_str, sample_seed) = payload
    return eval_snapshots(base_model, unfreeze_blocks, train_stem, output_dir, snaps,
                          seeds, mode, device_str, sample_seed, progress=False)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed-base", type=int, default=SEED_SELECTION)
    p.add_argument("--iters", default=None,
                   help="Iterations/ranges to evaluate, e.g. '20-60,80'. Default: all.")
    p.add_argument("--mode", default="argmax", choices=["argmax", "sampled"])
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--save-best", action="store_true", default=True)
    p.add_argument("--no-save-best", dest="save_best", action="store_false")
    p.add_argument("--report", default=None)
    args = p.parse_args()

    manifest_path = os.path.join(args.output_dir, "manifest.json")
    if not os.path.isfile(manifest_path):
        sys.exit(f"ERROR: no manifest.json at {manifest_path}")
    with open(manifest_path) as f:
        manifest = json.load(f)
    base_model = manifest["base_model"]
    unfreeze_blocks = manifest.get("unfreeze_blocks", 0)
    train_stem = manifest.get("train_stem", False)
    print(f"Loaded manifest: {len(manifest['snapshots'])} snapshots  "
          f"(base_model={base_model}, unfreeze_blocks={unfreeze_blocks}, "
          f"train_stem={train_stem})")

    by_iter = {s["iter"]: s for s in manifest["snapshots"]}
    order = parse_iters(args.iters)
    if order is not None:
        snapshots = [by_iter[i] for i in order if i in by_iter]
    else:
        snapshots = sorted(manifest["snapshots"], key=lambda s: s["iter"])
    if not snapshots:
        sys.exit("ERROR: no snapshots selected.")

    device = pick_device(args.device, parallel=args.workers > 1)
    seeds = [args.seed_base + i for i in range(args.episodes)]
    print(f"\n=== Re-evaluating {len(snapshots)} snapshots "
          f"({args.episodes} eps, seed_base={args.seed_base}, mode={args.mode}, "
          f"device={device.type}, workers={args.workers}) ===")

    t0 = time.time()
    if args.workers <= 1:
        flat = eval_snapshots(base_model, unfreeze_blocks, train_stem, args.output_dir,
                              snapshots, seeds, args.mode, device.type, args.seed_base,
                              progress=True)
    else:
        n = min(args.workers, len(snapshots))
        chunks = [snapshots[i::n] for i in range(n)]
        payloads = [(base_model, unfreeze_blocks, train_stem, args.output_dir, c, seeds,
                     args.mode, device.type, args.seed_base) for c in chunks]
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=len(chunks), mp_context=ctx) as ex:
            flat = [r for part in ex.map(_worker, payloads) for r in part]

    results = [{"iter": it, "path": path, "score": m["mean"], "std": m["std"],
                "min": m["min"], "max": m["max"], "metrics": m}
               for (it, path, m) in flat]
    if not results:
        sys.exit("ERROR: no snapshots evaluated.")
    results.sort(key=lambda r: r["score"], reverse=True)

    print(f"\n=== Ranked (best first, {time.time() - t0:.0f}s) ===")
    for r in results:
        print(f"  iter {r['iter']:4d}  frags={r['score']:5.2f} ± {r['std']:.2f}  "
              f"[{r['min']:.0f}, {r['max']:.0f}]")

    winner = results[0]
    print(f"\nWinner: iter {winner['iter']}  frags={winner['score']:.2f} ± {winner['std']:.2f}")
    print(f"  NB: biased selection score. Report the TEST number:")
    print(f"  python cnn_no_fwd/scripts/eval_model.py --ckpt {args.output_dir}/policy_best.pt --episodes 100")

    if args.save_best:
        best_path = os.path.join(args.output_dir, "policy_best.pt")
        sd = torch.load(os.path.join(args.output_dir, winner["path"]),
                        map_location="cpu", weights_only=True)
        torch.save(sd, best_path)
        print(f"\nSaved winning snapshot -> {best_path}")

    report_path = args.report or os.path.join(
        args.output_dir, f"rerank_seed{args.seed_base}_{args.mode}.json")
    with open(report_path, "w") as f:
        json.dump({"manifest": manifest, "episodes": args.episodes,
                   "seed_base": args.seed_base, "mode": args.mode,
                   "winner_iter": winner["iter"], "results": results}, f, indent=2)
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
