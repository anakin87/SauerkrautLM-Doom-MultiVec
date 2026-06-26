"""
Evaluate the scripted oracle's gameplay quality (frags) on a held-out seed set.

Labels-only: runs `record_oracle.oracle_action` directly against VizDoom and
counts kills per episode. No ASCII conversion, no model — this measures the
demonstrator itself, not a trained policy. Use it to confirm the oracle's
settings (closest target, aim-margin 6, shoot-while-turning) and to sanity-check
before recording a dataset.

It imports the actual oracle from `record_oracle.py` so the eval can never drift
from what the recorder emits.

Seeds default to 10000+, disjoint from `record_oracle.py`'s recording seeds (0+),
so the eval set never overlaps recorded training data.

Usage:
  python scripts/eval_oracle.py
  python scripts/eval_oracle.py --episodes 100 --seed-base 10000
  python scripts/eval_oracle.py --target center --aim-margin 16   # compare a variant
"""

import argparse
import os
import sys

import numpy as np
import vizdoom

sys.path.insert(0, os.path.dirname(__file__))

from record_oracle import setup_game, oracle_action


def score(game, target, aim_margin, frame_skip, seeds, forward_prob=0.0):
    """Run the oracle over `seeds` and return a per-episode kill-count array."""
    fwd_rng = np.random.default_rng(seeds[0] if seeds else 0)
    kills = []
    for s in seeds:
        game.set_seed(s)
        game.new_episode()
        # Alternate the search-sweep direction per episode (same de-bias rule as
        # record_oracle); irrelevant to frags but keeps behavior identical.
        scan_dir = 2 if s % 2 == 0 else 0
        while not game.is_episode_finished():
            st = game.get_state()
            if st is None:
                break
            fwd = int(fwd_rng.random() < forward_prob)
            _, _, _, buttons = oracle_action(st.labels, aim_margin, target, scan_dir,
                                             forward=fwd)
            game.make_action(buttons, frame_skip)
        kills.append(game.get_game_variable(vizdoom.GameVariable.KILLCOUNT))
    return np.array(kills, dtype=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario', default='defend_the_center')
    ap.add_argument('--episodes', type=int, default=100)
    ap.add_argument('--seed-base', type=int, default=10000,
                    help='Eval seeds are seed_base..seed_base+episodes-1. Default '
                         '10000 keeps them disjoint from record_oracle (0+).')
    ap.add_argument('--frame-skip', type=int, default=4)
    ap.add_argument('--target', default='closest', choices=['closest', 'center'],
                    help='Which enemy to engage (matches record_oracle).')
    ap.add_argument('--aim-margin', type=int, default=6,
                    help='Extra px around the enemy body that still counts as on-target.')
    ap.add_argument('--forward-prob', type=float, default=0.0,
                    help='Per-step probability of pressing MOVE_FORWARD (0 = never, '
                         'the centre-locked default). Matches record_oracle.')
    args = ap.parse_args()

    seeds = [args.seed_base + i for i in range(args.episodes)]
    print(f"Evaluating oracle on {args.scenario}: {args.episodes} eps, "
          f"seeds {seeds[0]}..{seeds[-1]} (held-out), "
          f"target={args.target}, aim_margin={args.aim_margin}, "
          f"forward_prob={args.forward_prob}")

    game = setup_game(args.scenario)
    k = score(game, args.target, args.aim_margin, args.frame_skip, seeds,
              forward_prob=args.forward_prob)
    game.close()

    print(f"\nfrags/episode over {len(k)} eps:")
    print(f"  mean   = {k.mean():.2f}")
    print(f"  std    = {k.std():.2f}")
    print(f"  min    = {k.min():.0f}")
    print(f"  max    = {k.max():.0f}")
    print(f"  median = {np.median(k):.1f}")


if __name__ == '__main__':
    main()
