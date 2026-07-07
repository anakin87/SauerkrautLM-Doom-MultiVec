"""
Evaluate the scripted oracle's frags on held-out seeds — the demonstrator ceiling.

Runs the same oracle used by record_oracle.py (privileged labels-buffer aiming) on
the held-out TEST seeds (10000+), reporting frags/episode — the ceiling eval_model.py
compares the model against (same seeds, scenario, frame_skip, forward_prob). No model,
no frames stored.

Imports `oracle_action` from record_oracle (the single home of the scripted teacher)
and `setup_game` from game.

Usage:
  python cnn/scripts/eval_oracle.py --episodes 100 --seed-base 10000 --forward-prob 0.4
"""

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))   # cnn/scripts
CNN = os.path.dirname(HERE)                          # cnn
sys.path.insert(0, CNN)
sys.path.insert(0, HERE)

import vizdoom
from config import FRAME_SKIP, TICS_PER_SECOND
from game import setup_game
from record_oracle import oracle_action


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario', default='defend_the_center')
    ap.add_argument('--episodes', type=int, default=100)
    ap.add_argument('--seed-base', type=int, default=10000,
                    help='held-out TEST seeds (disjoint from training seed_base 0..).')
    ap.add_argument('--frame-skip', type=int, default=FRAME_SKIP)
    ap.add_argument('--skill', type=int, default=None, choices=[1, 2, 3, 4, 5])
    ap.add_argument('--aim-margin', type=int, default=6)
    ap.add_argument('--target', default='closest', choices=['closest', 'center'])
    ap.add_argument('--forward-prob', type=float, default=0.4)
    args = ap.parse_args()

    game = setup_game(args.scenario, skill=args.skill)
    fwd_rng = np.random.default_rng(args.seed_base)
    kills, surv, deaths = [], [], 0

    for ep in range(args.episodes):
        game.set_seed(args.seed_base + ep)
        game.new_episode()
        scan_dir = 2 if ep % 2 == 0 else 0
        while not game.is_episode_finished():
            st = game.get_state()
            if st is None:
                break
            fwd = int(fwd_rng.random() < args.forward_prob)
            _, _, _, buttons = oracle_action(
                st.labels, args.aim_margin, args.target, scan_dir, forward=fwd)
            game.make_action(buttons, args.frame_skip)
        try:
            k = game.get_game_variable(vizdoom.GameVariable.KILLCOUNT)
        except Exception:
            k = float('nan')
        kills.append(k)
        try:
            surv.append(int(game.get_episode_time()) / TICS_PER_SECOND)
        except Exception:
            surv.append(0.0)
        if game.is_player_dead():
            deaths += 1
    game.close()

    kk = np.array(kills, dtype=float)
    sv = np.array(surv, dtype=float)
    print(f"\nOracle on {args.scenario}: {args.episodes} eps, seeds "
          f"{args.seed_base}..{args.seed_base + args.episodes - 1}, "
          f"forward_prob={args.forward_prob}")
    print(f"  frags mean={np.nanmean(kk):.2f}  std={np.nanstd(kk):.2f}  "
          f"min={np.nanmin(kk):.0f}  max={np.nanmax(kk):.0f}  median={np.nanmedian(kk):.1f}")
    print(f"  survival mean={sv.mean():.1f}s  died {deaths}/{args.episodes}")


if __name__ == '__main__':
    main()
