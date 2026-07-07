"""
Generate a conv-stem DOOM dataset from the scripted oracle (no human play).

Holds the scripted teacher itself (`oracle_action`) — the privileged, labels-buffer
policy that only the demonstrator is allowed — kept here, out of the cheat-free
`game.py`. Records the raw downsampled RGB frame (RES_H x RES_W x 3 uint8) so the
learned conv stem can see color + salience + motion. Per recorded step it also stores
turn/shoot/forward (SFT labels), ep (frame-stack boundaries), and prev0/prev1 (the
last two actions, or START at episode-start gaps — the prev-action inputs).

Storage (memory-safe streaming — frames never all held in RAM, so 100K+ is fine):
  <output>/frames.u8    raw uint8, N * RES_H*RES_W*3 bytes, C-order, in record order
  <output>/labels.npz   turn, shoot, forward, prev0, prev1, ep  (int arrays, len N)
  <output>/record_meta.json  provenance + frag/survival metrics + shapes

`oracle_action` is imported by scripts/eval_oracle.py to measure the oracle ceiling.

Usage:
  python cnn/scripts/record_oracle.py --episodes 400 --output data/cnn-oracle
"""

import argparse
import json
import os
import sys
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))   # cnn/scripts
CNN = os.path.dirname(HERE)                          # cnn
sys.path.insert(0, CNN)
sys.path.insert(0, HERE)

import vizdoom
from config import (
    RES_H, RES_W, N_PREV, START_ACTION, FRAME_SKIP, TICS_PER_SECOND, combine_action,
)
from game import setup_game, screen_to_frame


# Screen geometry (RES_640X480). The pistol fires straight ahead, so the crosshair
# is the screen's horizontal center.
SCREEN_W = 640
CENTER_X = SCREEN_W / 2
# Labels that are NOT enemies: the agent's own body/viewmodel and hit effects.
NON_ENEMY = {'DoomPlayer', 'BulletPuff', 'Blood', 'Puff'}


def oracle_action(labels, aim_margin=6, target='closest', scan_dir=2, forward=0):
    """Scripted defend_the_center policy from the labels buffer (privileged teacher).

    Returns (turn, shoot, forward, buttons) where turn 0/1/2 = left/none/right,
    shoot 0/1, forward 0/1 (passed through from the caller), and buttons =
    [ATTACK, MOVE_FORWARD, TURN_LEFT, TURN_RIGHT] for make_action.

    Strategy: pick a target, fire when the crosshair is within its body (+margin),
    else turn toward it; if no enemy is visible, sweep in `scan_dir` (0=left, 2=right).
      target='closest' (default): largest on-screen enemy = nearest / most imminent
        threat (more kills, lower variance than 'center').
    The caller alternates `scan_dir` per episode so the turn labels aren't skewed.
    """
    fwd_btn = bool(forward)
    enemies = [l for l in labels if l.object_name not in NON_ENEMY]
    if not enemies:
        return scan_dir, 0, forward, [False, fwd_btn, scan_dir == 0, scan_dir == 2]

    def cx(l):
        return l.x + l.width / 2.0
    if target == 'center':
        target_l = min(enemies, key=lambda l: abs(cx(l) - CENTER_X))
    else:  # 'closest' = largest screen area
        target_l = max(enemies, key=lambda l: l.width * l.height)

    def overlaps(l):
        return (l.x - aim_margin) <= CENTER_X <= (l.x + l.width + aim_margin)
    shoot = 1 if any(overlaps(l) for l in enemies) else 0
    if overlaps(target_l):
        turn = 1
    elif cx(target_l) < CENTER_X:
        turn = 0
    else:
        turn = 2
    return turn, shoot, forward, [bool(shoot), fwd_btn, turn == 0, turn == 2]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario', default='defend_the_center')
    ap.add_argument('--episodes', type=int, default=400)
    ap.add_argument('--max-frames', type=int, default=0,
                    help='stop after this many frames (0 = no cap, use --episodes)')
    ap.add_argument('--output', default='data/cnn-oracle')
    ap.add_argument('--frame-skip', type=int, default=FRAME_SKIP)
    ap.add_argument('--skill', type=int, default=None, choices=[1, 2, 3, 4, 5])
    ap.add_argument('--seed-base', type=int, default=0,
                    help='episode e uses seed base+e; keep well below 10000 (eval).')
    ap.add_argument('--aim-margin', type=int, default=6)
    ap.add_argument('--target', default='closest', choices=['closest', 'center'])
    ap.add_argument('--forward-prob', type=float, default=0.4,
                    help='per-step P(MOVE_FORWARD). 0.4 improves oracle frags and gives '
                         'a high-entropy forward prior for PPO (see ../experiments.md).')
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    frames_path = os.path.join(args.output, 'frames.u8')
    frames_file = open(frames_path, 'wb')

    game = setup_game(args.scenario, skill=args.skill)
    fwd_rng = np.random.default_rng(args.seed_base)

    all_turn, all_shoot, all_forward = [], [], []
    all_prev0, all_prev1, all_ep = [], [], []
    ep_kills, ep_frames, ep_survival_tics, ep_dead = [], [], [], []
    n = 0

    print(f"Recording {args.scenario} with the oracle (headless, RGB {RES_H}x{RES_W})...")
    for ep in range(args.episodes):
        game.set_seed(args.seed_base + ep)
        game.new_episode()
        scan_dir = 2 if ep % 2 == 0 else 0   # even=right, odd=left (de-bias turn labels)
        act_hist = deque(maxlen=N_PREV)
        ep_start = n
        reached_cap = False
        while not game.is_episode_finished():
            state = game.get_state()
            if state is None:
                break
            if game.get_game_variable(vizdoom.GameVariable.AMMO2) <= 0:
                break  # stop recording at ammo-out; still played out below
            screen, labels = state.screen_buffer, state.labels

            fwd = int(fwd_rng.random() < args.forward_prob)
            turn, shoot, forward, buttons = oracle_action(
                labels, args.aim_margin, args.target, scan_dir, forward=fwd)

            # prev actions from history BEFORE pushing the current action:
            # prev1 = a_{t-1} (newest), prev0 = a_{t-2} (older); START if absent.
            prev1 = act_hist[-1] if len(act_hist) >= 1 else START_ACTION
            prev0 = act_hist[-2] if len(act_hist) >= 2 else START_ACTION

            frame = screen_to_frame(screen)
            frames_file.write(frame.tobytes())
            all_turn.append(turn); all_shoot.append(shoot); all_forward.append(forward)
            all_prev0.append(prev0); all_prev1.append(prev1); all_ep.append(ep)
            n += 1

            act_hist.append(combine_action(turn, shoot, forward))
            game.make_action(buttons, args.frame_skip)
            if args.max_frames and n >= args.max_frames:
                reached_cap = True
                break

        while not game.is_episode_finished():   # play out (unrecorded) for true survival
            st = game.get_state()
            if st is None:
                break
            fwd = int(fwd_rng.random() < args.forward_prob)
            _, _, _, buttons = oracle_action(
                st.labels, args.aim_margin, args.target, scan_dir, forward=fwd)
            game.make_action(buttons, args.frame_skip)

        try:
            kills = game.get_game_variable(vizdoom.GameVariable.KILLCOUNT)
        except Exception:
            kills = float('nan')
        dead = bool(game.is_player_dead())
        try:
            survival_tics = int(game.get_episode_time())
        except Exception:
            survival_tics = (n - ep_start) * args.frame_skip
        ep_kills.append(kills); ep_frames.append(n - ep_start)
        ep_survival_tics.append(survival_tics); ep_dead.append(dead)
        print(f"  ep {ep+1}/{args.episodes}: kills={kills:.0f}  "
              f"survived={survival_tics / TICS_PER_SECOND:4.1f}s  "
              f"{'died' if dead else 'timeout'}  total_frames={n:,}")
        if reached_cap:
            break

    game.close()
    frames_file.close()

    print(f"\nRecorded {n:,} frames over {len(ep_kills)} episodes")
    if n == 0:
        print("No frames; nothing saved.")
        os.remove(frames_path)
        return

    turn_arr = np.array(all_turn, dtype=np.int64)
    shoot_arr = np.array(all_shoot, dtype=np.int64)
    fwd_arr = np.array(all_forward, dtype=np.int64)
    np.savez(
        os.path.join(args.output, 'labels.npz'),
        turn=turn_arr, shoot=shoot_arr, forward=fwd_arr,
        prev0=np.array(all_prev0, dtype=np.int64),
        prev1=np.array(all_prev1, dtype=np.int64),
        ep=np.array(all_ep, dtype=np.int64),
    )

    kk = np.array(ep_kills, dtype=float)
    surv_s = np.array(ep_survival_tics, dtype=float) / TICS_PER_SECOND
    dead_arr = np.array(ep_dead, dtype=bool)
    tc = np.bincount(turn_arr, minlength=3)
    print(f"\noracle frags/episode:  mean={np.nanmean(kk):.2f}  median={np.nanmedian(kk):.1f}  "
          f"std={np.nanstd(kk):.2f}  min={np.nanmin(kk):.0f}  max={np.nanmax(kk):.0f}")
    print(f"survival/episode:      mean={surv_s.mean():.1f}s  died "
          f"{int(dead_arr.sum())}/{len(dead_arr)}")
    print("Per-axis label distribution:")
    print(f"  turn  L/none/R = {tc[0]/n:.3f}/{tc[1]/n:.3f}/{tc[2]/n:.3f}")
    print(f"  shoot no/yes   = {1-shoot_arr.mean():.3f}/{shoot_arr.mean():.3f}")
    print(f"  fwd   no/yes   = {1-fwd_arr.mean():.3f}/{fwd_arr.mean():.3f}")

    meta = {
        'config': {
            'scenario': args.scenario, 'skill': args.skill,
            'frame_skip': args.frame_skip, 'forward_prob': args.forward_prob,
            'target': args.target, 'aim_margin': args.aim_margin,
            'seed_base': args.seed_base, 'episodes_requested': args.episodes,
            'max_frames': args.max_frames, 'screen_resolution': 'RES_640X480',
            'frame_resolution': [RES_H, RES_W],
            'observation': 'vision-only RGB frames (no entities, no depth)',
            'recording_cutoff': 'out-of-ammo (post-ammo tail played out but not recorded)',
        },
        'dataset': {
            'total_frames': n, 'episodes': len(ep_kills),
            'frames_file': 'frames.u8', 'frame_dtype': 'uint8',
            'frame_shape': [RES_H, RES_W, 3], 'frame_bytes': RES_H * RES_W * 3,
            'labels_file': 'labels.npz',
            'label_columns': ['turn', 'shoot', 'forward', 'prev0', 'prev1', 'ep'],
        },
        'frags': {
            'mean': float(np.nanmean(kk)), 'median': float(np.nanmedian(kk)),
            'std': float(np.nanstd(kk)), 'min': float(np.nanmin(kk)),
            'max': float(np.nanmax(kk)),
        },
        'survival_seconds': {'mean': float(surv_s.mean()), 'median': float(np.median(surv_s))},
        'outcome': {'deaths': int(dead_arr.sum()), 'death_rate': float(dead_arr.mean())},
        'label_distribution': {
            'turn_L': tc[0] / n, 'turn_N': tc[1] / n, 'turn_R': tc[2] / n,
            'shoot_yes': float(shoot_arr.mean()), 'fwd_yes': float(fwd_arr.mean()),
        },
    }
    with open(os.path.join(args.output, 'record_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"\nSaved {n:,} frames to {frames_path} ({os.path.getsize(frames_path)/1e6:.0f} MB)")
    print(f"Saved labels + metadata to {args.output}")


if __name__ == '__main__':
    main()
