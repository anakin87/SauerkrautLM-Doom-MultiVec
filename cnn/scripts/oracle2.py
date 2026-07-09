"""
A better scripted oracle for `defend_the_center` — new teacher, iterated separately.

Does NOT touch the existing oracle (`record_oracle.oracle_action` / `eval_oracle.py`).
Self-contained: holds the new `oracle_action` AND a built-in eval so we can iterate fast
and measure 100 TEST episodes (seeds 10000+) directly against the 20.55 baseline. See
../oracle_experiments.md for the rules and the version log.

Design vs the old oracle (why it plateaus at ~20.55 ≈ 0.79 accuracy):
  - fire only when the crosshair is safely INSIDE the enemy body (old: outer +margin);
  - DECOUPLE aim and fire — turn to acquire, fire only when aligned (turn = none);
  - fire DISCIPLINE — single spaced shots (skip the step after a shot) to dodge the
    pistol's sustained-fire spread. A pixel model can learn this from its prev-actions.
  - NO forward (rule 3): standing and turning is enough for defend_the_center.

Every decision uses only signals a pixel-only model could learn (enemy on screen; "just
fired" via prev-action). Privileged labels give exact screen positions — allowed for the
teacher, but nothing here depends on a labels-only cue with no pixel correlate.

Usage (eval on held-out TEST seeds):
  python cnn/scripts/oracle2.py --episodes 100 --seed-base 10000
  python cnn/scripts/oracle2.py --episodes 100 --edge-frac 0.30 --no-discipline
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


SCREEN_W = 640
CENTER_X = SCREEN_W / 2                       # pistol fires straight ahead = screen center
NON_ENEMY = {'DoomPlayer', 'BulletPuff', 'Blood', 'Puff'}


def _inside(l, edge_frac):
    """True if the crosshair (CENTER_X) is inside l's body shrunk by edge_frac/side."""
    inset = l.width * edge_frac
    return (l.x + inset) <= CENTER_X <= (l.x + l.width - inset)


def oracle_action(labels, target='closest', edge_frac=0.25, discipline=True,
                  opportunistic=False, mode='track', min_width=0, prev_shoot=0,
                  scan_dir=2, exclude_ids=None):
    """New scripted defend_the_center teacher. Returns (turn, shoot, forward, buttons).

    turn 0/1/2 = left/none/right, shoot 0/1, forward always 0.
    buttons = [ATTACK, MOVE_FORWARD, TURN_LEFT, TURN_RIGHT] for make_action.

    mode='track' (original): turn toward the chosen target and fire when aligned. Tends
      to tunnel on the front → gets flanked (death-diag: 86% of killers come from the
      side/back, unseen). Firing is decoupled (opportunistic=False) or mid-turn
      (opportunistic=True).
    mode='sweep': spinning turret — ALWAYS rotate scan_dir, firing on any inner-margin
      overlap. Covers 360° so nothing accumulates behind us, at the cost of firing while
      turning.
    mode='sweephold': rotate scan_dir to patrol, but PAUSE (turn=none) to fire a clean
      shot whenever an enemy is under the crosshair, then resume sweeping. Systematic
      coverage AND accurate shots — the anti-flank fix.
    discipline: never fire two steps in a row (dodge the pistol's sustained-fire spread).
    exclude_ids: object_ids to treat as gone — already-killed enemies whose label
      lingers through the death animation (corpse-filter; forensics: ~1.1 wasted
      bullets/ep fired at dying enemies). Pixel-learnable: the death animation is
      visible on screen.
    """
    enemies = [l for l in labels if l.object_name not in NON_ENEMY
               and (not exclude_ids or l.object_id not in exclude_ids)]

    if mode in ('sweep', 'sweephold'):
        # only fire at targets big enough (close enough) that spread won't miss them;
        # the sweep re-engages small/distant ones when they get closer.
        on = any(_inside(l, edge_frac) and l.width >= min_width for l in enemies)
        shoot = 0 if (discipline and prev_shoot) else int(on)
        if mode == 'sweephold' and on:                       # pause (hold aim) to fire
            return 1, shoot, 0, [bool(shoot), False, False, False]
        return scan_dir, shoot, 0, [bool(shoot), False, scan_dir == 0, scan_dir == 2]

    if not enemies:
        return scan_dir, 0, 0, [False, False, scan_dir == 0, scan_dir == 2]

    def cx(l):
        return l.x + l.width / 2.0
    if target == 'center':
        tgt = min(enemies, key=lambda l: abs(cx(l) - CENTER_X))
    else:  # 'closest' = largest on-screen area = nearest / most imminent
        tgt = max(enemies, key=lambda l: l.width * l.height)

    on_target = _inside(tgt, edge_frac)
    # turn toward the target unless already aligned on it
    turn = 1 if on_target else (0 if cx(tgt) < CENTER_X else 2)

    want_fire = (any(_inside(l, edge_frac) for l in enemies) if opportunistic
                 else (on_target and turn == 1))
    shoot = 0 if (discipline and prev_shoot) else int(want_fire)
    return turn, shoot, 0, [bool(shoot), False, turn == 0, turn == 2]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario', default='defend_the_center')
    ap.add_argument('--episodes', type=int, default=100)
    ap.add_argument('--seed-base', type=int, default=10000,
                    help='held-out TEST seeds (disjoint from training seed_base 0..).')
    ap.add_argument('--frame-skip', type=int, default=FRAME_SKIP)
    ap.add_argument('--skill', type=int, default=None, choices=[1, 2, 3, 4, 5])
    ap.add_argument('--target', default='closest', choices=['closest', 'center'])
    ap.add_argument('--edge-frac', type=float, default=0.25,
                    help='shrink the target body by this fraction each side before firing '
                         '(0 = fire anywhere in the box, 0.5 = only the exact center).')
    ap.add_argument('--no-discipline', dest='discipline', action='store_false',
                    help='disable fire discipline (allow firing every step).')
    ap.add_argument('--opportunistic', action='store_true',
                    help='fire at ANY enemy crossing the crosshair, even mid-turn '
                         '(more shots downrange, clears the arena faster).')
    ap.add_argument('--mode', default='track', choices=['track', 'sweep', 'sweephold'],
                    help='track=lock+track front target (flanked); sweep=spinning turret; '
                         'sweephold=patrol-sweep but pause to fire (anti-flank).')
    ap.add_argument('--min-width', type=float, default=0,
                    help='(sweep modes) only fire at enemies at least this wide in px — '
                         'skip low-%% distant shots; the sweep re-engages them when close.')
    ap.add_argument('--corpse-filter', action='store_true',
                    help='ignore enemies already credited with a kill (their label '
                         'lingers through the death animation) — stop wasting bullets '
                         'on dying targets.')
    ap.add_argument('--corpse-ttl', type=int, default=8,
                    help='corpse-filter expiry in actions (~4 tics each). Death '
                         'animation is ~25 tics ≈ 6 actions; expiry bounds the damage '
                         'of a mis-attributed kill blacklisting a live enemy.')
    args = ap.parse_args()

    game = setup_game(args.scenario, skill=args.skill)
    kills, bullets, hits, surv, deaths = [], [], [], [], 0

    for ep in range(args.episodes):
        game.set_seed(args.seed_base + ep)
        game.new_episode()
        scan_dir = 2 if ep % 2 == 0 else 0
        prev_shoot = 0
        init_ammo = game.get_game_variable(vizdoom.GameVariable.AMMO2)
        last_ammo = init_ammo
        corpse_until = {}           # corpse-filter: object_id -> step it stops mattering
        aim_tid = None              # crosshair target id when we last pressed ATTACK
        prev_kills = 0
        step = 0
        while not game.is_episode_finished():
            st = game.get_state()
            if st is None:
                break
            last_ammo = game.get_game_variable(vizdoom.GameVariable.AMMO2)
            killed_ids = None
            if args.corpse_filter:
                # credit a kill registered during the last window to the enemy we
                # were aiming at → its lingering label is a corpse; blacklist it only
                # for the death-animation TTL (a mis-attribution must not permanently
                # hide a live enemy — that's what sank V27).
                k_now = game.get_game_variable(vizdoom.GameVariable.KILLCOUNT)
                if k_now > prev_kills and aim_tid is not None:
                    corpse_until[aim_tid] = step + args.corpse_ttl
                prev_kills = k_now
                killed_ids = {i for i, exp in corpse_until.items() if step < exp}
            _, shoot, _, buttons = oracle_action(
                st.labels, args.target, args.edge_frac, args.discipline,
                args.opportunistic, args.mode, args.min_width, prev_shoot, scan_dir,
                killed_ids)
            if args.corpse_filter and shoot:
                live = [l for l in st.labels if l.object_name not in NON_ENEMY
                        and l.object_id not in killed_ids and _inside(l, args.edge_frac)]
                aim_tid = (min(live, key=lambda l: abs((l.x + l.width / 2.0) - CENTER_X))
                           .object_id if live else None)
            game.make_action(buttons, args.frame_skip)
            prev_shoot = shoot
            step += 1
        try:
            k = game.get_game_variable(vizdoom.GameVariable.KILLCOUNT)
        except Exception:
            k = float('nan')
        kills.append(k)
        bullets.append(max(0.0, init_ammo - last_ammo))
        try:
            hits.append(game.get_game_variable(vizdoom.GameVariable.HITCOUNT))
        except Exception:
            hits.append(float('nan'))
        try:
            surv.append(int(game.get_episode_time()) / TICS_PER_SECOND)
        except Exception:
            surv.append(0.0)
        if game.is_player_dead():
            deaths += 1
    game.close()

    kk = np.array(kills, dtype=float)
    bb = np.array(bullets, dtype=float)
    hh = np.array(hits, dtype=float)
    sv = np.array(surv, dtype=float)
    tot_b = bb.sum()
    acc = (kk.sum() / tot_b) if tot_b > 0 else float('nan')
    hit_acc = (np.nansum(hh) / tot_b) if tot_b > 0 else float('nan')
    finish = (kk.sum() / np.nansum(hh)) if np.nansum(hh) > 0 else float('nan')
    print(f"\noracle2 on {args.scenario}: {args.episodes} eps, seeds "
          f"{args.seed_base}..{args.seed_base + args.episodes - 1}")
    print(f"  mode={args.mode}  target={args.target}  edge_frac={args.edge_frac}  "
          f"min_width={args.min_width}  discipline={args.discipline}  "
          f"opportunistic={args.opportunistic}  forward=OFF")
    print(f"  frags   mean={np.nanmean(kk):.2f}  std={np.nanstd(kk):.2f}  "
          f"min={np.nanmin(kk):.0f}  max={np.nanmax(kk):.0f}  median={np.nanmedian(kk):.1f}")
    print(f"  bullets mean={bb.mean():.1f}  hits mean={np.nanmean(hh):.1f}")
    print(f"  kill-acc(kills/bullets)={acc:.3f}  hit-acc(hits/bullets)={hit_acc:.3f}  "
          f"finish(kills/hits)={finish:.3f}")
    print(f"  survival mean={sv.mean():.1f}s  died {deaths}/{args.episodes}")


if __name__ == '__main__':
    main()
