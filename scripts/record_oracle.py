"""
Generate a DOOM demonstration dataset from a scripted oracle (no human play).

Runs headless in Mode.PLAYER, so there's no window to focus and nothing to play
by hand — the oracle acts, we record (obs, action) in the same plain-label format
as record_human.py (turn/shoot/forward + tokenized ASCII) that the 3-axis SFT
trainer consumes directly.

The oracle is a scripted near-optimal defend_the_center bot. It reads VizDoom's
labels buffer (ground-truth enemy screen positions), turns toward the chosen
enemy, and fires only when the crosshair is on one. This is a clean, high-accuracy
demonstrator — exactly the behavior the human struggled to produce, especially on
the shoot axis.

VISION-ONLY observations. The recorded observation is a brightness ASCII of the
rendered screen (`convert_simple`) — nothing else. We deliberately do NOT inject
the two forms of privileged ground truth the converter can add:
  - entity overlay (E/H/... markers from the labels buffer) — would hand the
    student the exact enemy positions instead of making it see them; and
  - depth (neither the depth buffer as the ASCII brightness source, nor the
    quantized depth_ids channel) — privileged scene geometry a screen-only agent
    would not have.
So the labels buffer is read ONLY to drive the oracle's actions (the teacher is
allowed to be privileged); it never leaks into the observation. The student must
learn to detect enemies from coarse screen brightness alone. This keeps train and
serve consistent (play_doom_visual/benchmark also run screen-only) and makes the
result legitimate rather than a labels-buffer readout.

Usage:
  python scripts/record_oracle.py --episodes 40 --output data/oracle-demos
  python scripts/record_oracle.py --max-frames 30000 --output data/oracle-demos
"""

import argparse
import json
import os
import sys
import numpy as np

TICS_PER_SECOND = 35   # VizDoom runs the game at 35 tics/s

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import vizdoom
from doom_multivec.ascii.converter import AsciiConverter

ACTIONS = ['shoot', 'move_forward', 'turn_left', 'turn_right']

# Screen geometry (RES_640X480). The pistol fires straight ahead, so the
# crosshair is the screen's horizontal center.
SCREEN_W = 640
CENTER_X = SCREEN_W / 2

# Labels that are NOT enemies: the agent's own body/viewmodel and hit effects.
NON_ENEMY = {'DoomPlayer', 'BulletPuff', 'Blood', 'Puff'}


def setup_game(scenario='defend_the_center', skill=None, episode_timeout=2100):
    """Headless Mode.PLAYER game with the labels buffer enabled.

    The labels buffer is enabled ONLY so the scripted oracle can read ground-truth
    enemy positions to act (the teacher may be privileged). It is never fed to the
    ASCII converter, so it does not leak into the recorded observation. The depth
    buffer is intentionally left disabled — the observation is screen-only.
    """
    game = vizdoom.DoomGame()
    game.load_config(vizdoom.scenarios_path + f'/{scenario}.cfg')
    if skill is not None:
        game.set_doom_skill(skill)
    game.set_screen_resolution(vizdoom.ScreenResolution.RES_640X480)
    game.set_screen_format(vizdoom.ScreenFormat.RGB24)
    game.set_labels_buffer_enabled(True)   # oracle decision input ONLY (not recorded)
    game.set_window_visible(False)
    game.set_render_hud(True)
    game.set_mode(vizdoom.Mode.PLAYER)
    game.clear_available_buttons()
    game.add_available_button(vizdoom.Button.ATTACK)        # 0
    game.add_available_button(vizdoom.Button.MOVE_FORWARD)  # 1
    game.add_available_button(vizdoom.Button.TURN_LEFT)     # 2
    game.add_available_button(vizdoom.Button.TURN_RIGHT)    # 3
    game.set_episode_timeout(episode_timeout)
    game.init()
    return game


def oracle_action(labels, aim_margin=6, target='closest', scan_dir=2, forward=0):
    """Scripted defend_the_center policy from the labels buffer.

    Returns (turn, shoot, forward, buttons) where
      turn:    0=left, 1=none, 2=right   (matches MultiDiscrete3AxPolicy)
      shoot:   0/1
      forward: 0/1  (passed through from the caller — see below)
      buttons: [ATTACK, MOVE_FORWARD, TURN_LEFT, TURN_RIGHT] for make_action

    `forward` is supplied by the caller, not decided here: aiming/shooting/turning
    are derived from the labels, but the forward axis is an independent movement
    knob the caller may drive (e.g. Bernoulli(--forward-prob)). Default 0 keeps the
    classic centre-locked behaviour (forward never pressed).

    Strategy: pick a target, fire when the crosshair is within its body (+margin),
    otherwise turn toward it. If no enemy is visible, sweep in `scan_dir` to find
    one (0=left, 2=right).
      target='closest' (default): the largest on-screen enemy = the nearest /
        most imminent threat. Behaves better than 'center' (more kills, lower
        variance) because it deals with melee Demons rushing the flank instead of
        getting eaten while aiming at a far enemy.
      target='center': the enemy nearest the crosshair (least turning).

    De-bias note: always scanning the same way produces a self-reinforcing spin
    (kill -> scan that way -> next enemy appears that way -> turn that way...),
    which skewed the turn labels (52% right vs 17% left). The caller alternates
    `scan_dir` per episode so the dataset is balanced overall.
    """
    fwd_btn = bool(forward)
    enemies = [l for l in labels if l.object_name not in NON_ENEMY]
    if not enemies:
        # nothing to shoot — sweep in the caller-chosen direction to find one
        return scan_dir, 0, forward, [False, fwd_btn, scan_dir == 0, scan_dir == 2]

    def cx(l):
        return l.x + l.width / 2.0
    if target == 'center':
        target_l = min(enemies, key=lambda l: abs(cx(l) - CENTER_X))
    else:  # 'closest' = largest screen area
        target_l = max(enemies, key=lambda l: l.width * l.height)

    # Hitscan pistol -> fire whenever ANY enemy overlaps the crosshair, even while
    # turning toward the chosen target (turn & shoot are independent axes). This
    # "shoot-while-turning" + a tight aim cone behaves better than the older
    # turn-XOR-shoot / wide-margin oracle (more frags, fewer wasted shots).
    def overlaps(l):
        return (l.x - aim_margin) <= CENTER_X <= (l.x + l.width + aim_margin)
    shoot = 1 if any(overlaps(l) for l in enemies) else 0
    if overlaps(target_l):
        turn = 1                                  # on target -> hold
    elif cx(target_l) < CENTER_X:
        turn = 0                                  # target left
    else:
        turn = 2                                  # target right
    return turn, shoot, forward, [bool(shoot), fwd_btn, turn == 0, turn == 2]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario', default='defend_the_center')
    ap.add_argument('--episodes', type=int, default=40)
    ap.add_argument('--max-frames', type=int, default=0,
                    help='stop after this many frames (0 = no cap, use --episodes)')
    ap.add_argument('--output', default='data/oracle-demos')
    ap.add_argument('--frame-skip', type=int, default=4)
    ap.add_argument('--skill', type=int, default=None, choices=[1, 2, 3, 4, 5])
    # Episode e uses seed (seed_base + e), making the dataset reproducible AND
    # kept disjoint from the eval seed range (eval uses seed_base=10000+), so
    # there's no train/eval leakage. Keep this well below 10000.
    ap.add_argument('--seed-base', type=int, default=0)
    ap.add_argument('--ascii-width', type=int, default=40)
    ap.add_argument('--ascii-height', type=int, default=25)
    ap.add_argument('--tokenizer', default='models/doom-multivec-3ax-5L')
    ap.add_argument('--aim-margin', type=int, default=6,
                    help='extra px around the enemy body that still counts as on-target '
                         '(tuned: 6 is best; wider misses and wastes ammo)')
    ap.add_argument('--target', default='closest', choices=['closest', 'center'],
                    help='which enemy to engage (closest=largest on screen=most threatening)')
    ap.add_argument('--forward-prob', type=float, default=0.4,
                    help='per-step probability of pressing MOVE_FORWARD (independent '
                         'of aim/shoot/turn). Default 0.4: forward movement improves '
                         'oracle frags and gives a non-degenerate, high-entropy forward '
                         'prior for PPO to shape (see experiments.md Exp 1). 0 = never '
                         '(centre-locked).')
    args = ap.parse_args()

    converter = AsciiConverter(width=args.ascii_width, height=args.ascii_height)
    game = setup_game(args.scenario, skill=args.skill)
    # Independent RNG for the forward axis (seeded for reproducibility; kept
    # separate from VizDoom's own seeding so enemy spawns stay identical).
    fwd_rng = np.random.default_rng(args.seed_base)

    all_texts = []
    all_turn, all_shoot, all_forward = [], [], []
    # Per-episode metrics. `ep_frames` = frames recorded (ammo-positive part only);
    # `ep_survival_tics` / `ep_dead` come from playing the WHOLE episode out (the
    # post-ammo tail is played but NOT recorded) so survival/outcome are truthful
    # even though the dataset is trimmed at ammo-out.
    ep_kills, ep_frames, ep_survival_tics, ep_dead = [], [], [], []

    print(f"Recording {args.scenario} with the oracle (headless)...")
    for ep in range(args.episodes):
        game.set_seed(args.seed_base + ep)   # reproducible + disjoint from eval (10000+)
        game.new_episode()
        # Alternate the search-sweep direction per episode so the turn labels
        # aren't globally skewed toward one side (see oracle_action de-bias note).
        scan_dir = 2 if ep % 2 == 0 else 0   # even=right, odd=left
        ep_start = len(all_texts)
        reached_cap = False
        while not game.is_episode_finished():
            state = game.get_state()
            if state is None:
                break
            # Stop RECORDING once out of ammo: the rest of the episode is unwinnable
            # and would only teach "stand still firing an empty gun" (which inflated
            # the shoot rate and added a passive death-tail). We keep only the useful,
            # ammo-positive part of each game — but still play the rest out below to
            # measure true survival.
            if game.get_game_variable(vizdoom.GameVariable.AMMO2) <= 0:
                break
            screen, labels = state.screen_buffer, state.labels

            # decide from the SAME state we record (state -> action pairing). The
            # oracle reads `labels` (privileged) to act, but the recorded observation
            # below uses ONLY the screen.
            fwd = int(fwd_rng.random() < args.forward_prob)
            turn, shoot, forward, buttons = oracle_action(
                labels, args.aim_margin, args.target, scan_dir, forward=fwd)

            # VISION-ONLY: brightness ASCII of the rendered screen. No entity overlay
            # (labels withheld), no depth (buffer disabled, no depth_ids channel).
            ascii_text = converter.convert_simple(screen)

            all_texts.append(ascii_text)
            all_turn.append(turn); all_shoot.append(shoot); all_forward.append(forward)

            game.make_action(buttons, args.frame_skip)
            if args.max_frames and len(all_texts) >= args.max_frames:
                reached_cap = True
                break

        # Play the episode out to its natural end (death / timeout) WITHOUT recording,
        # so survival time and the death/timeout outcome are measured truthfully.
        while not game.is_episode_finished():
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
            survival_tics = (len(all_texts) - ep_start) * args.frame_skip
        ep_kills.append(kills)
        ep_frames.append(len(all_texts) - ep_start)
        ep_survival_tics.append(survival_tics)
        ep_dead.append(dead)
        print(f"  ep {ep+1}/{args.episodes}: kills={kills:.0f}  "
              f"survived={survival_tics / TICS_PER_SECOND:4.1f}s  "
              f"{'died' if dead else 'timeout'}  total_frames={len(all_texts):,}")
        if reached_cap:
            break
    game.close()

    n = len(all_texts)
    print(f"\nRecorded {n:,} frames over {len(ep_kills)} episodes")
    if n == 0:
        print("No frames; nothing saved.")
        return

    # --- aggregate metrics ---
    kk = np.array(ep_kills, dtype=float)
    surv_s = np.array(ep_survival_tics, dtype=float) / TICS_PER_SECOND
    dead_arr = np.array(ep_dead, dtype=bool)
    # "Human time" = in-game time the recorded data represents (each recorded frame
    # advanced the game by frame_skip tics). NOT wall-clock generation time.
    recorded_tics = n * args.frame_skip
    recorded_seconds = recorded_tics / TICS_PER_SECOND
    played_seconds = float(surv_s.sum())   # full episodes incl. unrecorded post-ammo tail

    print(f"\noracle frags/episode:  mean={np.nanmean(kk):.2f}  median={np.nanmedian(kk):.1f}  "
          f"std={np.nanstd(kk):.2f}  min={np.nanmin(kk):.0f}  max={np.nanmax(kk):.0f}")
    print(f"survival/episode:      mean={surv_s.mean():.1f}s  median={np.median(surv_s):.1f}s  "
          f"min={surv_s.min():.1f}s  max={surv_s.max():.1f}s")
    print(f"outcome:               died {int(dead_arr.sum())}/{len(dead_arr)} "
          f"({dead_arr.mean()*100:.0f}%), survived-to-timeout {int((~dead_arr).sum())}")
    print(f"recorded playing time: {recorded_seconds/60:.1f} min "
          f"({recorded_seconds:.0f}s in-game; {n:,} frames x {args.frame_skip} tics / {TICS_PER_SECOND})")
    print(f"total time played:     {played_seconds/60:.1f} min (incl. unrecorded post-ammo tail)")

    # --- save + pre-tokenize (same plain schema as record_human.py) ---
    from datasets import Dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)

    ds = Dataset.from_dict({
        'text': all_texts,
        'turn': all_turn, 'shoot': all_shoot, 'forward': all_forward,
    })

    def tokenize(batch):
        # Vision-only schema: input_ids/attention_mask only — no depth_ids channel.
        encoded = tok(batch['text'], max_length=1100, padding='max_length', truncation=True)
        return {'input_ids': encoded['input_ids'],
                'attention_mask': encoded['attention_mask']}

    ds_tok = ds.map(tokenize, batched=True, batch_size=1000,
                    remove_columns=['text'])
    os.makedirs(args.output, exist_ok=True)
    ds_tok.save_to_disk(args.output)

    turn_arr = np.array(all_turn); shoot_arr = np.array(all_shoot); fwd_arr = np.array(all_forward)
    tc = np.bincount(turn_arr, minlength=3)
    print(f"\nSaved {n:,} frames to {args.output}")
    print("Per-axis label distribution (as the 3-axis trainer reads it):")
    print(f"  turn  L/none/R = {tc[0]/n:.3f}/{tc[1]/n:.3f}/{tc[2]/n:.3f}")
    print(f"  shoot no/yes   = {1-shoot_arr.mean():.3f}/{shoot_arr.mean():.3f}")
    print(f"  fwd   no/yes   = {1-fwd_arr.mean():.3f}/{fwd_arr.mean():.3f}")

    # --- metadata sidecar (provenance + the tracked metrics) ---
    meta = {
        'config': {
            'scenario': args.scenario, 'skill': args.skill,
            'frame_skip': args.frame_skip, 'forward_prob': args.forward_prob,
            'target': args.target, 'aim_margin': args.aim_margin,
            'seed_base': args.seed_base, 'episodes_requested': args.episodes,
            'max_frames': args.max_frames, 'screen_resolution': 'RES_640X480',
            'ascii_width': args.ascii_width, 'ascii_height': args.ascii_height,
            'tokenizer': args.tokenizer, 'observation': 'vision-only (screen-grayscale ASCII; no entities, no depth)',
            'tics_per_second': TICS_PER_SECOND,
            'recording_cutoff': 'out-of-ammo (post-ammo tail played out but not recorded)',
        },
        'dataset': {
            'total_frames': n, 'episodes': len(ep_kills),
            'schema': ['input_ids', 'attention_mask', 'turn', 'shoot', 'forward'],
        },
        'playing_time': {
            'recorded_seconds': recorded_seconds, 'recorded_minutes': recorded_seconds / 60,
            'total_played_seconds': played_seconds, 'total_played_minutes': played_seconds / 60,
        },
        'frags': {
            'mean': float(np.nanmean(kk)), 'median': float(np.nanmedian(kk)),
            'std': float(np.nanstd(kk)), 'min': float(np.nanmin(kk)), 'max': float(np.nanmax(kk)),
        },
        'survival_seconds': {
            'mean': float(surv_s.mean()), 'median': float(np.median(surv_s)),
            'min': float(surv_s.min()), 'max': float(surv_s.max()),
        },
        'outcome': {
            'deaths': int(dead_arr.sum()), 'survived_to_timeout': int((~dead_arr).sum()),
            'death_rate': float(dead_arr.mean()),
        },
        'label_distribution': {
            'turn_L': tc[0] / n, 'turn_N': tc[1] / n, 'turn_R': tc[2] / n,
            'shoot_yes': float(shoot_arr.mean()), 'fwd_yes': float(fwd_arr.mean()),
        },
        'per_episode': {
            'kills': [float(x) for x in ep_kills],
            'recorded_frames': [int(x) for x in ep_frames],
            'survival_seconds': [round(t / TICS_PER_SECOND, 2) for t in ep_survival_tics],
            'died': [bool(x) for x in ep_dead],
        },
    }
    meta_path = os.path.join(args.output, 'record_meta.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"Saved metrics metadata to {meta_path}")


if __name__ == '__main__':
    main()
