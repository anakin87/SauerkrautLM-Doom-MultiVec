"""
Generate a DOOM demonstration dataset from a scripted oracle (no human play).

Runs headless in Mode.PLAYER, so there's no window to focus and nothing to play
by hand — the oracle acts, we record (obs, action) in the same plain-label format
as record_human.py (turn/shoot/forward + tokenized ASCII + depth) that the
3-axis BC trainer consumes directly.

The oracle is a scripted near-optimal defend_the_center bot. It reads VizDoom's
labels buffer (ground-truth enemy screen positions), turns toward the chosen
enemy, and fires only when the crosshair is on one. This is a clean, high-accuracy
demonstrator — exactly the behavior the human struggled to produce, especially on
the shoot axis.

Observations use the fixed pipeline: revived brightness + the corrected entity
overlay (enemies = E; the player's own DoomPlayer body is excluded). So the
recorded states finally show real enemy markers, and the labels the oracle emits
are derived from the same ground truth the overlay encodes — so a BC model can
learn to imitate the oracle from the entity overlay alone.

Usage:
  python scripts/record_oracle.py --episodes 40 --output data/oracle-demos
  python scripts/record_oracle.py --max-frames 30000 --output data/oracle-demos
"""

import argparse
import os
import sys
import numpy as np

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
    """Headless Mode.PLAYER game with depth + labels buffers enabled."""
    game = vizdoom.DoomGame()
    game.load_config(vizdoom.scenarios_path + f'/{scenario}.cfg')
    if skill is not None:
        game.set_doom_skill(skill)
    game.set_screen_resolution(vizdoom.ScreenResolution.RES_640X480)
    game.set_screen_format(vizdoom.ScreenFormat.RGB24)
    game.set_depth_buffer_enabled(True)
    game.set_labels_buffer_enabled(True)   # needed for both the oracle AND the entity overlay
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


TURN_BUTTONS = {0: [False, False, True, False],   # turn left
                2: [False, False, False, True]}   # turn right


def oracle_action(labels, aim_margin=6, target='closest', scan_dir=2):
    """Scripted defend_the_center policy from the labels buffer.

    Returns (turn, shoot, forward, buttons) where
      turn:    0=left, 1=none, 2=right   (matches MultiDiscrete3AxPolicy)
      shoot:   0/1
      forward: 0/1  (always 0 — defend_the_center is played from the center)
      buttons: [ATTACK, MOVE_FORWARD, TURN_LEFT, TURN_RIGHT] for make_action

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
    enemies = [l for l in labels if l.object_name not in NON_ENEMY]
    if not enemies:
        # nothing to shoot — sweep in the caller-chosen direction to find one
        return scan_dir, 0, 0, TURN_BUTTONS[scan_dir]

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
    return turn, shoot, 0, [bool(shoot), False, turn == 0, turn == 2]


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
    ap.add_argument('--depth-bins', type=int, default=16)
    ap.add_argument('--ascii-width', type=int, default=40)
    ap.add_argument('--ascii-height', type=int, default=25)
    ap.add_argument('--tokenizer', default='models/doom-multivec-3ax-5L')
    ap.add_argument('--aim-margin', type=int, default=6,
                    help='extra px around the enemy body that still counts as on-target '
                         '(tuned: 6 is best; wider misses and wastes ammo)')
    ap.add_argument('--target', default='closest', choices=['closest', 'center'],
                    help='which enemy to engage (closest=largest on screen=most threatening)')
    args = ap.parse_args()

    converter = AsciiConverter(width=args.ascii_width, height=args.ascii_height)
    game = setup_game(args.scenario, skill=args.skill)

    all_texts, all_depth_bins = [], []
    all_turn, all_shoot, all_forward = [], [], []
    ep_kills = []

    print(f"Recording {args.scenario} with the oracle (headless)...")
    for ep in range(args.episodes):
        game.set_seed(args.seed_base + ep)   # reproducible + disjoint from eval (10000+)
        game.new_episode()
        # Alternate the search-sweep direction per episode so the turn labels
        # aren't globally skewed toward one side (see oracle_action de-bias note).
        scan_dir = 2 if ep % 2 == 0 else 0   # even=right, odd=left
        while not game.is_episode_finished():
            state = game.get_state()
            if state is None:
                break
            # Stop once out of ammo: the rest of the episode is unwinnable and
            # would only teach "stand still firing an empty gun" (which inflated
            # the shoot rate and added a passive death-tail). We keep only the
            # useful, ammo-positive part of each game.
            if game.get_game_variable(vizdoom.GameVariable.AMMO2) <= 0:
                break
            screen, depth, labels = state.screen_buffer, state.depth_buffer, state.labels

            # decide from the SAME state we record (state -> action pairing)
            turn, shoot, forward, buttons = oracle_action(
                labels, args.aim_margin, args.target, scan_dir)

            gray = np.mean(screen, axis=2).astype(np.uint8)
            if depth is not None:
                ascii_text, depth_bins = converter.convert_with_depth(
                    gray, depth.astype(np.float32), num_bins=args.depth_bins,
                    labels_buffer=state.labels_buffer, labels=labels,
                )
            else:
                ascii_text = converter.convert_simple(gray)
                depth_bins = [args.depth_bins] * len(ascii_text)

            all_texts.append(ascii_text)
            all_depth_bins.append(depth_bins)
            all_turn.append(turn); all_shoot.append(shoot); all_forward.append(forward)

            game.make_action(buttons, args.frame_skip)
            if args.max_frames and len(all_texts) >= args.max_frames:
                break

        try:
            kills = game.get_game_variable(vizdoom.GameVariable.KILLCOUNT)
        except Exception:
            kills = float('nan')
        ep_kills.append(kills)
        print(f"  ep {ep+1}/{args.episodes}: kills={kills:.0f}  total_frames={len(all_texts):,}")
        if args.max_frames and len(all_texts) >= args.max_frames:
            break
    game.close()

    n = len(all_texts)
    print(f"\nRecorded {n:,} frames over {len(ep_kills)} episodes")
    kk = np.array(ep_kills, dtype=float)
    print(f"oracle kills/episode: mean={np.nanmean(kk):.1f}  "
          f"median={np.nanmedian(kk):.1f}  max={np.nanmax(kk):.0f}")
    if n == 0:
        print("No frames; nothing saved.")
        return

    # --- save + pre-tokenize (same plain schema as record_human.py) ---
    from datasets import Dataset
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    no_depth = args.depth_bins

    ds = Dataset.from_dict({
        'text': all_texts, 'depth_bins': all_depth_bins,
        'turn': all_turn, 'shoot': all_shoot, 'forward': all_forward,
    })

    def tokenize_with_depth(batch):
        encoded = tok(batch['text'], max_length=1100, padding='max_length', truncation=True)
        out = []
        for j in range(len(batch['text'])):
            ids = encoded['input_ids'][j]
            dd = batch['depth_bins'][j]
            di = [no_depth]
            for k in range(min(len(dd), len(ids) - 2)):
                di.append(dd[k])
            while len(di) < len(ids):
                di.append(no_depth)
            out.append(di[:len(ids)])
        return {'input_ids': encoded['input_ids'],
                'attention_mask': encoded['attention_mask'],
                'depth_ids': out}

    ds_tok = ds.map(tokenize_with_depth, batched=True, batch_size=1000,
                    remove_columns=['text', 'depth_bins'])
    os.makedirs(args.output, exist_ok=True)
    ds_tok.save_to_disk(args.output)

    turn_arr = np.array(all_turn); shoot_arr = np.array(all_shoot); fwd_arr = np.array(all_forward)
    tc = np.bincount(turn_arr, minlength=3)
    print(f"\nSaved {n:,} frames to {args.output}")
    print("Per-axis label distribution (as the 3-axis trainer reads it):")
    print(f"  turn  L/none/R = {tc[0]/n:.3f}/{tc[1]/n:.3f}/{tc[2]/n:.3f}")
    print(f"  shoot no/yes   = {1-shoot_arr.mean():.3f}/{shoot_arr.mean():.3f}")
    print(f"  fwd   no/yes   = {1-fwd_arr.mean():.3f}/{fwd_arr.mean():.3f}")


if __name__ == '__main__':
    main()
