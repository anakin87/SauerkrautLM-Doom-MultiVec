"""
The VizDoom-facing interface: launch the game + downsample the screen.

The HONEST observation layer that both training and serving share — how to open a
`defend_the_center` game and how to turn its rendered RGB screen into the model's
input frame. No torch, no gymnasium. Crucially, **no privileged info**: the scripted
oracle (which reads the labels buffer = ground-truth enemy positions) lives with the
recorder in `scripts/record_oracle.py`, NOT here, so this module stays cheat-free and
identical between train and serve.

Imported by `scripts/record_oracle.py`, `ppo_core` (the env), and
`scripts/eval_oracle.py`.
"""

import numpy as np
from PIL import Image

import vizdoom

from config import RES_W, RES_H, EPISODE_TIMEOUT


def setup_game(scenario='defend_the_center', skill=None, episode_timeout=EPISODE_TIMEOUT):
    """Headless Mode.PLAYER game rendering full-res RGB, labels buffer on.

    Rendered at RES_640X480 and downsampled to RES_H x RES_W by `screen_to_frame`.
    The labels buffer is enabled so the scripted oracle (in record_oracle.py) can
    read it to act — it is never fed into the observation. Depth stays disabled.
    """
    game = vizdoom.DoomGame()
    game.load_config(vizdoom.scenarios_path + f'/{scenario}.cfg')
    if skill is not None:
        game.set_doom_skill(skill)
    game.set_screen_resolution(vizdoom.ScreenResolution.RES_640X480)
    game.set_screen_format(vizdoom.ScreenFormat.RGB24)
    game.set_labels_buffer_enabled(True)   # oracle decision input ONLY (never recorded)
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


def screen_to_frame(screen_buffer):
    """(480, 640, 3) uint8 RGB screen -> (RES_H, RES_W, 3) uint8, area-averaged.

    PIL BOX resampling is an area average, so it down-weights (does not obliterate)
    small distant enemies far more gently than the ASCII pipeline's 16x19 block mean
    did. The remaining coarse-vs-fine salience is left for the learned conv stem to
    resolve from this 160x100 input.
    """
    img = Image.fromarray(screen_buffer)                      # (H, W, 3)
    img = img.resize((RES_W, RES_H), Image.Resampling.BOX)    # (RES_W, RES_H)
    return np.asarray(img, dtype=np.uint8)                    # (RES_H, RES_W, 3)
