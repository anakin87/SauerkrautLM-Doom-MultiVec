"""
The conv-stem PPO/serving runtime (vision-only).

The single shared home for everything the PPO trainer, the offline snapshot
selector, and the in-game eval need at run time — so there is one env, one policy,
and one eval loop (no duplicated copies to drift apart). The neural *architecture*
(ConvStem + trunk) lives in `model.py`; this module adds the RL wrapper around it:

  ConvStemPolicy   `_StemTrunk` (from model.py) + 3 action heads + a value head.
                   Consumes the flat uint8 observation `(OBS_LEN,)` = [raveled 9-ch
                   stack ..., N_PREV prev-action bytes].
  load_sft_into_policy   overlay an SFT DoomConvStemClassifier checkpoint by key.
  DefendCenterConvStemEnv   Gymnasium env; rolling buffer of the last N_FRAMES frames
                   + N_PREV actions, built by game.setup_game (matches the recorder).
  play_episodes / summarize / fmt_summary   the one eval loop.

Import-only (no CLI). Imported by scripts/{train_ppo,eval_model,select_ppo_snapshots}.
Self-sufficient under multiprocessing 'spawn': it puts cnn/ on sys.path at import
time so AsyncVectorEnv subprocesses resolve `config` / `game` / `model`.
"""

import os
import sys
from collections import deque

import numpy as np
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))   # cnn/
sys.path.insert(0, _HERE)

import gymnasium as gym

from config import (
    OBS_LEN, STACK_PIXELS, IN_CH, RES_H, RES_W, N_FRAMES, N_PREV, START_ACTION,
    FRAME_SKIP, EPISODE_TIMEOUT, TICS_PER_SECOND, combine_action, stack_channels,
    pack_obs, SEED_ROLLOUT, SEED_INLOOP_EVAL, SEED_SELECTION, SEED_TEST,  # noqa: F401
)
from game import setup_game, screen_to_frame
from model import _StemTrunk


# =============================================================================
# Policy (actor-critic over the shared conv-stem trunk)
# =============================================================================

def _sample_multidiscrete(logits_tuple, action=None):
    """Per-axis Categorical over (B, n_i) logits.
    Returns (action (B,3) long, log_prob (B,) summed, entropy (B,) summed)."""
    dists = [torch.distributions.Categorical(logits=l) for l in logits_tuple]
    if action is None:
        actions = torch.stack([d.sample() for d in dists], dim=-1)
    else:
        actions = action.long()
    log_probs = torch.stack(
        [d.log_prob(actions[:, i]) for i, d in enumerate(dists)], dim=-1).sum(dim=-1)
    entropies = torch.stack([d.entropy() for d in dists], dim=-1).sum(dim=-1)
    return actions, log_probs, entropies


class ConvStemPolicy(_StemTrunk):
    """Actor-critic over the conv-stem trunk. Consumes the flat uint8 observation
    `(B, OBS_LEN)` = [raveled 9-ch stack ..., N_PREV prev-action bytes].

    Freeze policy (future2 default = freeze the front-end under weak PPO reward, the
    `--unfreeze-blocks 1` precedent):
        unfreeze_blocks=0     -> everything trainable (stem + all layers)
        unfreeze_blocks=N>0   -> last N encoder layers + final_norm trainable; the
                                 stem is frozen too (it is the new front-end) UNLESS
                                 train_stem=True, which unfreezes it at encoder LR.

    attn_weight + the 3 action heads are weight-compatible with
    DoomConvStemClassifier; the value head has no SFT counterpart (stays fresh-init).
    """

    def __init__(self, encoder_dir, unfreeze_blocks=0, train_stem=False):
        super().__init__(encoder_dir)
        self.turn_head = nn.Linear(self.hidden_size, 3)
        self.shoot_head = nn.Linear(self.hidden_size, 2)
        self.forward_head = nn.Linear(self.hidden_size, 2)
        self.value_head = nn.Linear(self.hidden_size, 1)
        for h in (self.turn_head, self.shoot_head, self.forward_head, self.value_head):
            nn.init.orthogonal_(h.weight, gain=0.01)
            nn.init.zeros_(h.bias)

        n_layers = len(self.encoder.layers)
        assert 0 <= unfreeze_blocks <= n_layers
        self._n_layers = n_layers
        self._stem_trainable = (unfreeze_blocks == 0) or train_stem
        if unfreeze_blocks == 0:
            for p in self.encoder.parameters():
                p.requires_grad_(True)
            self._encoder_trainable_idx = list(range(n_layers))
            self._embeddings_trainable = True
        else:
            split_idx = n_layers - unfreeze_blocks
            for p in self.encoder.parameters():
                p.requires_grad_(False)
            for i in range(split_idx, n_layers):
                for p in self.encoder.layers[i].parameters():
                    p.requires_grad_(True)
            for p in self.encoder.final_norm.parameters():
                p.requires_grad_(True)
            self._encoder_trainable_idx = list(range(split_idx, n_layers))
            self._embeddings_trainable = False
        for p in self.stem.parameters():
            p.requires_grad_(self._stem_trainable)

    def encoder_trainable_params(self):
        """Encoder (+ stem) params trained at the small encoder LR."""
        params = []
        if self._embeddings_trainable:
            params += [p for p in self.encoder.parameters() if p.requires_grad]
        else:
            for i in self._encoder_trainable_idx:
                params += list(self.encoder.layers[i].parameters())
            params += list(self.encoder.final_norm.parameters())
        if self._stem_trainable:
            params += list(self.stem.parameters())
        return params

    def head_trainable_params(self):
        return (list(self.attn_weight.parameters())
                + list(self.turn_head.parameters())
                + list(self.shoot_head.parameters())
                + list(self.forward_head.parameters())
                + list(self.value_head.parameters()))

    @staticmethod
    def _unpack(obs):
        obs = obs.to(torch.uint8) if obs.dtype != torch.uint8 else obs
        frames = obs[:, :STACK_PIXELS].view(-1, IN_CH, RES_H, RES_W)
        prev = obs[:, STACK_PIXELS:].long()                       # (B, N_PREV)
        return frames, prev

    def _heads(self, pooled):
        return (self.turn_head(pooled), self.shoot_head(pooled), self.forward_head(pooled))

    def get_action_and_value(self, obs, action=None):
        frames, prev = self._unpack(obs)
        pooled = self.encode(frames, prev)
        logits = self._heads(pooled)
        value = self.value_head(pooled).squeeze(-1)
        action, log_prob, entropy = _sample_multidiscrete(logits, action=action)
        return action, log_prob, entropy, value

    def get_value(self, obs):
        frames, prev = self._unpack(obs)
        return self.value_head(self.encode(frames, prev)).squeeze(-1)

    def get_argmax_action(self, obs):
        frames, prev = self._unpack(obs)
        logits = self._heads(self.encode(frames, prev))
        return torch.stack([l.argmax(-1) for l in logits], dim=-1)


def load_sft_into_policy(policy, sft_checkpoint, device, verbose=True):
    """Overlay a DoomConvStemClassifier (SFT) checkpoint (model.pt) onto the policy
    by matching keys. stem + encoder + attn_weight + 3 heads transfer; value_head has
    no SFT counterpart and keeps its fresh init."""
    sft_path = (os.path.join(sft_checkpoint, "model.pt")
                if os.path.isdir(sft_checkpoint) else sft_checkpoint)
    if not os.path.isfile(sft_path):
        raise FileNotFoundError(f"SFT checkpoint not found at {sft_path}")
    sft_state = torch.load(sft_path, map_location="cpu", weights_only=True)
    fresh = policy.state_dict()
    merged = dict(fresh)
    matched = 0
    for k, v in sft_state.items():
        if k in merged and merged[k].shape == v.shape:
            merged[k] = v.to(device)
            matched += 1
    fresh_only = sorted(set(fresh) - set(sft_state))
    if verbose:
        print(f"  SFT keys loaded: {matched}/{len(sft_state)};  "
              f"random-init kept: {fresh_only}")
    policy.load_state_dict(merged)


# =============================================================================
# Vision-only env
# =============================================================================

class DefendCenterConvStemEnv(gym.Env):
    """defend_the_center with MultiDiscrete([3,2,2]) actions, conv-stem obs.

    Vision-only observation: the flat uint8 vector `(OBS_LEN,)` = [raveled 9-channel
    frame stack ..., N_PREV prev-action bytes]. The env keeps a rolling buffer of the
    last N_FRAMES downsampled RGB frames and the last N_PREV actions, so each obs
    carries the motion (looming from forward movement, panning from turns) plus the
    ego-actions needed to discount it. Built by game.setup_game so resolution / screen
    format / button order match the recorder exactly. `info` at episode end carries
    killcount / survival_tics / dead.
    """

    metadata = {"render_modes": []}

    def __init__(self, scenario="defend_the_center", episode_timeout=EPISODE_TIMEOUT,
                 shape_ammo=0.0, shape_health=0.0, shape_miss=0.0):
        super().__init__()
        self._scenario = scenario
        self._episode_timeout = episode_timeout
        self._game = None  # lazy init in reset() so subprocess spawn stays cheap
        self._frame_buf = deque(maxlen=N_FRAMES)
        self._act_hist = deque(maxlen=N_PREV)
        import vizdoom
        self._vzd = vizdoom

        # Optional reward shaping (training only): per-point penalty for losing AMMO2
        # (≈ per shot) / HEALTH across a step. Both default 0.0 → shaping fully off and
        # the env is byte-identical to the unshaped one (guarded by `_shaping_on`), so
        # eval/select paths (which never pass these) are unaffected. Frags (KILLCOUNT)
        # stay the decision metric regardless — shaping only reshapes the train signal.
        self._shape_ammo = float(shape_ammo)      # penalty per ammo lost (any-shot)
        self._shape_health = float(shape_health)  # penalty per health lost
        self._shape_miss = float(shape_miss)      # penalty per WASTED bullet (fired, no hit)
        self._shaping_on = (self._shape_ammo != 0.0) or (self._shape_health != 0.0) \
            or (self._shape_miss != 0.0)
        self._last_ammo = None
        self._last_health = None
        self._last_hits = None

        self.observation_space = gym.spaces.Box(
            low=0, high=255, shape=(OBS_LEN,), dtype=np.uint8)
        self.action_space = gym.spaces.MultiDiscrete([3, 2, 2])

    def _ensure_game(self):
        if self._game is None:
            self._game = setup_game(self._scenario, episode_timeout=self._episode_timeout)

    def _prev_list(self):
        # [older ... newer], left-padded with START when history is short.
        h = list(self._act_hist)
        return [START_ACTION] * (N_PREV - len(h)) + h

    def _obs(self):
        return pack_obs(stack_channels(self._frame_buf), self._prev_list())

    def _push_frame(self, frame):
        # Keep the buffer at exactly N_FRAMES. If it is short (fresh, or emptied by a
        # None-state reset), fill it by repeating this frame — the same "repeat the
        # first frame at episode start" rule reset uses. Guarantees stack_channels()
        # always sees N_FRAMES, so pack_obs never gets a short (48000,) stack where it
        # expects the full (144000,) 9-channel one.
        if len(self._frame_buf) < N_FRAMES:
            self._frame_buf.clear()
            for _ in range(N_FRAMES):
                self._frame_buf.append(frame)
        else:
            self._frame_buf.append(frame)

    def _terminal_obs(self):
        return np.zeros(OBS_LEN, dtype=np.uint8)

    def _read_shaping_vars(self):
        """Current (AMMO2, HEALTH, HITCOUNT) via get_game_variable; Nones if unreadable."""
        try:
            gv, V = self._game.get_game_variable, self._vzd.GameVariable
            return (float(gv(V.AMMO2)), float(gv(V.HEALTH)), float(gv(V.HITCOUNT)))
        except Exception:
            return (None, None, None)

    def _shaping_reward(self):
        """Negative penalty summed over enabled terms, for what changed since last step:
          --shape-ammo   : coef * ammo_lost                       (any-shot: taxes every shot)
          --shape-miss   : coef * wasted, wasted = ammo_lost - hits_landed  (miss-only: taxes
                           only bullets that didn't connect; productive shots are free)
          --shape-health : coef * health_lost
        Called only when `_shaping_on`. HITCOUNT increments once per shot that lands (verified
        in this WAD); if it ever stalls, `wasted` degrades to ammo_lost (= any-shot)."""
        ammo, health, hits = self._read_shaping_vars()
        pen = 0.0
        if self._last_ammo is not None and ammo is not None:
            d_ammo = self._last_ammo - ammo        # >0 = ammo spent this step (≈ shots fired)
            d_hits = (hits - self._last_hits) if (self._last_hits is not None
                                                  and hits is not None) else 0.0
            if self._shape_ammo and d_ammo > 0:
                pen += self._shape_ammo * d_ammo
            if self._shape_miss:
                wasted = d_ammo - max(0.0, d_hits)  # bullets fired that didn't connect
                if wasted > 0:
                    pen += self._shape_miss * wasted
        if self._last_health is not None and health is not None:
            d_health = self._last_health - health  # >0 = health lost this step
            if self._shape_health and d_health > 0:
                pen += self._shape_health * d_health
        if ammo is not None:
            self._last_ammo = ammo
        if health is not None:
            self._last_health = health
        if hits is not None:
            self._last_hits = hits
        return -pen

    def _episode_info(self):
        info = {}
        try:
            info["killcount"] = float(
                self._game.get_game_variable(self._vzd.GameVariable.KILLCOUNT))
        except Exception:
            info["killcount"] = float("nan")
        try:
            info["survival_tics"] = int(self._game.get_episode_time())
        except Exception:
            info["survival_tics"] = 0
        try:
            info["dead"] = bool(self._game.is_player_dead())
        except Exception:
            info["dead"] = False
        return info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._ensure_game()
        if seed is not None:
            self._game.set_seed(int(seed) % (2 ** 31 - 1))
        self._game.new_episode()
        self._act_hist.clear()
        if self._shaping_on:                     # baseline for step-0 delta (26 ammo / 100 hp / 0 hits)
            self._last_ammo, self._last_health, self._last_hits = self._read_shaping_vars()
        state = self._game.get_state()
        if state is None:
            self._frame_buf.clear()
            return self._terminal_obs(), {}
        self._frame_buf.clear()                  # fresh episode: no carry-over frames
        self._push_frame(screen_to_frame(state.screen_buffer))   # -> N_FRAMES copies
        return self._obs(), {}

    def step(self, action):
        turn_a, shoot_a, fwd_a = int(action[0]), int(action[1]), int(action[2])
        # Buttons: [ATTACK, MOVE_FORWARD, TURN_LEFT, TURN_RIGHT] (setup_game order)
        buttons = [shoot_a == 1, fwd_a == 1, turn_a == 0, turn_a == 2]
        reward = float(self._game.make_action(buttons, FRAME_SKIP))
        if self._shaping_on:
            reward += self._shaping_reward()
        self._act_hist.append(combine_action(turn_a, shoot_a, fwd_a))
        if self._game.is_episode_finished():
            return self._terminal_obs(), reward, True, False, self._episode_info()
        state = self._game.get_state()
        if state is None:
            return self._terminal_obs(), reward, True, False, self._episode_info()
        self._push_frame(screen_to_frame(state.screen_buffer))
        return self._obs(), reward, False, False, {}

    def close(self):
        if self._game is not None:
            try:
                self._game.close()
            except Exception:
                pass
            self._game = None


def make_env(scenario="defend_the_center", shape_ammo=0.0, shape_health=0.0, shape_miss=0.0):
    """Thunk for gymnasium.vector.AsyncVectorEnv (PPO rollout collection)."""
    def _thunk():
        return DefendCenterConvStemEnv(scenario=scenario, shape_ammo=shape_ammo,
                                       shape_health=shape_health, shape_miss=shape_miss)
    return _thunk


# =============================================================================
# Shared eval loop
# =============================================================================

@torch.no_grad()
def play_episodes(policy, env, device, seeds, mode, sample_seed=0):
    """Drive `env` with `policy` over `seeds`; return raw per-run pieces.
    mode: 'argmax' (greedy) or 'sampled' (per-axis Categorical, torch reseeded per
    episode as sample_seed+seed so results are worker-count-invariant)."""
    frags, surv, dead = [], [], []
    turn_counts = np.zeros(3, dtype=np.int64)
    shoot_presses = fwd_presses = n_frames = 0
    for s in seeds:
        if mode == "sampled":
            torch.manual_seed(sample_seed + s)
        obs, _ = env.reset(seed=s)
        done = False
        kc, st_tics, dd = float("nan"), 0, False
        while not done:
            obs_t = torch.from_numpy(obs[None]).to(device)
            if mode == "argmax":
                a = policy.get_argmax_action(obs_t)[0].cpu().numpy()
            else:
                a, _, _, _ = policy.get_action_and_value(obs_t)
                a = a[0].cpu().numpy()
            turn, shoot, fwd = int(a[0]), int(a[1]), int(a[2])
            turn_counts[turn] += 1
            shoot_presses += shoot; fwd_presses += fwd; n_frames += 1
            obs, r, term, trunc, info = env.step(a.astype(np.int32))
            done = term or trunc
            if done:
                kc = info.get("killcount", float("nan"))
                st_tics = info.get("survival_tics", 0)
                dd = info.get("dead", False)
        frags.append(kc); surv.append(st_tics); dead.append(dd)
    return {"frags": frags, "surv": surv, "dead": dead, "turn_counts": turn_counts,
            "shoot": shoot_presses, "fwd": fwd_presses, "frames": n_frames}


def summarize(parts):
    frags, surv, dead = [], [], []
    turn_counts = np.zeros(3, dtype=np.int64)
    shoot = fwd = frames = 0
    for p in parts:
        frags += list(p["frags"]); surv += list(p["surv"]); dead += list(p["dead"])
        turn_counts += p["turn_counts"]; shoot += p["shoot"]; fwd += p["fwd"]
        frames += p["frames"]
    f = np.array(frags, dtype=float)
    sv = np.array(surv, dtype=float) / TICS_PER_SECOND
    d = np.array(dead, dtype=bool)
    n = max(frames, 1)
    return {"n_episodes": len(frags), "mean": float(np.nanmean(f)),
            "std": float(np.nanstd(f)), "min": float(np.nanmin(f)),
            "max": float(np.nanmax(f)), "median": float(np.nanmedian(f)),
            "survival_s": float(sv.mean()), "death_rate": float(d.mean()),
            "n_dead": int(d.sum()), "frames": frames,
            "p_turn": (turn_counts / n).tolist(), "p_shoot": shoot / n, "p_fwd": fwd / n}


def fmt_summary(tag, m):
    return (f"  [{tag}] frags mean={m['mean']:.2f} ± {m['std']:.2f}  "
            f"[{m['min']:.0f}, {m['max']:.0f}] median={m['median']:.1f}  "
            f"surv={m['survival_s']:.1f}s died={m['n_dead']}/{m['n_episodes']}  "
            f"turn L/N/R={m['p_turn'][0]:.3f}/{m['p_turn'][1]:.3f}/{m['p_turn'][2]:.3f} "
            f"shoot={m['p_shoot']:.3f} fwd={m['p_fwd']:.3f}")


def pick_device(device_arg="auto", parallel=False):
    """'auto' -> cuda/mps/cpu single-process, but CPU when parallel (N processes
    contending on one accelerator is slower than CPU here). Pinning the device also
    makes scores reproducible (MPS vs CPU differ on float + RNG)."""
    if device_arg != "auto":
        return torch.device(device_arg)
    if parallel:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
