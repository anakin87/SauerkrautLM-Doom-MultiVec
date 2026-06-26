"""
Shared building blocks for the 3-axis PPO pipeline (vision-only).

Single source of truth for everything the PPO trainer, the offline snapshot
selector, and the in-game model eval all need — so the env, the policy, and the
eval loop exist exactly once (no duplicated copies to drift apart):

  - `DefendCenterMultiVec3AxEnv` — a Gymnasium env wrapping VizDoom
    `defend_the_center`. **Vision-only**: the observation is the brightness ASCII
    of the rendered screen (`AsciiConverter.convert_simple`), tokenized — no entity
    overlay, no depth. Obs is `(2, MAX_LEN)` int32 = `[input_ids, attention_mask]`
    (the depth row of the original depth+entity pipeline is gone). The game is
    built by `record_oracle.setup_game`, so resolution / screen format / button
    order are byte-identical to how the SFT data was recorded (zero train/serve
    skew). `info` at episode end carries `killcount` / `survival_tics` / `dead`.

  - `MultiDiscrete3AxPolicy` — the encoder (ModernBERT-Hash, depth_bins=0) + a
    learned attention pool + three action heads (turn[3], shoot[2], forward[2]) +
    a value head for PPO's critic. The action/pool/head sub-modules are
    weight-compatible with `DoomMultiVec3AxClassifier` (same keys), so an SFT
    checkpoint loads straight in via `load_sft_into_policy` (value head stays
    fresh).

  - `play_episodes` / `summarize` — the one eval loop. Drives an env with a policy
    over a list of seeds, decoding all three axes uniformly (argmax or per-axis
    `Categorical` sample), and reports frags from `KILLCOUNT`. Used by both
    `eval_model.py` (SFT / final PPO on the held-out TEST seeds) and
    `eval_ppo_snapshots.py` (offline selection). For `sampled` mode it reseeds
    torch per episode so results are reproducible AND independent of how seeds are
    chunked across worker processes.

Seed convention (see notes.md "Seed convention"): rollouts=42, in-loop=30000,
selection=50000, held-out TEST=10000 — three disjoint pools so the reported number
is never contaminated by training or model selection.

This module is import-only (no CLI). It is self-sufficient under the multiprocessing
'spawn' start method: it puts `scripts/` and `src/` on sys.path at import time, so
when Gymnasium's AsyncVectorEnv re-imports it in a subprocess everything resolves.
"""

import os
import sys

import numpy as np
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)                              # for `record_oracle`
sys.path.insert(0, os.path.join(_HERE, "..", "src"))  # for `doom_multivec`

import gymnasium as gym


# === Constants matching the vision-only recording pipeline ====================

FRAME_SKIP = 4
MAX_LEN = 1100
ASCII_W, ASCII_H = 40, 25
EPISODE_TIMEOUT = 2100

# Seed pools (one role each, all disjoint). See notes.md "Seed convention".
SEED_ROLLOUT = 42        # PPO training rollouts (torch/np + env reset)
SEED_INLOOP_EVAL = 30000  # in-loop sanity eval — diagnostics only, never selection
SEED_SELECTION = 50000   # offline snapshot rerank (acknowledged-biased)
SEED_TEST = 10000        # held-out test — the one comparable number


# === Vision-only 3-axis VizDoom env ===========================================

class DefendCenterMultiVec3AxEnv(gym.Env):
    """`defend_the_center` with MultiDiscrete([3, 2, 2]) actions
    [turn(L/none/R), shoot(no/yes), forward(no/yes)].

    Vision-only observation: `(2, MAX_LEN)` int32 = [input_ids, attention_mask],
    from the brightness ASCII of the rendered screen. No entities, no depth.
    """

    metadata = {"render_modes": []}

    def __init__(self, model_path, scenario="defend_the_center",
                 episode_timeout=EPISODE_TIMEOUT):
        super().__init__()
        from doom_multivec.ascii.converter import AsciiConverter
        from transformers import AutoTokenizer
        import vizdoom

        self._vzd = vizdoom
        self._scenario = scenario
        self._episode_timeout = episode_timeout
        self._converter = AsciiConverter(width=ASCII_W, height=ASCII_H)
        self._tokenizer = AutoTokenizer.from_pretrained(model_path)
        self._game = None  # lazy init in reset() so subprocess spawn stays cheap

        self.observation_space = gym.spaces.Box(
            low=0,
            high=max(self._tokenizer.vocab_size, 2),
            shape=(2, MAX_LEN),
            dtype=np.int32,
        )
        self.action_space = gym.spaces.MultiDiscrete([3, 2, 2])

    def _ensure_game(self):
        if self._game is None:
            # One source of truth for the game config: reuse record_oracle's
            # setup_game so the env matches the recording conditions exactly.
            # (It enables the labels buffer for the oracle; we simply never read
            # it here. Depth stays disabled — vision-only.)
            from record_oracle import setup_game
            self._game = setup_game(
                self._scenario, episode_timeout=self._episode_timeout)

    def _state_to_obs(self, state):
        # convert_simple takes the raw RGB screen and produces brightness ASCII.
        ascii_text = self._converter.convert_simple(state.screen_buffer)
        enc = self._tokenizer(
            ascii_text, return_tensors="np",
            max_length=MAX_LEN, padding="max_length", truncation=True,
        )
        input_ids = enc["input_ids"][0].astype(np.int32)
        attention_mask = enc["attention_mask"][0].astype(np.int32)
        return np.stack([input_ids, attention_mask], axis=0)

    def _terminal_obs(self):
        # One attended position so the attention-pool softmax has a finite score
        # (an all-zero attention mask would NaN-poison the pooled vector).
        obs = np.zeros((2, MAX_LEN), dtype=np.int32)
        cls_id = getattr(self._tokenizer, "cls_token_id", None) or 0
        obs[0, 0] = cls_id
        obs[1, 0] = 1
        return obs

    def _episode_info(self):
        """Frag count + survival, read at episode end. VizDoom keeps these
        readable after is_episode_finished(), until the next new_episode()."""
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
        state = self._game.get_state()
        if state is None:
            return self._terminal_obs(), {}
        return self._state_to_obs(state), {}

    def step(self, action):
        turn_a, shoot_a, fwd_a = int(action[0]), int(action[1]), int(action[2])
        # Buttons: [ATTACK, MOVE_FORWARD, TURN_LEFT, TURN_RIGHT] (setup_game order)
        buttons = [shoot_a == 1, fwd_a == 1, turn_a == 0, turn_a == 2]
        reward = float(self._game.make_action(buttons, FRAME_SKIP))
        if self._game.is_episode_finished():
            return self._terminal_obs(), reward, True, False, self._episode_info()
        state = self._game.get_state()
        if state is None:
            return self._terminal_obs(), reward, True, False, self._episode_info()
        return self._state_to_obs(state), reward, False, False, {}

    def close(self):
        if self._game is not None:
            try:
                self._game.close()
            except Exception:
                pass
            self._game = None


def make_env_3ax(model_path):
    """Thunk for gymnasium.vector.AsyncVectorEnv (PPO rollout collection). No
    RecordEpisodeStatistics wrapper — the trainer accumulates episode returns
    itself from the per-step reward/done, which is robust across gymnasium
    versions and autoreset modes."""
    def _thunk():
        return DefendCenterMultiVec3AxEnv(model_path=model_path)
    return _thunk


# === Multi-discrete sampling helper ===========================================

def sample_multidiscrete(logits_tuple, action=None):
    """Per-axis Categorical over (B, n_i) logits.
    Returns (action (B,K) long, log_prob (B,) summed, entropy (B,) summed)."""
    dists = [torch.distributions.Categorical(logits=l) for l in logits_tuple]
    if action is None:
        actions = torch.stack([d.sample() for d in dists], dim=-1)
    else:
        actions = action.long()
    log_probs = torch.stack(
        [d.log_prob(actions[:, i]) for i, d in enumerate(dists)], dim=-1,
    ).sum(dim=-1)
    entropies = torch.stack([d.entropy() for d in dists], dim=-1).sum(dim=-1)
    return actions, log_probs, entropies


# === Policy ===================================================================

class MultiDiscrete3AxPolicy(nn.Module):
    """3-axis MultiDiscrete([3, 2, 2]) actor-critic over the ModernBERT-Hash
    encoder. Vision-only: the encoder is called with input_ids + attention_mask
    only (the checkpoint is built depth_bins=0, so there is no depth channel).

    Encoder freeze policy:
        unfreeze_blocks=0    -> fully unfrozen (embeddings + all layers + final_norm)
        unfreeze_blocks=N>0  -> last N layers + final_norm trainable; rest frozen

    attn_weight + the three action heads are weight-compatible with
    DoomMultiVec3AxClassifier (identical module names); the value head has no SFT
    counterpart and stays at its fresh init.
    """

    def __init__(self, sft_model_path, unfreeze_blocks=0):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(
            sft_model_path, trust_remote_code=True)
        hidden = self.encoder.config.hidden_size
        self.attn_weight = nn.Linear(hidden, 1, bias=False)

        n_layers = len(self.encoder.layers)
        assert 0 <= unfreeze_blocks <= n_layers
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
        self._n_layers = n_layers

        self.turn_head = nn.Linear(hidden, 3)
        self.shoot_head = nn.Linear(hidden, 2)
        self.forward_head = nn.Linear(hidden, 2)
        self.value_head = nn.Linear(hidden, 1)
        for h in (self.turn_head, self.shoot_head, self.forward_head, self.value_head):
            nn.init.orthogonal_(h.weight, gain=0.01)
            nn.init.zeros_(h.bias)
        self._hidden = hidden

    def encoder_trainable_params(self):
        params = []
        if self._embeddings_trainable:
            for n, p in self.encoder.named_parameters():
                if p.requires_grad:
                    params.append(p)
        else:
            for i in self._encoder_trainable_idx:
                params.extend(self.encoder.layers[i].parameters())
            params.extend(self.encoder.final_norm.parameters())
        return params

    def head_trainable_params(self):
        return (list(self.attn_weight.parameters())
                + list(self.turn_head.parameters())
                + list(self.shoot_head.parameters())
                + list(self.forward_head.parameters())
                + list(self.value_head.parameters()))

    def encode(self, input_ids, attention_mask):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        token_embs = outputs.last_hidden_state
        scores = self.attn_weight(token_embs).squeeze(-1)
        scores = scores.masked_fill(attention_mask == 0, float("-inf"))
        weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        return (token_embs * weights).sum(dim=1)

    def heads(self, pooled):
        return (self.turn_head(pooled),
                self.shoot_head(pooled),
                self.forward_head(pooled))

    def get_action_and_value(self, obs, action=None):
        obs = obs.long()
        pooled = self.encode(obs[:, 0], obs[:, 1])
        logits = self.heads(pooled)
        value = self.value_head(pooled).squeeze(-1)
        action, log_prob, entropy = sample_multidiscrete(logits, action=action)
        return action, log_prob, entropy, value

    def get_value(self, obs):
        obs = obs.long()
        pooled = self.encode(obs[:, 0], obs[:, 1])
        return self.value_head(pooled).squeeze(-1)

    def get_argmax_action(self, obs):
        obs = obs.long()
        pooled = self.encode(obs[:, 0], obs[:, 1])
        logits = self.heads(pooled)
        return torch.stack([l.argmax(-1) for l in logits], dim=-1)


# === SFT checkpoint -> policy weight transfer ==================================

def load_sft_into_policy(policy, sft_checkpoint, device, verbose=True):
    """Overlay a DoomMultiVec3AxClassifier (SFT) checkpoint (model.pt) onto the
    policy by matching keys. encoder + attn_weight + 3 heads transfer; value_head
    has no SFT counterpart and keeps its fresh init."""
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


# === Shared eval loop =========================================================

TICS_PER_SECOND = 35


@torch.no_grad()
def play_episodes(policy, env, device, seeds, mode, sample_seed=0):
    """Drive `env` with `policy` over `seeds`; return raw per-run pieces.

    mode: 'argmax' (greedy, deterministic) or 'sampled' (per-axis Categorical).
    For 'sampled', torch is reseeded as (sample_seed + seed) per episode, so the
    result is reproducible and independent of how seeds are split across workers.
    Frags come from KILLCOUNT (read from the env's terminal info).
    """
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
            shoot_presses += shoot
            fwd_presses += fwd
            n_frames += 1
            obs, r, term, trunc, info = env.step(a.astype(np.int32))
            done = term or trunc
            if done:
                kc = info.get("killcount", float("nan"))
                st_tics = info.get("survival_tics", 0)
                dd = info.get("dead", False)
        frags.append(kc)
        surv.append(st_tics)
        dead.append(dd)
    return {
        "frags": frags, "surv": surv, "dead": dead,
        "turn_counts": turn_counts, "shoot": shoot_presses,
        "fwd": fwd_presses, "frames": n_frames,
    }


def summarize(parts):
    """Merge per-chunk pieces from play_episodes into aggregate stats."""
    frags, surv, dead = [], [], []
    turn_counts = np.zeros(3, dtype=np.int64)
    shoot = fwd = frames = 0
    for p in parts:
        frags += list(p["frags"])
        surv += list(p["surv"])
        dead += list(p["dead"])
        turn_counts += p["turn_counts"]
        shoot += p["shoot"]
        fwd += p["fwd"]
        frames += p["frames"]
    f = np.array(frags, dtype=float)
    sv = np.array(surv, dtype=float) / TICS_PER_SECOND
    d = np.array(dead, dtype=bool)
    n = max(frames, 1)
    return {
        "n_episodes": len(frags),
        "mean": float(np.nanmean(f)), "std": float(np.nanstd(f)),
        "min": float(np.nanmin(f)), "max": float(np.nanmax(f)),
        "median": float(np.nanmedian(f)),
        "survival_s": float(sv.mean()), "death_rate": float(d.mean()),
        "n_dead": int(d.sum()),
        "frames": frames,
        "p_turn": (turn_counts / n).tolist(),
        "p_shoot": shoot / n, "p_fwd": fwd / n,
    }


def fmt_summary(tag, m):
    return (f"  [{tag}] frags mean={m['mean']:.2f} ± {m['std']:.2f}  "
            f"[{m['min']:.0f}, {m['max']:.0f}] median={m['median']:.1f}  "
            f"surv={m['survival_s']:.1f}s died={m['n_dead']}/{m['n_episodes']}  "
            f"turn L/N/R={m['p_turn'][0]:.3f}/{m['p_turn'][1]:.3f}/{m['p_turn'][2]:.3f} "
            f"shoot={m['p_shoot']:.3f} fwd={m['p_fwd']:.3f}")


def pick_device(device_arg="auto", parallel=False):
    """'auto' -> cuda/mps/cpu single-process, but CPU when parallel (N processes
    contending on one accelerator is slower than CPU; the 1.3M encoder is tiny and
    env-stepping dominates). Pinning the device also makes scores reproducible:
    MPS vs CPU differ on float + RNG ('CUDA-vs-MPS argmax flips')."""
    if device_arg != "auto":
        return torch.device(device_arg)
    if parallel:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
