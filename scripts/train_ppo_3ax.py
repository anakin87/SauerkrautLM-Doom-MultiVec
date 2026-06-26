"""
PPO refine the 3-axis SFT policy on vision-only `defend_the_center`.

Hand-rolled CleanRL-style PPO (GAE, clipped surrogate, KL early-stop), ported from
the private working repo and simplified for this fork:
  - **Vision-only**: obs is (2, MAX_LEN) [input_ids, attention_mask]; the env, the
    policy, and the SFT-load all live in `ppo_3ax.py` (one shared copy, no depth).
  - **Portable**: runs on cuda / mps / cpu (autodetect). bf16 AMP autocast is used
    only on CUDA — on MPS/CPU it runs fp32 (MPS bf16 autocast is flaky and the
    1.3M-param encoder is cheap enough that it doesn't matter).
  - **No in-loop selection**: every iteration's policy is snapshotted to disk and
    tracked in manifest.json (crash-safe). Final selection is done offline by
    `eval_ppo_snapshots.py` on a disjoint seed. A single pre-PPO sanity eval (seed
    30000) reports the SFT-init policy's argmax/sampled frags before training.

Trusted hyperparameters (the two-LR AdamW especially) come from the run that beat
the published baseline: encoder_lr=5e-5, heads_lr=5e-4 (10:1 protects the SFT
features), gamma=0.99, gae_lambda=0.95, clip=0.2, ent=0.01, vf=0.5, target_kl=0.05.

Usage (the canonical run):
    python scripts/train_ppo_3ax.py \\
        --base-model     models/doom-multivec-3ax-5L \\
        --sft-checkpoint output/3ax-vision-bs128-40ep/best \\
        --output         output/ppo-3ax-vision

Then pick the best snapshot offline:
    python scripts/eval_ppo_snapshots.py --output-dir output/ppo-3ax-vision

("SFT" = the supervised 3-axis classifier from train_classifier_3ax.py, used here
as the policy initialization that PPO refines.)
"""

import os
# Must be set before torch initializes the MPS backend (no-op off MPS). Without
# it, MPS aborts on large transient allocations.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

import argparse
import contextlib
import json
import sys
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gymnasium as gym
from gymnasium.vector import AutoresetMode

from ppo_3ax import (
    MAX_LEN, SEED_ROLLOUT, SEED_INLOOP_EVAL, SEED_SELECTION,
    DefendCenterMultiVec3AxEnv, MultiDiscrete3AxPolicy, make_env_3ax,
    load_sft_into_policy, play_episodes, summarize, fmt_summary, pick_device,
)


def amp_ctx(device, bf16):
    """bf16 autocast only on CUDA; fp32 elsewhere (MPS bf16 autocast is flaky)."""
    if bf16 and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def write_manifest(args, snapshots):
    """Rewritten on every snapshot so it survives a mid-run crash. Records how to
    rebuild the policy (base_model + unfreeze_blocks) and the snapshot list."""
    manifest = {
        "base_model": args.base_model,
        "sft_checkpoint": args.sft_checkpoint,
        "unfreeze_blocks": args.unfreeze_blocks,
        "snapshots": [{"iter": s["iter"], "path": s["path"]} for s in snapshots],
    }
    with open(os.path.join(args.output, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)


def collect_episode_returns(infos, ret_window):
    """Pull finished-episode returns out of the vec-env info for the progress
    print (diagnostic only — the PPO math uses rewards_buf/dones_buf). Handles the
    gymnasium dict-of-arrays form defensively."""
    if not isinstance(infos, dict):
        return
    if "episode" in infos and isinstance(infos["episode"], dict):
        ep = infos["episode"]
        rs = np.atleast_1d(ep.get("r", []))
        mask = np.atleast_1d(infos.get("_episode", np.ones(len(rs), dtype=bool)))
        for m, r in zip(mask, rs):
            if m and not np.isnan(r):
                ret_window.append(float(r))


def pre_ppo_eval(policy, device, base_model, episodes, seed_base):
    """Single-env argmax + sampled sanity check on the SFT-init policy."""
    env = DefendCenterMultiVec3AxEnv(model_path=base_model)
    seeds = [seed_base + i for i in range(episodes)]
    try:
        policy.eval()
        argmax = summarize([play_episodes(policy, env, device, seeds, "argmax")])
        sampled = summarize([play_episodes(policy, env, device, seeds, "sampled",
                                           sample_seed=seed_base)])
    finally:
        env.close()
        policy.train()
    return argmax, sampled


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sft-checkpoint", required=True,
                   help="SFT classifier dir (with model.pt) or a model.pt path.")
    p.add_argument("--base-model", default="models/doom-multivec-3ax-5L",
                   help="Encoder dir to build the policy from (config + tokenizer).")
    p.add_argument("--output", default="output/ppo-3ax-vision")

    p.add_argument("--unfreeze-blocks", type=int, default=0,
                   help="0 = fully unfrozen. N>0 = last N layers + final_norm only.")

    # Rollout shape
    p.add_argument("--num-envs", type=int, default=6)
    p.add_argument("--num-steps", type=int, default=384,
                   help="Steps per env per rollout. batch = num_envs * num_steps.")
    p.add_argument("--update-epochs", type=int, default=2)
    p.add_argument("--num-minibatches", type=int, default=16)

    # Optimization (the known-good two-LR setup)
    p.add_argument("--lr", type=float, default=5e-4, help="Heads LR.")
    p.add_argument("--encoder-lr", type=float, default=5e-5,
                   help="Encoder LR (10x smaller protects SFT features).")
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")

    # PPO knobs
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.05)
    p.add_argument("--norm-adv", action="store_true", default=True)

    # Budget
    p.add_argument("--time-budget-s", type=int, default=5400)
    p.add_argument("--max-iterations", type=int, default=10_000)

    # Pre-PPO sanity eval (diagnostics only; seed disjoint from test 10000)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--eval-seed-base", type=int, default=SEED_INLOOP_EVAL)
    p.add_argument("--skip-pre-eval", action="store_true")

    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--seed", type=int, default=SEED_ROLLOUT)
    args = p.parse_args()

    device = pick_device(args.device, parallel=False)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.output, exist_ok=True)

    # --- Phase 1: build policy + load SFT weights -----------------------------
    unfreeze_desc = ("fully unfrozen" if args.unfreeze_blocks == 0
                     else f"last {args.unfreeze_blocks} block(s) + final_norm")
    print(f"=== Phase 1: Build policy ({unfreeze_desc}) + load SFT  [device={device}] ===")
    print(f"  Encoder: {args.base_model}")
    print(f"  SFT ckpt: {args.sft_checkpoint}")
    policy = MultiDiscrete3AxPolicy(
        sft_model_path=args.base_model, unfreeze_blocks=args.unfreeze_blocks).to(device)
    load_sft_into_policy(policy, args.sft_checkpoint, device)
    n_total = sum(q.numel() for q in policy.parameters())
    n_train = sum(q.numel() for q in policy.parameters() if q.requires_grad)
    print(f"  Trainable: {n_train:,} / {n_total:,} ({100 * n_train / n_total:.1f}%)")

    # --- Phase 2: pre-PPO sanity eval ----------------------------------------
    if not args.skip_pre_eval:
        print(f"\n=== Phase 2: Pre-PPO eval ({args.eval_episodes} eps, "
              f"seed_base={args.eval_seed_base}) ===")
        argmax_m, sampled_m = pre_ppo_eval(
            policy, device, args.base_model, args.eval_episodes, args.eval_seed_base)
        print(fmt_summary("argmax ", argmax_m))
        print(fmt_summary("sampled", sampled_m))

    # --- Phase 3: vec env + optimizer ----------------------------------------
    print(f"\n=== Phase 3: Spawning {args.num_envs} VizDoom envs ===")
    envs = gym.vector.AsyncVectorEnv(
        [make_env_3ax(args.base_model) for _ in range(args.num_envs)],
        context="spawn",                       # safe with torch/MPS; works on Linux too
        autoreset_mode=AutoresetMode.SAME_STEP,  # classic CleanRL rollout semantics
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": policy.encoder_trainable_params(), "lr": args.encoder_lr},
            {"params": policy.head_trainable_params(), "lr": args.lr},
        ],
        eps=1e-5,
    )
    print(f"  Optimizer: AdamW two-LR (encoder={args.encoder_lr}, heads={args.lr})")

    # --- Phase 4: PPO loop ---------------------------------------------------
    print(f"\n=== Phase 4: PPO (budget {args.time_budget_s}s, autocast={'bf16' if args.bf16 and device.type=='cuda' else 'off'}) ===")
    obs_buf = torch.zeros(args.num_steps, args.num_envs, 2, MAX_LEN,
                          dtype=torch.long, device=device)
    actions_buf = torch.zeros(args.num_steps, args.num_envs, 3,
                              dtype=torch.long, device=device)
    logprobs_buf = torch.zeros(args.num_steps, args.num_envs, device=device)
    rewards_buf = torch.zeros(args.num_steps, args.num_envs, device=device)
    dones_buf = torch.zeros(args.num_steps, args.num_envs, device=device)
    values_buf = torch.zeros(args.num_steps, args.num_envs, device=device)

    next_obs_np, _ = envs.reset(seed=args.seed)
    next_obs = torch.from_numpy(np.asarray(next_obs_np)).long().to(device)
    next_done = torch.zeros(args.num_envs, device=device)

    train_start = time.time()
    global_step = 0
    iteration = 0
    ret_window = deque(maxlen=50)
    snapshots = []

    while True:
        elapsed = time.time() - train_start
        if elapsed > args.time_budget_s:
            print(f"\n  Time budget reached after {iteration} iterations.")
            break
        if iteration >= args.max_iterations:
            print("\n  Max iterations reached.")
            break
        iteration += 1
        it_start = time.time()

        # --- Rollout ---
        for step in range(args.num_steps):
            global_step += args.num_envs
            obs_buf[step] = next_obs
            dones_buf[step] = next_done
            with torch.no_grad(), amp_ctx(device, args.bf16):
                action, logprob, _, value = policy.get_action_and_value(next_obs)
            actions_buf[step] = action
            logprobs_buf[step] = logprob.float()
            values_buf[step] = value.float()

            action_np = action.cpu().numpy().astype(np.int32)
            next_obs_np, reward, term, trunc, infos = envs.step(action_np)
            done = np.logical_or(term, trunc)
            rewards_buf[step] = torch.from_numpy(reward).float().to(device)
            next_obs = torch.from_numpy(np.asarray(next_obs_np)).long().to(device)
            next_done = torch.from_numpy(done.astype(np.float32)).to(device)
            try:
                collect_episode_returns(infos, ret_window)
            except Exception:
                pass

        # --- GAE ---
        with torch.no_grad(), amp_ctx(device, args.bf16):
            next_value = policy.get_value(next_obs).float()
        advantages = torch.zeros_like(rewards_buf)
        lastgaelam = torch.zeros(args.num_envs, device=device)
        for t in reversed(range(args.num_steps)):
            if t == args.num_steps - 1:
                nextnonterminal = 1.0 - next_done
                nextvalues = next_value
            else:
                nextnonterminal = 1.0 - dones_buf[t + 1]
                nextvalues = values_buf[t + 1]
            delta = rewards_buf[t] + args.gamma * nextvalues * nextnonterminal - values_buf[t]
            advantages[t] = lastgaelam = (
                delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam)
        returns = advantages + values_buf

        # --- Flatten ---
        b_obs = obs_buf.reshape(-1, 2, MAX_LEN)
        b_actions = actions_buf.reshape(-1, 3)
        b_logprobs = logprobs_buf.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)

        batch_size = args.num_envs * args.num_steps
        minibatch_size = batch_size // args.num_minibatches

        # --- PPO update ---
        b_inds = np.arange(batch_size)
        clipfracs, pg_losses, v_losses, ent_losses = [], [], [], []
        approx_kl = 0.0
        epochs_run = 0
        kl_early_stopped = False
        grad_norm = torch.tensor(0.0)
        for epoch in range(args.update_epochs):
            np.random.shuffle(b_inds)
            for start in range(0, batch_size, minibatch_size):
                mb_inds = b_inds[start:start + minibatch_size]
                with amp_ctx(device, args.bf16):
                    _, newlogprob, entropy, newvalue = policy.get_action_and_value(
                        b_obs[mb_inds], action=b_actions[mb_inds])
                logratio = newlogprob.float() - b_logprobs[mb_inds]
                ratio = logratio.exp()
                with torch.no_grad():
                    approx_kl = ((ratio - 1) - logratio).mean().item()
                    clipfracs.append(((ratio - 1.0).abs() > args.clip_coef).float().mean().item())

                mb_adv = b_advantages[mb_inds]
                if args.norm_adv:
                    mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                v_loss = 0.5 * ((newvalue.float() - b_returns[mb_inds]) ** 2).mean()
                ent_loss = entropy.float().mean()

                loss = pg_loss - args.ent_coef * ent_loss + v_loss * args.vf_coef
                optimizer.zero_grad()
                loss.backward()
                grad_norm = nn.utils.clip_grad_norm_(
                    [q for q in policy.parameters() if q.requires_grad], args.max_grad_norm)
                optimizer.step()

                pg_losses.append(pg_loss.item())
                v_losses.append(v_loss.item())
                ent_losses.append(ent_loss.item())
            epochs_run += 1
            if args.target_kl is not None and approx_kl > args.target_kl:
                kl_early_stopped = True
                break

        dt = time.time() - it_start
        recent_mean = float(np.mean(ret_window)) if ret_window else float("nan")

        # --- Snapshot every iteration (crash-safe manifest) ---
        snap_path = os.path.join(args.output, f"policy_iter{iteration}.pt")
        torch.save({k: v.detach().cpu().clone() for k, v in policy.state_dict().items()},
                   snap_path)
        snapshots.append({"iter": iteration, "path": os.path.basename(snap_path)})
        write_manifest(args, snapshots)

        kl_marker = "!" if kl_early_stopped else " "
        print(
            f"it {iteration:4d} ({dt:5.1f}s, total {elapsed:6.1f}s, steps={global_step:7d})  "
            f"recent_ep_ret={recent_mean:5.2f} (n={len(ret_window)})  "
            f"pg={np.mean(pg_losses):+.4f}  v={np.mean(v_losses):.4f}  "
            f"ent={np.mean(ent_losses):.3f}  kl={approx_kl:.4f}{kl_marker} "
            f"clip={np.mean(clipfracs):.3f}  gn={float(grad_norm):.3f}  "
            f"ep={epochs_run}/{args.update_epochs}", flush=True)

    try:
        envs.close()
    except Exception:
        pass

    print("\n=== Training done ===")
    print(f"  iterations:        {iteration}")
    print(f"  global steps:      {global_step:,}")
    print(f"  snapshots written: {len(snapshots)}  (see {args.output}/manifest.json)")
    print(f"\nNext: pick the best snapshot offline (selection seed {SEED_SELECTION}):")
    print(f"  python scripts/eval_ppo_snapshots.py --output-dir {args.output}")


if __name__ == "__main__":
    main()
