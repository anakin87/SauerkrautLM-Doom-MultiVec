"""
PPO-refine the conv-stem SFT policy on vision-only defend_the_center.

Hand-rolled CleanRL-style PPO (GAE, clipped surrogate, KL early-stop). Same recipe
that beat the published baseline on the ASCII pipeline: two-LR AdamW (encoder 5e-5 /
heads 5e-4), gamma 0.99, gae_lambda 0.95, clip 0.2, ent 0.01, vf 0.5, target_kl 0.05.

Default freeze recipe: `--unfreeze-blocks 1` (the winning ASCII recipe — freeze the
front-end + lower blocks so the weak vision-only reward can't drift the SFT features;
train the top block + heads). The conv stem is treated as front-end and frozen with
the lower blocks; pass `--train-stem` to instead fine-tune it at the encoder LR (the
future2 A/B).

Every iteration snapshots to disk + manifest.json (crash-safe); pick the best offline
with select_ppo_snapshots.py.

Usage:
    python cnn_no_fwd/scripts/train_ppo.py \\
        --base-model     models/doom-cnn-4L \\
        --sft-checkpoint output/cnn-sft/best \\
        --output         output/cnn-ppo
"""

import os
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")

import argparse
import contextlib
import json
import re
import sys
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))   # cnn_no_fwd/scripts
CNN = os.path.dirname(HERE)                          # cnn_no_fwd
sys.path.insert(0, CNN)
sys.path.insert(0, HERE)

import gymnasium as gym
from gymnasium.vector import AutoresetMode

from config import OBS_LEN, SEED_ROLLOUT, SEED_INLOOP_EVAL, SEED_SELECTION
from ppo_core import (
    DefendCenterConvStemEnv, make_env, ConvStemPolicy, load_sft_into_policy,
    play_episodes, summarize, fmt_summary, pick_device,
)


def amp_ctx(device, bf16):
    if bf16 and device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def write_manifest(args, snapshots):
    with open(os.path.join(args.output, "manifest.json"), "w") as f:
        json.dump({
            "base_model": args.base_model,
            "sft_checkpoint": args.sft_checkpoint,
            "resume_from": args.resume_from,
            "unfreeze_blocks": args.unfreeze_blocks,
            "train_stem": args.train_stem,
            "snapshots": [{"iter": s["iter"], "path": s["path"]} for s in snapshots],
        }, f, indent=2)


def pre_ppo_eval(policy, device, episodes, seed_base):
    env = DefendCenterConvStemEnv()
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
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sft-checkpoint", default=None,
                   help="SFT dir (with model.pt) or a model.pt path. Required unless --resume-from.")
    p.add_argument("--base-model", default="models/doom-cnn-4L",
                   help="Encoder dir to build the policy from (config).")
    p.add_argument("--output", default="output/cnn-ppo")

    p.add_argument("--resume-from", default=None,
                   help="PPO policy snapshot (.pt) to continue from (loads full policy).")
    p.add_argument("--resume-iter", type=int, default=None)
    p.add_argument("--resume-optimizer", default=None)

    p.add_argument("--unfreeze-blocks", type=int, default=1,
                   help="0 = fully unfrozen. N>0 = last N layers + final_norm only "
                        "(default 1 = the winning ASCII recipe).")
    p.add_argument("--train-stem", action="store_true",
                   help="Also fine-tune the conv stem at the encoder LR (future2 A/B). "
                        "Default: stem frozen when --unfreeze-blocks>0.")

    p.add_argument("--num-envs", type=int, default=6)
    p.add_argument("--num-steps", type=int, default=256,
                   help="Steps per env per rollout. batch = num_envs * num_steps. "
                        "Image obs are large (uint8); 256x6 obs buffer ~= 221MB.")
    p.add_argument("--update-epochs", type=int, default=2)
    p.add_argument("--num-minibatches", type=int, default=16)

    p.add_argument("--lr", type=float, default=5e-4, help="Heads LR.")
    p.add_argument("--encoder-lr", type=float, default=5e-5,
                   help="Encoder (+ stem, if --train-stem) LR.")
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--no-bf16", dest="bf16", action="store_false")

    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-coef", type=float, default=0.2)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--target-kl", type=float, default=0.05)
    p.add_argument("--norm-adv", action="store_true", default=True)
    # Reward shaping (training only; 0.0 = off). Per-point penalty for losing AMMO2
    # (≈ per shot fired) / HEALTH across a step. Decision metric stays argmax frags.
    p.add_argument("--shape-ammo", type=float, default=0.0,
                   help="Penalty per AMMO2 point lost per step (≈ per shot). 0 = off.")
    p.add_argument("--shape-health", type=float, default=0.0,
                   help="Penalty per HEALTH point lost per step. 0 = off.")
    p.add_argument("--shape-miss", type=float, default=0.0,
                   help="Penalty per WASTED bullet (fired but no HITCOUNT increase) per step. "
                        "Miss-only variant of --shape-ammo; productive shots are free. 0 = off.")

    p.add_argument("--time-budget-s", type=int, default=5400)
    p.add_argument("--max-iterations", type=int, default=10_000)

    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--eval-seed-base", type=int, default=SEED_INLOOP_EVAL)
    p.add_argument("--skip-pre-eval", action="store_true")

    p.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--seed", type=int, default=SEED_ROLLOUT)
    args = p.parse_args()
    if not args.sft_checkpoint and not args.resume_from:
        p.error("provide --sft-checkpoint (start from SFT) or --resume-from (continue a PPO run)")

    device = pick_device(args.device, parallel=False)
    np.random.seed(args.seed); torch.manual_seed(args.seed)
    os.makedirs(args.output, exist_ok=True)

    unfreeze_desc = ("fully unfrozen" if args.unfreeze_blocks == 0
                     else f"last {args.unfreeze_blocks} block(s) + final_norm"
                          f"{' + stem' if args.train_stem else ' (stem frozen)'}")
    print(f"=== Phase 1: Build policy ({unfreeze_desc})  [device={device}] ===")
    policy = ConvStemPolicy(args.base_model, unfreeze_blocks=args.unfreeze_blocks,
                            train_stem=args.train_stem).to(device)
    if args.resume_from:
        if args.resume_iter is not None:
            resume_iter = args.resume_iter
        else:
            m = re.search(r"policy_iter(\d+)\.pt$", os.path.basename(args.resume_from))
            resume_iter = int(m.group(1)) if m else 0
        policy.load_state_dict(
            torch.load(args.resume_from, map_location=device, weights_only=True))
        print(f"  Resumed FULL policy from {args.resume_from}; continuing from iter {resume_iter}")
    else:
        resume_iter = 0
        print(f"  SFT ckpt: {args.sft_checkpoint}")
        load_sft_into_policy(policy, args.sft_checkpoint, device)
    n_total = sum(q.numel() for q in policy.parameters())
    n_train = sum(q.numel() for q in policy.parameters() if q.requires_grad)
    print(f"  Trainable: {n_train:,} / {n_total:,} ({100 * n_train / n_total:.1f}%)")

    if not args.skip_pre_eval:
        print(f"\n=== Phase 2: Pre-PPO eval ({args.eval_episodes} eps, "
              f"seed_base={args.eval_seed_base}) ===")
        argmax_m, sampled_m = pre_ppo_eval(
            policy, device, args.eval_episodes, args.eval_seed_base)
        print(fmt_summary("argmax ", argmax_m))
        print(fmt_summary("sampled", sampled_m))

    shaping_desc = (f"  reward shaping: ammo={args.shape_ammo} miss={args.shape_miss} "
                    f"health={args.shape_health}"
                    if (args.shape_ammo or args.shape_health or args.shape_miss)
                    else "  reward shaping: off")
    print(f"\n=== Phase 3: Spawning {args.num_envs} VizDoom envs ===\n{shaping_desc}")
    envs = gym.vector.AsyncVectorEnv(
        [make_env(shape_ammo=args.shape_ammo, shape_health=args.shape_health,
                  shape_miss=args.shape_miss)
         for _ in range(args.num_envs)],
        context="spawn",
        autoreset_mode=AutoresetMode.SAME_STEP,
    )
    optimizer = torch.optim.AdamW(
        [
            {"params": policy.encoder_trainable_params(), "lr": args.encoder_lr},
            {"params": policy.head_trainable_params(), "lr": args.lr},
        ],
        eps=1e-5,
    )
    print(f"  Optimizer: AdamW two-LR (encoder={args.encoder_lr}, heads={args.lr})")
    opt_path = args.resume_optimizer
    if args.resume_from and opt_path is None:
        sibling = os.path.join(os.path.dirname(args.resume_from), "optimizer_latest.pt")
        opt_path = sibling if os.path.isfile(sibling) else None
    if opt_path and os.path.isfile(opt_path):
        optimizer.load_state_dict(
            torch.load(opt_path, map_location=device, weights_only=False))
        print(f"  Restored optimizer state from {opt_path}")

    print(f"\n=== Phase 4: PPO (budget {args.time_budget_s}s, "
          f"autocast={'bf16' if args.bf16 and device.type == 'cuda' else 'off'}) ===")
    obs_buf = torch.zeros(args.num_steps, args.num_envs, OBS_LEN,
                          dtype=torch.uint8, device=device)
    actions_buf = torch.zeros(args.num_steps, args.num_envs, 2, dtype=torch.long, device=device)
    logprobs_buf = torch.zeros(args.num_steps, args.num_envs, device=device)
    rewards_buf = torch.zeros(args.num_steps, args.num_envs, device=device)
    dones_buf = torch.zeros(args.num_steps, args.num_envs, device=device)
    values_buf = torch.zeros(args.num_steps, args.num_envs, device=device)

    next_obs_np, _ = envs.reset(seed=args.seed)
    next_obs = torch.from_numpy(np.asarray(next_obs_np)).to(torch.uint8).to(device)
    next_done = torch.zeros(args.num_envs, device=device)

    train_start = time.time()
    global_step = resume_iter * args.num_envs * args.num_steps
    iteration = resume_iter
    ret_window = deque(maxlen=50)
    ep_ret_acc = np.zeros(args.num_envs, dtype=np.float64)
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
            next_obs = torch.from_numpy(np.asarray(next_obs_np)).to(torch.uint8).to(device)
            next_done = torch.from_numpy(done.astype(np.float32)).to(device)
            ep_ret_acc += reward
            for j in range(args.num_envs):
                if done[j]:
                    ret_window.append(float(ep_ret_acc[j]))
                    ep_ret_acc[j] = 0.0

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

        b_obs = obs_buf.reshape(-1, OBS_LEN)
        b_actions = actions_buf.reshape(-1, 2)
        b_logprobs = logprobs_buf.reshape(-1)
        b_advantages = advantages.reshape(-1)
        b_returns = returns.reshape(-1)

        batch_size = args.num_envs * args.num_steps
        minibatch_size = batch_size // args.num_minibatches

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

        snap_path = os.path.join(args.output, f"policy_iter{iteration}.pt")
        torch.save({k: v.detach().cpu().clone() for k, v in policy.state_dict().items()},
                   snap_path)
        snapshots.append({"iter": iteration, "path": os.path.basename(snap_path)})
        write_manifest(args, snapshots)
        torch.save(optimizer.state_dict(), os.path.join(args.output, "optimizer_latest.pt"))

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
    print(f"  iterations: {iteration}   snapshots: {len(snapshots)}")
    print(f"\nNext: pick the best snapshot offline (selection seed {SEED_SELECTION}):")
    print(f"  python cnn_no_fwd/scripts/select_ppo_snapshots.py --output-dir {args.output}")


if __name__ == "__main__":
    main()
