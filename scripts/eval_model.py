"""
Evaluate a trained 3-axis BC model IN-GAME (frags over a held-out seed set).

Counterpart to `eval_oracle.py`: same scenario, same held-out seeds (10000+),
same vision-only observation — but the game is driven by the MODEL, not the
scripted oracle. So the two numbers are directly comparable: oracle frags = the
demonstrator ceiling, model frags = how much of it the BC policy recovered.

Per frame: screen -> `convert_simple` (vision-only ASCII, no entities, no depth,
identical to how the data was recorded) -> tokenize -> model -> action. The game
is set up via `record_oracle.setup_game`, so screen format / resolution / button
order match the recording conditions exactly (no train/serve skew).

Action decoding (MultiDiscrete([3,2,2])) — methodology from doom-private's
`eval_bc_3ax.py`: all three axes are decoded the SAME way (no per-axis special
casing):
  --mode argmax : turn/shoot/fwd = argmax(logits)        (greedy)
  --mode sampled: turn/shoot/fwd ~ Categorical(logits)   (stochastic policy)
  --mode both   : run both, print both (default)
  buttons = [ATTACK=shoot, MOVE_FORWARD=fwd, TURN_LEFT=turn==0, TURN_RIGHT=turn==2]

Whether argmax or sampled scores higher depends on the regime: if a head is so
imbalanced that argmax never fires it, sampling wins; if the heads are healthy,
argmax is the cleaner policy and sampling just injects noise. Run both and see.

Parallelism (inspired by doom-private's `eval_bc_3ax.py`): with --workers > 1 the
seeds are split into chunks and each chunk runs in its own subprocess with its own
DoomGame + model copy (VizDoom is one instance per process; threads can't help —
GIL). Numbers are identical to single-process: each episode reseeds torch as
`--seed + episode_seed`, so sampling is reproducible and INDEPENDENT of worker
count. Parallel workers default to CPU (N processes on one GPU/MPS contend; the
1.3M encoder is tiny and env-stepping dominates anyway).

Usage:
  python scripts/eval_model.py --ckpt output/3ax-vision-bs128-40ep/best
  python scripts/eval_model.py --ckpt output/.../best --episodes 100 --workers 10
  python scripts/eval_model.py --ckpt output/.../best --mode sampled --workers 8
"""

import argparse
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
import vizdoom

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
sys.path.insert(0, os.path.dirname(__file__))

from record_oracle import setup_game, TICS_PER_SECOND  # identical game config as recording
from create_model_3ax import DoomMultiVec3AxClassifier
from doom_multivec.ascii.converter import AsciiConverter


def pick_device(device_arg, parallel):
    """Resolve the eval device. 'auto' -> cuda/mps/cpu single-process, but CPU
    for the parallel path (avoid N processes contending on one accelerator)."""
    if device_arg != 'auto':
        return torch.device(device_arg)
    if parallel:
        return torch.device('cpu')
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_model(ckpt_dir, device):
    """Load the trained 3-axis classifier from a train_classifier_3ax checkpoint.

    The checkpoint dir holds the encoder (save_pretrained) + the full classifier
    state_dict (model.pt). Build the wrapper around the saved encoder, then
    overwrite every weight (encoder + attn pool + 3 heads) with the trained ones.
    """
    model = DoomMultiVec3AxClassifier(ckpt_dir)
    state = torch.load(os.path.join(ckpt_dir, 'model.pt'), map_location=device)
    model.load_state_dict(state)            # strict: keys must match exactly
    model.to(device).eval()
    return model


def _decode(out, mode):
    """Decode one axis-triplet from the head logits. `mode` in {argmax, sampled};
    ALL THREE axes use the same rule (no forward special-casing)."""
    if mode == 'argmax':
        return (int(out['turn_logits'].argmax(-1)),
                int(out['shoot_logits'].argmax(-1)),
                int(out['fwd_logits'].argmax(-1)))
    return (int(torch.distributions.Categorical(logits=out['turn_logits']).sample()),
            int(torch.distributions.Categorical(logits=out['shoot_logits']).sample()),
            int(torch.distributions.Categorical(logits=out['fwd_logits']).sample()))


@torch.no_grad()
def run_episodes(game, model, tok, converter, device, frame_skip, seeds, mode,
                 max_len, sample_seed):
    """Core loop over `seeds` (in-process). Returns raw pieces so the single- and
    multi-process paths share the exact same aggregation."""
    kills, surv_tics, dead = [], [], []
    n_frames = 0
    turn_counts = np.zeros(3, dtype=np.int64)
    shoot_presses = fwd_presses = 0
    for s in seeds:
        # Reseed per episode so sampled actions are reproducible AND independent of
        # how seeds get chunked across workers. No-op for argmax.
        torch.manual_seed(sample_seed + s)
        game.set_seed(s)
        game.new_episode()
        while not game.is_episode_finished():
            st = game.get_state()
            if st is None:
                break
            ascii_text = converter.convert_simple(st.screen_buffer)
            enc = tok(ascii_text, max_length=max_len, padding='max_length',
                      truncation=True, return_tensors='pt')
            out = model(enc['input_ids'].to(device), enc['attention_mask'].to(device))
            turn, shoot, fwd = _decode(out, mode)
            game.make_action([bool(shoot), bool(fwd), turn == 0, turn == 2], frame_skip)
            n_frames += 1
            turn_counts[turn] += 1
            shoot_presses += shoot
            fwd_presses += fwd
        kills.append(game.get_game_variable(vizdoom.GameVariable.KILLCOUNT))
        dead.append(bool(game.is_player_dead()))
        try:
            surv_tics.append(int(game.get_episode_time()))
        except Exception:
            surv_tics.append(0)
    return kills, surv_tics, dead, turn_counts, shoot_presses, fwd_presses, n_frames


def _worker(payload):
    """Subprocess entry: build a private game + model, run one slice of seeds.

    Runs under the 'spawn' start method, so this module is re-imported fresh in the
    child (top-level imports + sys.path are already set up). Everything heavy
    (DoomGame, model) is created here, per process; only picklable args cross in.
    """
    (ckpt, scenario, seeds, mode, frame_skip, max_len, device_str, sample_seed) = payload
    device = torch.device(device_str)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(ckpt)
    model = load_model(ckpt, device)
    converter = AsciiConverter()
    game = setup_game(scenario)
    try:
        return run_episodes(game, model, tok, converter, device, frame_skip,
                            seeds, mode, max_len, sample_seed)
    finally:
        game.close()


def _aggregate(parts):
    """Merge per-chunk raw pieces into (kills, surv, dead, stats)."""
    kills, surv, dead = [], [], []
    turn_counts = np.zeros(3, dtype=np.int64)
    shoot = fwd = frames = 0
    for (k, sv, d, tc, sh, fw, nf) in parts:
        kills += list(k); surv += list(sv); dead += list(d)
        turn_counts += tc; shoot += sh; fwd += fw; frames += nf
    stats = {
        'frames': frames,
        'turn': turn_counts / max(frames, 1),
        'shoot': shoot / max(frames, 1),
        'fwd': fwd / max(frames, 1),
    }
    return (np.array(kills, dtype=float),
            np.array(surv, dtype=float),
            np.array(dead, dtype=bool),
            stats)


def evaluate(ckpt, scenario, seeds, mode, frame_skip, max_len, device_str,
             sample_seed, workers):
    """Run `seeds` either in-process (workers<=1) or across `workers` subprocesses."""
    if workers <= 1:
        from transformers import AutoTokenizer
        device = torch.device(device_str)
        tok = AutoTokenizer.from_pretrained(ckpt)
        model = load_model(ckpt, device)
        converter = AsciiConverter()
        game = setup_game(scenario)
        try:
            parts = [run_episodes(game, model, tok, converter, device, frame_skip,
                                  seeds, mode, max_len, sample_seed)]
        finally:
            game.close()
        return _aggregate(parts)

    n = min(workers, len(seeds))
    chunk = (len(seeds) + n - 1) // n
    chunks = [seeds[i:i + chunk] for i in range(0, len(seeds), chunk)]
    payloads = [(ckpt, scenario, c, mode, frame_skip, max_len, device_str, sample_seed)
                for c in chunks]
    ctx = mp.get_context('spawn')   # fork is unsafe with torch/MPS; spawn works everywhere
    with ProcessPoolExecutor(max_workers=len(chunks), mp_context=ctx) as ex:
        parts = list(ex.map(_worker, payloads))
    return _aggregate(parts)


def report(mode, k, surv, dead, stats, elapsed):
    surv_s = surv / TICS_PER_SECOND
    print(f"\n[{mode}] frags/episode over {len(k)} eps  ({elapsed:.1f}s):")
    print(f"  mean={k.mean():.2f}  std={k.std():.2f}  min={k.min():.0f}  "
          f"max={k.max():.0f}  median={np.median(k):.1f}")
    print(f"  survival mean={surv_s.mean():.1f}s  died {int(dead.sum())}/{len(dead)} "
          f"({dead.mean()*100:.0f}%)")
    print(f"  policy actions ({stats['frames']:,} frames): "
          f"turn L/N/R={stats['turn'][0]:.3f}/{stats['turn'][1]:.3f}/{stats['turn'][2]:.3f}  "
          f"shoot={stats['shoot']:.3f}  fwd={stats['fwd']:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', default='output/3ax-vision-bs128-40ep/best',
                    help='Trained checkpoint dir (train_classifier_3ax best/ or final/).')
    ap.add_argument('--scenario', default='defend_the_center')
    ap.add_argument('--episodes', type=int, default=100)
    ap.add_argument('--seed-base', type=int, default=10000,
                    help='Eval seeds are seed_base..seed_base+episodes-1. Default 10000 '
                         'matches eval_oracle and stays disjoint from recording (0+).')
    ap.add_argument('--frame-skip', type=int, default=4)
    ap.add_argument('--mode', default='both', choices=['argmax', 'sampled', 'both'],
                    help="Action decoding for ALL axes. 'both' (default) runs each.")
    ap.add_argument('--workers', type=int, default=1,
                    help='Parallel subprocess workers (1 = single-process). Each worker '
                         'runs a seed-chunk with its own game+model; numbers are identical '
                         'to single-process.')
    ap.add_argument('--device', default='auto', choices=['auto', 'cpu', 'mps', 'cuda'],
                    help="'auto': cuda/mps/cpu single-process, but CPU when --workers>1 "
                         "(parallel accelerator contention). Override to force a device.")
    ap.add_argument('--max-length', type=int, default=1100)
    ap.add_argument('--seed', type=int, default=42,
                    help='Base RNG seed for sampled mode; each episode uses seed+episode_seed.')
    args = ap.parse_args()

    device = pick_device(args.device, parallel=args.workers > 1)
    seeds = [args.seed_base + i for i in range(args.episodes)]
    print(f"Evaluating MODEL {args.ckpt} on {args.scenario}: {args.episodes} eps, "
          f"seeds {seeds[0]}..{seeds[-1]} (held-out), device={device.type}, "
          f"workers={args.workers}, mode={args.mode}")

    modes = ['argmax', 'sampled'] if args.mode == 'both' else [args.mode]
    for mode in modes:
        t0 = time.time()
        k, surv, dead, stats = evaluate(
            args.ckpt, args.scenario, seeds, mode, args.frame_skip,
            args.max_length, device.type, args.seed, args.workers)
        report(mode, k, surv, dead, stats, time.time() - t0)

    print(f"\nOracle ceiling on the same seeds:")
    print(f"  python scripts/eval_oracle.py --episodes {args.episodes} "
          f"--seed-base {args.seed_base} --forward-prob 0.4")


if __name__ == '__main__':
    main()
