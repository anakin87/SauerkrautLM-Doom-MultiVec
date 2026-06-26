"""
Train the DOOM MultiVec 3-Axis Classifier (full FT).

Wraps a fresh encoder (from `create_model_3ax.py`) with three independent
classification heads (turn[3], shoot[2], forward[2]) and trains end-to-end
on a dataset with explicit per-axis label columns.

This is the simplified hard-label pipeline: the dataset must carry explicit
`turn` (0=L / 1=none / 2=R), `shoot` (0/1) and `forward` (0/1) columns, as
emitted by `record_oracle.py`. There is no soft-score / threshold decoding
and no `--soft-labels` mode — train directly on the recorded labels. (This
means the legacy soft-`scores` 31k dataset is NOT consumable here.)

Loss is the equal-weight sum of three cross-entropy losses.

Default hyperparameters follow the SauerkrautLM-Doom-MultiVec paper:
AdamW, cosine LR schedule with 500 warmup steps, batch size 32, LR 3e-4,
50 epochs, bf16 mixed precision, 90/10 train/val split, save the checkpoint
with highest joint (all-3-axes) validation accuracy.

Usage:
  python scripts/train_classifier_3ax.py --data data/oracle-demos --bf16
  python scripts/train_classifier_3ax.py --data data/oracle-demos --bf16 --auto-shoot-weight
"""

import argparse
import os
import shutil
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from create_model_3ax import DoomMultiVec3AxClassifier  # noqa: E402


# =============================================================================
# Dataset: explicit per-axis labels (turn / shoot / forward)
# =============================================================================

class DoomFrame3AxDataset(Dataset):
    """Dataset of (tokenized_frame, 3-axis hard labels) pairs.

    Requires explicit integer label columns `turn` (0=L/1=none/2=R),
    `shoot` (0/1) and `forward` (0/1). Supports both pre-tokenized
    (`input_ids` present) and raw-text (`text` present, tokenized on the
    fly) datasets.
    """

    REQUIRED_LABELS = ('turn', 'shoot', 'forward')

    def __init__(self, data_path, tokenizer=None, max_length=1100):
        from datasets import load_from_disk
        if os.path.isdir(data_path):
            print(f"  Loading local dataset from {data_path}")
            raw = load_from_disk(data_path)
        else:
            # Treat as a HuggingFace Hub repo id.
            from huggingface_hub import snapshot_download
            print(f"  Downloading HF dataset {data_path} (cached on subsequent runs)...")
            cached = snapshot_download(repo_id=data_path, repo_type='dataset')
            raw = load_from_disk(cached)

        missing = [c for c in self.REQUIRED_LABELS if c not in raw.column_names]
        if missing:
            raise ValueError(
                f"Dataset {data_path} is missing required label column(s) {missing}. "
                f"This trainer expects explicit turn/shoot/forward labels "
                f"(see record_oracle.py); the legacy soft-`scores` schema is not "
                f"supported. Found columns: {raw.column_names}"
            )

        self.turn = raw['turn']
        self.shoot = raw['shoot']
        self.forward_ = raw['forward']

        if 'input_ids' in raw.column_names:
            self.pretokenized = True
            self.input_ids = raw['input_ids']
            self.attention_mask = raw['attention_mask']
            self.has_depth = 'depth_ids' in raw.column_names
            if self.has_depth:
                self.depth_ids = raw['depth_ids']
                print(f"  Using pre-tokenized data with DEPTH (fast)")
            else:
                print(f"  Using pre-tokenized data (fast, no depth)")
        else:
            self.pretokenized = False
            self.texts = raw['text']
            self.tokenizer = tokenizer
            self.max_length = max_length
            print(f"  Using raw text data (tokenizing on-the-fly)")

    def __len__(self):
        return len(self.turn)

    def label_distribution(self):
        turn = np.asarray(self.turn)
        shoot = np.asarray(self.shoot)
        fwd = np.asarray(self.forward_)
        return {
            'turn_L': float((turn == 0).mean()),
            'turn_N': float((turn == 1).mean()),
            'turn_R': float((turn == 2).mean()),
            'shoot':  float((shoot == 1).mean()),
            'fwd':    float((fwd == 1).mean()),
        }

    def __getitem__(self, idx):
        labels = {
            'turn_label': torch.tensor(int(self.turn[idx]), dtype=torch.long),
            'shoot_label': torch.tensor(int(self.shoot[idx]), dtype=torch.long),
            'fwd_label': torch.tensor(int(self.forward_[idx]), dtype=torch.long),
        }

        if self.pretokenized:
            item = {
                'input_ids': torch.tensor(self.input_ids[idx], dtype=torch.long),
                'attention_mask': torch.tensor(self.attention_mask[idx], dtype=torch.long),
                **labels,
            }
            if self.has_depth:
                item['depth_ids'] = torch.tensor(self.depth_ids[idx], dtype=torch.long)
            return item

        encoded = self.tokenizer(
            self.texts[idx],
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt',
        )
        return {
            'input_ids': encoded['input_ids'].squeeze(0),
            'attention_mask': encoded['attention_mask'].squeeze(0),
            **labels,
        }


# =============================================================================
# Eval: per-axis argmax accuracy
# =============================================================================

def evaluate(model, dataloader, device, bf16=False):
    model.eval()
    correct_t = correct_s = correct_f = 0
    correct_all = 0
    total = 0
    autocast_dtype = torch.bfloat16 if bf16 else torch.float32
    amp_device = device.type
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            depth_ids = batch['depth_ids'].to(device) if 'depth_ids' in batch else None
            turn_l = batch['turn_label'].to(device)
            shoot_l = batch['shoot_label'].to(device)
            fwd_l = batch['fwd_label'].to(device)

            with torch.amp.autocast(amp_device, dtype=autocast_dtype, enabled=bf16):
                result = model(input_ids, attention_mask, depth_ids=depth_ids)
            pred_t = result['turn_logits'].argmax(-1)
            pred_s = result['shoot_logits'].argmax(-1)
            pred_f = result['fwd_logits'].argmax(-1)

            ok_t = (pred_t == turn_l)
            ok_s = (pred_s == shoot_l)
            ok_f = (pred_f == fwd_l)
            correct_t += ok_t.sum().item()
            correct_s += ok_s.sum().item()
            correct_f += ok_f.sum().item()
            correct_all += (ok_t & ok_s & ok_f).sum().item()
            total += turn_l.size(0)

    acc_t = correct_t / total if total > 0 else 0.0
    acc_s = correct_s / total if total > 0 else 0.0
    acc_f = correct_f / total if total > 0 else 0.0
    acc_all = correct_all / total if total > 0 else 0.0
    print(f"\n  Eval: {total} samples  |  "
          f"turn={acc_t:.3f}  shoot={acc_s:.3f}  fwd={acc_f:.3f}  "
          f"all3={acc_all:.3f}")
    model.train()
    return {'turn': acc_t, 'shoot': acc_s, 'fwd': acc_f, 'all3': acc_all}


# =============================================================================
# Main
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Train DOOM MultiVec 3-Axis Classifier (full FT)")
    parser.add_argument('--model', default='models/doom-multivec-3ax-5L',
                        help='Encoder dir (output of scripts/create_model_3ax.py)')
    parser.add_argument('--data', default='data/oracle-demos',
                        help='Local path (load_from_disk) OR HuggingFace Hub repo id. '
                             'Must carry explicit turn/shoot/forward columns '
                             '(e.g. the output of record_oracle.py).')
    parser.add_argument('--output', default='output/classifier-3ax-v1')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Paper: 50.')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Paper: 32.')
    parser.add_argument('--lr', type=float, default=3e-4,
                        help='Paper: 3e-4.')
    parser.add_argument('--warmup-steps', type=int, default=500,
                        help='Paper: 500.')
    parser.add_argument('--no-warmup', action='store_true',
                        help='Override --warmup-steps to 0. Useful for short '
                             'runs where 500 steps eats most of the budget.')
    parser.add_argument('--constant-lr', action='store_true',
                        help='Disable LR scheduling entirely: hold lr at --lr '
                             'for the full run (no warmup, no cosine decay). '
                             'Useful for short experiments where cosine decay '
                             'is more harmful than helpful.')
    parser.add_argument('--eval-steps', type=int, default=500)
    parser.add_argument('--logging-steps', type=int, default=50)
    parser.add_argument('--shoot-pos-weight', type=float, default=None,
                        help='Class weight for shoot=1 (shoot=0 stays at 1.0). '
                             'Counters the ~93/7 imbalance that otherwise '
                             'gives the head an "always predict no_shoot" '
                             'attractor. Mutually exclusive with --auto-shoot-weight.')
    parser.add_argument('--auto-shoot-weight', action='store_true',
                        help='Set the shoot=1 class weight to (1-p)/p from the '
                             'observed positive rate p. Cannot be combined with '
                             '--shoot-pos-weight.')
    parser.add_argument('--no-bias-init', action='store_true',
                        help='Disable per-head bias init to log(class priors). '
                             'Default behavior is to set bias so softmax(z_init) '
                             '= class priors, which removes the bias-fitting '
                             'transient and lets the encoder receive gradient '
                             'pressure from step 0. Pass this flag for ablation.')
    parser.add_argument('--bf16', action='store_true')
    parser.add_argument('--flash-attn', action='store_true',
                        help='Use Flash Attention 2 (requires GPU + flash-attn package)')
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--max-length', type=int, default=1100)
    parser.add_argument('--num-workers', type=int, default=8)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.no_warmup:
        args.warmup_steps = 0
    if args.shoot_pos_weight is not None and args.auto_shoot_weight:
        sys.exit("ERROR: --shoot-pos-weight and --auto-shoot-weight are mutually exclusive.")

    print("=" * 60)
    print("DOOM MultiVec 3-Axis - Classifier Training (full FT)")
    print("=" * 60)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    amp_device = device.type  # 'cuda' / 'mps' / 'cpu' — passed to torch.amp.autocast
    print(f"  Device: {device}")

    if args.wandb:
        import wandb
        wandb.init(project="doom-multivec", name="classifier-3ax-fullft")

    # Tokenizer (only used for raw-text fallback; pre-tokenized data skips this)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    # Dataset
    print(f"\nLoading data from {args.data}...")
    full_dataset = DoomFrame3AxDataset(args.data, tokenizer, args.max_length)
    print(f"  {len(full_dataset)} samples")
    dist = full_dataset.label_distribution()
    print(f"  Label distribution:")
    print(f"    turn  L/N/R = {dist['turn_L']:.3f} / {dist['turn_N']:.3f} / {dist['turn_R']:.3f}")
    print(f"    shoot yes   = {dist['shoot']:.3f}")
    print(f"    fwd   yes   = {dist['fwd']:.3f}")

    # 90/10 train/val split.
    eval_size = max(1, len(full_dataset) // 10)
    train_size = len(full_dataset) - eval_size
    train_dataset, eval_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, eval_size],
        generator=torch.Generator().manual_seed(args.seed),
    )
    print(f"  Train: {train_size}, Eval: {eval_size}")

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
    )
    eval_loader = DataLoader(
        eval_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # Model
    print(f"\nLoading encoder from {args.model}...")
    model = DoomMultiVec3AxClassifier(
        args.model, use_flash_attn=args.flash_attn,
    ).to(device)

    if args.flash_attn and device.type == 'cuda':
        print("  Enabling Flash Attention 2...")
        model.enable_flash_attn()
        print("  Flash Attention 2 enabled!")

    if not args.no_bias_init:
        # Set head biases so softmax(z_init) = class priors. Removes the
        # bias-fitting transient that absorbs the encoder's gradient signal
        # during the first ~50-100 steps of random-init training. With this,
        # the bias-only minimum is already at init -> the only loss-decreasing
        # direction is input-conditional features. (TF imbalanced-data tutorial
        # / Karpathy's "recipe".)
        with torch.no_grad():
            p_turn = torch.tensor(
                [dist['turn_L'], dist['turn_N'], dist['turn_R']],
                dtype=torch.float32, device=device,
            ).clamp(min=1e-6)
            p_shoot = torch.tensor(
                [1.0 - dist['shoot'], dist['shoot']],
                dtype=torch.float32, device=device,
            ).clamp(min=1e-6)
            p_fwd = torch.tensor(
                [1.0 - dist['fwd'], dist['fwd']],
                dtype=torch.float32, device=device,
            ).clamp(min=1e-6)
            model.turn_head.bias.copy_(torch.log(p_turn))
            model.shoot_head.bias.copy_(torch.log(p_shoot))
            model.forward_head.bias.copy_(torch.log(p_fwd))
        print(f"  Initialized head biases to log(class priors).")

    total_params = sum(p.numel() for p in model.parameters())
    encoder_params = sum(p.numel() for p in model.encoder.parameters())
    head_params = total_params - encoder_params
    print(f"  Encoder: {encoder_params:,} params (full FT — all trainable)")
    print(f"  Heads:   {head_params:,} params (turn[3] + shoot[2] + fwd[2] + attn pool)")
    print(f"  Total:   {total_params:,} params")

    # Optimizer + cosine schedule with warmup (matches original)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = args.warmup_steps
    constant_lr = args.constant_lr

    def get_lr(step):
        if constant_lr:
            return 1.0
        if step < warmup_steps:
            return max(0.01, (step + 1) / warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.01, 0.5 * (1 + np.cos(np.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, get_lr)

    autocast_dtype = torch.bfloat16 if args.bf16 else torch.float32

    # Path to the trust_remote_code modeling file — must be copied alongside
    # every saved checkpoint, otherwise AutoModel.from_pretrained at load
    # time fails with "does not appear to have a file named modeling_doom_hash.py".
    src_modeling_path = os.path.join(args.model, 'modeling_doom_hash.py')
    if not os.path.exists(src_modeling_path):
        # Fall back to the canonical source location.
        src_modeling_path = os.path.join(
            os.path.dirname(__file__), '..', 'src',
            'doom_multivec', 'model', 'modeling_doom_hash.py',
        )

    def _save_ckpt(save_path):
        os.makedirs(save_path, exist_ok=True)
        torch.save(model.state_dict(), os.path.join(save_path, 'model.pt'))
        model.encoder.save_pretrained(save_path)
        tokenizer.save_pretrained(save_path)
        if os.path.exists(src_modeling_path):
            shutil.copy2(src_modeling_path, os.path.join(save_path, 'modeling_doom_hash.py'))

    # Class weights (only the shoot axis — turn/fwd are roughly balanced).
    shoot_weight = None
    if args.auto_shoot_weight:
        p = max(dist['shoot'], 1e-6)
        pos_w = (1.0 - p) / p
    elif args.shoot_pos_weight is not None:
        pos_w = float(args.shoot_pos_weight)
    else:
        pos_w = None
    if pos_w is not None:
        shoot_weight = torch.tensor([1.0, pos_w], dtype=torch.float32, device=device)

    print(f"\n  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  LR: {args.lr}")
    print(f"  Steps: {total_steps}")
    print(f"  bf16: {args.bf16}")
    print(f"  Loss: hard CE per head")
    if shoot_weight is not None:
        print(f"  Shoot class weights: [no_shoot=1.0, shoot={pos_w:.3f}]"
              f" ({'auto from p=%.4f' % dist['shoot'] if args.auto_shoot_weight else 'manual'})")
    else:
        print(f"  Shoot class weights: none (uniform)")
    print(f"\nStarting training...")

    os.makedirs(args.output, exist_ok=True)
    global_step = 0
    best_acc = 0.0
    running_loss = 0.0
    running_lt = running_ls = running_lf = 0.0
    t_start = time.time()

    for epoch in range(args.epochs):
        model.train()
        for batch in train_loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            depth_ids = batch['depth_ids'].to(device) if 'depth_ids' in batch else None

            forward_kwargs = {
                'turn_labels': batch['turn_label'].to(device),
                'shoot_labels': batch['shoot_label'].to(device),
                'fwd_labels': batch['fwd_label'].to(device),
            }
            if shoot_weight is not None:
                forward_kwargs['shoot_weight'] = shoot_weight

            optimizer.zero_grad()
            with torch.amp.autocast(amp_device, dtype=autocast_dtype, enabled=args.bf16):
                result = model(
                    input_ids, attention_mask, depth_ids=depth_ids,
                    **forward_kwargs,
                )
                loss = result['loss']

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += loss.item()
            running_lt += result['loss_turn'].item()
            running_ls += result['loss_shoot'].item()
            running_lf += result['loss_fwd'].item()
            global_step += 1

            if global_step % args.logging_steps == 0:
                avg = running_loss / args.logging_steps
                avg_t = running_lt / args.logging_steps
                avg_s = running_ls / args.logging_steps
                avg_f = running_lf / args.logging_steps
                lr = scheduler.get_last_lr()[0]
                elapsed = time.time() - t_start
                print(f"  step {global_step:5d} | ep {epoch+1} | "
                      f"loss {avg:.4f} (t={avg_t:.4f}, s={avg_s:.4f}, f={avg_f:.4f}) | "
                      f"lr {lr:.6f} | {elapsed:.0f}s")
                if args.wandb:
                    import wandb
                    wandb.log({
                        'loss': avg, 'loss_turn': avg_t, 'loss_shoot': avg_s,
                        'loss_fwd': avg_f, 'lr': lr,
                        'epoch': epoch + global_step / max(total_steps, 1),
                    }, step=global_step)
                running_loss = running_lt = running_ls = running_lf = 0.0

            if global_step % args.eval_steps == 0:
                acc = evaluate(model, eval_loader, device, bf16=args.bf16)
                if args.wandb:
                    import wandb
                    wandb.log({
                        'eval/acc_turn': acc['turn'],
                        'eval/acc_shoot': acc['shoot'],
                        'eval/acc_fwd': acc['fwd'],
                        'eval/acc_all3': acc['all3'],
                    }, step=global_step)

                if acc['all3'] > best_acc:
                    best_acc = acc['all3']
                    save_path = os.path.join(args.output, 'best')
                    _save_ckpt(save_path)
                    print(f"  New best (all3 acc): {acc['all3']:.3f} -> saved to {save_path}")

    # Final eval + save
    print("\n" + "=" * 60)
    print("Final evaluation:")
    final_acc = evaluate(model, eval_loader, device, bf16=args.bf16)
    print(f"\nBest all3 accuracy : {best_acc:.3f}")
    print(f"Final all3 accuracy: {final_acc['all3']:.3f}")

    final_path = os.path.join(args.output, 'final')
    _save_ckpt(final_path)
    print(f"Saved to {final_path}")


if __name__ == '__main__':
    main()
