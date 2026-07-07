"""
Push a record_oracle.py dataset dir to the HuggingFace Hub — Path A (raw files, no
conversion, no dataset card): frames.u8 + labels.npz + record_meta.json uploaded as-is.

Reload later by passing the repo id straight to the trainer (the loader
snapshot_downloads it):
    python cnn/scripts/train_sft.py --data <user>/<repo> --base-model models/doom-cnn-4L --bf16

Auth: run `huggingface-cli login` (a WRITE token) first, or set HF_TOKEN.

Usage:
  python cnn/scripts/push_dataset.py --data data/cnn-oracle --repo-id <user>/<repo>
  python cnn/scripts/push_dataset.py --data data/cnn-oracle --repo-id <user>/<repo> --private
"""

import argparse
import os
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default='data/cnn-oracle',
                    help='Dataset dir from record_oracle.py (frames.u8 + labels.npz).')
    ap.add_argument('--repo-id', required=True, help='e.g. <user>/doom-dtc-oracle-cnn')
    ap.add_argument('--private', action='store_true', help='Create the repo private.')
    ap.add_argument('--commit-message', default='Upload conv-stem oracle dataset')
    args = ap.parse_args()

    frames_path = os.path.join(args.data, 'frames.u8')
    if not os.path.isfile(frames_path):
        sys.exit(f"ERROR: {frames_path} not found — run record_oracle.py first.")
    print(f"Dataset: {args.data}  (frames.u8 = {os.path.getsize(frames_path) / 1e9:.2f} GB)")

    from huggingface_hub import HfApi, create_repo
    create_repo(args.repo_id, repo_type='dataset', private=args.private, exist_ok=True)
    print(f"  Repo ready: {args.repo_id} (private={args.private})")
    print(f"  Uploading {args.data}/  (LFS handles frames.u8 — this can take a while)...")
    HfApi().upload_folder(
        folder_path=args.data, repo_id=args.repo_id, repo_type='dataset',
        commit_message=args.commit_message,
    )
    print(f"\nDone: https://huggingface.co/datasets/{args.repo_id}")
    print(f"  (public + bare: no README/card uploaded)")
    print(f"Reload it later with:")
    print(f"  python cnn/scripts/train_sft.py --data {args.repo_id} "
          f"--base-model models/doom-cnn-4L --bf16")


if __name__ == '__main__':
    main()
