"""
Train the retargeter.

    python scripts/train.py --config configs/retarget.yaml
"""

from __future__ import annotations

import argparse

import torch
import yaml
from torch.utils.data import DataLoader

from motion_retargeting.method.retargeting import MethodConfig, RetargetingMethod
from motion_retargeting.training.dataset import build_splits
from motion_retargeting.training.sampler import SkeletonBatchSampler
from motion_retargeting.training.trainer import Trainer, TrainerConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/retarget.yaml")
    parser.add_argument("--device", type=str, default=None, help="overrides the config's device")
    parser.add_argument("--resume", type=str, default=None, help="checkpoint to resume from")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)
    trainer_cfg = dict(cfg["trainer"])
    batch_size = trainer_cfg.pop("batch_size")
    num_workers = trainer_cfg.pop("num_workers", 0)

    torch.manual_seed(cfg.get("seed", 0))

    train_dataset, val_dataset = build_splits(cfg["dataset"])

    def loader(dataset, shuffle):
        return DataLoader(
            dataset,
            batch_sampler=SkeletonBatchSampler(dataset, batch_size, shuffle=shuffle),
            num_workers=num_workers,
            pin_memory=True,
        )

    method = RetargetingMethod(MethodConfig.from_dict(cfg["method"]), device=args.device or cfg.get("device", "cuda"))
    trainer = Trainer(method, loader(train_dataset, True), loader(val_dataset, False), TrainerConfig(**trainer_cfg))
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # The config this run actually used, with the command-line overrides applied, next to its logs and checkpoints.
    run_cfg = dict(cfg, device=str(method.device), resume=args.resume)
    with open(trainer.run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(run_cfg, f, sort_keys=False)

    trainer.train()


if __name__ == "__main__":
    main()
