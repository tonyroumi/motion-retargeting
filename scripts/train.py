from __future__ import annotations

import argparse

import yaml
import torch
from torch.utils.data import DataLoader

from motion_retargeting.methods.dmp.config import DMPConfig, DMPModelConfig, DomainSpec
from motion_retargeting.methods.dmp.data import SkeletonBatchSampler, build_dmp_splits
from motion_retargeting.methods.dmp.method import DMPMethod

from motion_retargeting.training.trainer import Trainer, TrainerConfig


parser = argparse.ArgumentParser()

parser.add_argument(
    "--config",
    type=str,
    default="configs/methods/dmp.yaml",
)

args = parser.parse_args()


def main():
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device(cfg["device"])

    trainer_cfg = cfg["trainer"]

    method_cfg = cfg.get("method") or {}
    # DMP is the only method.
    if method_cfg.get("name", "dmp") != "dmp":
        raise ValueError(f"Unknown method '{method_cfg['name']}': DMP is the only method")

    # One motion domain of every data source; each batch is of one skeleton topology.
    train_dataset, val_dataset = build_dmp_splits(cfg["dataset"])

    train_loader = DataLoader(
        train_dataset,
        batch_sampler=SkeletonBatchSampler(train_dataset, trainer_cfg["batch_size"], shuffle=True),
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_sampler=SkeletonBatchSampler(val_dataset, trainer_cfg["batch_size"], shuffle=False),
        pin_memory=True,
    )

    method = DMPMethod(
        model_cfg=DMPModelConfig.from_dict(method_cfg.get("model") or {}),
        domain_spec=DomainSpec.from_dataset(train_dataset),
        learning_rate=trainer_cfg["learning_rate"],
        device=device,
        cfg=DMPConfig(**(method_cfg.get("params") or {})),
    )

    trainer = Trainer(
        method=method,
        train_loader=train_loader,
        val_loader=val_loader,
        cfg=TrainerConfig(
            num_epochs=trainer_cfg["num_epochs"],
            log_interval=trainer_cfg["log_interval"],
            validation_interval=trainer_cfg["validation_interval"],
            checkpoint_interval=trainer_cfg["checkpoint_interval"],
            log_dir=trainer_cfg["log_dir"],
            use_tensorboard=trainer_cfg["use_tensorboard"],
            verbose=trainer_cfg["verbose"],
            device=str(device),
        ),
    )

    trainer.train()


if __name__ == "__main__":
    main()
