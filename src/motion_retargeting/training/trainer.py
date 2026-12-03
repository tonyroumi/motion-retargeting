from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence, Tuple

import torch
from torch.utils.data import DataLoader

from motion_retargeting.method.retargeting import RetargetingMethod

from .logger import MetricLogger, RunningMeans


@dataclass
class TrainerConfig:
    num_epochs: int = 100

    # Every `log_interval` steps, the means of the training metrics over those steps go to TensorBoard and the
    # console. (Metrics stay on the GPU in between: reading one back per step would stall the GPU's queue.)
    log_interval: int = 10
    validation_interval: int = 10
    checkpoint_interval: int = 10

    # Each run writes to <log_dir>/<timestamp>/: TensorBoard files at the top level, checkpoints in checkpoints/.
    log_dir: str = "logs"
    use_tensorboard: bool = True
    verbose: bool = True


class Trainer:
    """
    Every step reads two batches, a (the clips to retarget) and b (the skeletons to retarget onto, and their real
    clips), from two independent passes over the same loader. An epoch is one pass of a.
    """

    def __init__(
        self,
        method: RetargetingMethod,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        cfg: TrainerConfig,
    ):
        self.method = method
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.cfg = cfg

        self.current_epoch = 0
        self.global_step = 0

        self.run_dir = Path(cfg.log_dir) / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.checkpoint_dir = self.run_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True)

        self.logger = MetricLogger(log_dir=self.run_dir, use_tensorboard=cfg.use_tensorboard, verbose=cfg.verbose)
        self._interval = RunningMeans()  # the training metrics since the last log

    def pairs(self, loader: DataLoader) -> Iterator[Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]]:
        device, host_keys = self.method.device, self.method.host_keys
        for batch_a, batch_b in zip(loader, loader):
            yield to_device(batch_a, device, host_keys), to_device(batch_b, device, host_keys)

    def _record(self, metrics: Dict[str, torch.Tensor]) -> None:
        """ Accumulate one training step's metrics; every `log_interval` steps, write and show their means. """
        self.logger.update(metrics)
        self._interval.update(metrics)
        if self.global_step % self.cfg.log_interval == 0:
            means = self._interval.average()
            self.logger.write(means, self.global_step)
            self.logger.display(f"  step={self.global_step}", means)

    def train(self) -> None:
        for epoch in range(self.current_epoch, self.cfg.num_epochs):
            self.current_epoch = epoch

            self.method.train()
            for batch_a, batch_b in self.pairs(self.train_loader):
                metrics = self.method.train_step(batch_a, batch_b)
                self.global_step += 1
                self._record(metrics)

            self.logger.display(f"[Epoch {epoch + 1}/{self.cfg.num_epochs}]", self.logger.average())

            if self.val_loader is not None and len(self.val_loader) > 0 and (epoch + 1) % self.cfg.validation_interval == 0:
                val_metrics = self.validate()
                self.logger.write(val_metrics, self.global_step)
                self.logger.display("[Validation]", val_metrics)

            if (epoch + 1) % self.cfg.checkpoint_interval == 0:
                self.save_checkpoint(self.checkpoint_dir / f"epoch_{epoch + 1}.pt")

        self.save_checkpoint(self.checkpoint_dir / "final.pt")
        self.logger.close()

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        self.method.eval()
        for batch_a, batch_b in self.pairs(self.val_loader):
            self.logger.update(self.method.validation_step(batch_a, batch_b))
        return self.logger.average()

    def save_checkpoint(self, path: Path) -> None:
        torch.save({"epoch": self.current_epoch, "global_step": self.global_step, "method": self.method.state_dict()}, path)
        print(f"Saved checkpoint: {path}")

    def load_checkpoint(self, path: Path) -> None:
        checkpoint = torch.load(path, map_location=self.method.device, weights_only=True)
        self.method.load_state_dict(checkpoint["method"])
        self.current_epoch = checkpoint["epoch"] + 1
        self.global_step = checkpoint["global_step"]


def to_device(batch: Dict[str, Any], device: torch.device, host_keys: Sequence[str] = ()) -> Dict[str, Any]:
    """ Moves every entry of `batch` to `device`, except those in `host_keys`, which the method reads on the host. """
    return {key: value if key in host_keys else value.to(device, non_blocking=True) for key, value in batch.items()}
