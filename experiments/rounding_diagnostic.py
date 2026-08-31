from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import logging
import os
import sys
import time

import torch
import torch.nn as nn
from torchvision import datasets, transforms

from float_cifar_train import (
    CIFAR10_MEAN,
    CIFAR10_STD,
    CIFAR100_MEAN,
    CIFAR100_STD,
)
from models.mobilenetv1 import MobileNetV1
from models.resnet18 import ResNet18
from models.shufflenetv2 import ShuffleNetV2


FLOAT_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

ROUNDING_FIELDS = (
    "updates_below_one",
    "updates_above_one",
    "zero_updates",
    "multipliers_rounded_to_one_from_below",
    "multipliers_rounded_to_one_from_above",
    "multiplier_to_one_rate_from_below",
    "multiplier_to_one_rate_from_above",
)


@dataclass(frozen=True)
class ArchitectureConfig:
    model_name: str
    dataset_type: type
    num_classes: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    @property
    def dataset_name(self) -> str:
        return self.dataset_type.__name__


@dataclass(frozen=True)
class OutputPaths:
    epoch_summary: str
    log: str


ARCHITECTURES = {
    "mobilenetv1": ArchitectureConfig(
        model_name="MobileNetV1",
        dataset_type=datasets.CIFAR10,
        num_classes=10,
        mean=CIFAR10_MEAN,
        std=CIFAR10_STD,
    ),
    "resnet18": ArchitectureConfig(
        model_name="ResNet18",
        dataset_type=datasets.CIFAR100,
        num_classes=100,
        mean=CIFAR100_MEAN,
        std=CIFAR100_STD,
    ),
    "shufflenetv2": ArchitectureConfig(
        model_name="ShuffleNetV2",
        dataset_type=datasets.CIFAR10,
        num_classes=10,
        mean=CIFAR10_MEAN,
        std=CIFAR10_STD,
    ),
}


class RoundingStats:
    """Accumulate elementwise multiplier-rounding counts on the device."""

    def __init__(self) -> None:
        self.counts: torch.Tensor | None = None

    def reset(self) -> None:
        if self.counts is not None:
            self.counts.zero_()

    @torch.no_grad()
    def record(self, delta: torch.Tensor, multiplier: torch.Tensor) -> None:
        below = delta < 0
        above = delta > 0
        multiplier_one = multiplier == 1
        counts = torch.stack(
            (
                torch.count_nonzero(below),
                torch.count_nonzero(above),
                torch.count_nonzero(delta == 0),
                torch.count_nonzero(below & multiplier_one),
                torch.count_nonzero(above & multiplier_one),
            )
        )
        if self.counts is None:
            self.counts = torch.zeros_like(counts)
        self.counts.add_(counts)

    def summary(self) -> dict[str, float | int]:
        if self.counts is None:
            raise RuntimeError("no MAdam updates were observed")
        (
            below,
            above,
            zero,
            multiplier_one_below,
            multiplier_one_above,
        ) = self.counts.cpu().tolist()
        return {
            "updates_below_one": below,
            "updates_above_one": above,
            "zero_updates": zero,
            "multipliers_rounded_to_one_from_below": multiplier_one_below,
            "multipliers_rounded_to_one_from_above": multiplier_one_above,
            "multiplier_to_one_rate_from_below": (
                multiplier_one_below / below if below else 0.0
            ),
            "multiplier_to_one_rate_from_above": (
                multiplier_one_above / above if above else 0.0
            ),
        }


class DiagnosticMadam(torch.optim.Optimizer):
    """The experiment MAdam implementation with multiplier-rounding counts."""

    def __init__(
        self,
        params,
        lr=0.01,
        beta=0.999,
        eps=1e-8,
        p_scale=3.0,
        g_bound=10.0,
        use_pow=False,
        *,
        maximize=False,
    ):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if not 0.0 < beta < 1.0:
            raise ValueError(f"Invalid beta parameter: {beta}")
        if eps <= 0.0:
            raise ValueError(f"Invalid epsilon value: {eps}")
        if p_scale <= 0.0:
            raise ValueError(f"Invalid weight bound: {p_scale}")
        if g_bound <= 0.0:
            raise ValueError(f"Invalid gradient bound: {g_bound}")

        defaults = dict(
            lr=lr,
            beta=beta,
            eps=eps,
            p_scale=p_scale,
            g_bound=g_bound,
            use_pow=use_pow,
            maximize=maximize,
        )
        super().__init__(params, defaults)
        self.rounding_stats = RoundingStats()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta = group["beta"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad
                if gradient.is_sparse:
                    raise RuntimeError("Madam does not support sparse gradients")

                state = self.state[parameter]
                if not state:
                    rms = torch.sqrt(torch.mean(parameter * parameter))
                    state["max"] = group["p_scale"] * rms
                    state["step"] = 0
                    state["exp_avg_sq"] = torch.zeros_like(parameter)

                state["step"] += 1
                exp_avg_sq = state["exp_avg_sq"]
                exp_avg_sq.mul_(beta).addcmul_(
                    gradient, gradient, value=1.0 - beta
                )

                bias_correction = 1.0 - beta ** state["step"]
                normalized = gradient / torch.sqrt(
                    exp_avg_sq / bias_correction + group["eps"]
                )
                clipped = normalized.clamp(
                    min=-group["g_bound"], max=group["g_bound"]
                )
                delta = group["lr"] * clipped * torch.sign(parameter)
                if not group["maximize"]:
                    delta.neg_()

                if group["use_pow"]:
                    multiplier = torch.exp(delta)
                else:
                    multiplier = 1.0 + delta
                self.rounding_stats.record(delta, multiplier)
                updated = parameter * multiplier
                parameter.copy_(
                    updated.clamp(min=-state["max"], max=state["max"])
                )

        return loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train a floating-point CIFAR model and measure whether MAdam "
            "multipliers round to one asymmetrically"
        )
    )
    parser.add_argument(
        "--arch",
        choices=ARCHITECTURES,
        default="resnet18",
        help="CNN architecture (default: resnet18)",
    )
    parser.add_argument(
        "--dtype",
        choices=FLOAT_DTYPES,
        default="bfloat16",
        help="Training dtype (default: bfloat16)",
    )
    parser.add_argument("--device", default="cuda:0", help="Training device")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument(
        "--batch-size", "--batch_size", dest="batch_size", type=int, default=128
    )
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--beta", type=float, default=0.995)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument(
        "--p-scale", "--p_scale", dest="p_scale", type=float, default=10.0
    )
    parser.add_argument(
        "--g-bound", "--g_bound", dest="g_bound", type=float, default=10.0
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data-dir", "--data_dir", dest="data_dir", default="./data"
    )
    parser.add_argument(
        "--download",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Download CIFAR data if needed (default: true)",
    )
    parser.add_argument(
        "--output-dir",
        "--output_dir",
        dest="output_dir",
        default="./outputs/madam_rounding",
    )
    parser.add_argument(
        "--log-interval",
        "--log_interval",
        dest="log_interval",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--max-batches",
        "--max_batches",
        dest="max_batches",
        type=int,
        default=None,
        help="Optional batches-per-epoch limit for quick checks",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.log_interval < 1:
        parser.error("--epochs, --batch-size, and --log-interval must be positive")
    if args.max_batches is not None and args.max_batches < 1:
        parser.error("--max-batches must be positive")
    if args.lr < 0.0:
        parser.error("--lr must be nonnegative")
    if not 0.0 < args.beta < 1.0:
        parser.error("--beta must be between 0 and 1")
    if args.eps <= 0.0 or args.p_scale <= 0.0 or args.g_bound <= 0.0:
        parser.error("--eps, --p-scale, and --g-bound must be positive")
    return args


def seed_everything(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def configure_outputs(args: argparse.Namespace) -> OutputPaths:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(args.output_dir, exist_ok=True)
    prefix = os.path.join(args.output_dir, f"{args.arch}_{args.dtype}_{timestamp}")
    return OutputPaths(
        epoch_summary=f"{prefix}_epoch_summary.csv",
        log=f"{prefix}.log",
    )


def configure_logger(path: str) -> logging.Logger:
    logger = logging.getLogger("MAdam rounding diagnostic")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    for handler in (logging.FileHandler(path), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def create_model(
    arch: str, num_classes: int, dtype: torch.dtype, device: str
) -> nn.Module:
    kwargs = dict(
        num_classes=num_classes,
        cifar=True,
        madam=True,
        dtype=dtype,
        device=device,
    )
    if arch == "mobilenetv1":
        return MobileNetV1(**kwargs)
    if arch == "shufflenetv2":
        return ShuffleNetV2(in_channels=3, **kwargs)
    return ResNet18(**kwargs)


def create_data_loaders(
    config: ArchitectureConfig,
    args: argparse.Namespace,
    dtype: torch.dtype,
    generator: torch.Generator,
) -> tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    to_dtype = transforms.Lambda(
        lambda tensor: tensor.to(device=args.device, dtype=dtype)
    )
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            to_dtype,
            transforms.Normalize(mean=config.mean, std=config.std),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            to_dtype,
            transforms.Normalize(mean=config.mean, std=config.std),
        ]
    )
    train_dataset = config.dataset_type(
        root=args.data_dir,
        train=True,
        download=args.download,
        transform=train_transform,
    )
    test_dataset = config.dataset_type(
        root=args.data_dir,
        train=False,
        download=args.download,
        transform=test_transform,
    )
    return (
        torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=True,
            generator=generator,
        ),
        torch.utils.data.DataLoader(
            test_dataset,
            batch_size=args.batch_size,
            shuffle=False,
        ),
    )


def create_scheduler(optimizer, epochs: int, initial_lr: float):
    warmup_epochs = min(5, epochs)
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs - warmup_epochs),
        eta_min=initial_lr * 1e-3,
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs],
    )


def write_epoch_summary(
    path: str,
    epoch: int,
    learning_rate: float,
    train_stats: dict[str, float | int],
    test_stats: dict[str, float | int],
    rounding: dict[str, float | int],
) -> None:
    fieldnames = [
        "epoch",
        "learning_rate",
        "train_loss",
        "train_accuracy",
        "test_loss",
        "test_accuracy",
        *ROUNDING_FIELDS,
    ]
    file_exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow(
            {
                "epoch": epoch,
                "learning_rate": learning_rate,
                "train_loss": train_stats["loss"],
                "train_accuracy": train_stats["accuracy"],
                "test_loss": test_stats["loss"],
                "test_accuracy": test_stats["accuracy"],
                **rounding,
            }
        )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: str,
) -> dict[str, float | int]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    samples = 0
    for data, target in loader:
        target = target.to(device)
        output = model(data)
        batch_samples = int(target.size(0))
        loss_sum += float(criterion(output, target).item()) * batch_samples
        correct += int((output.argmax(dim=1) == target).sum().item())
        samples += batch_samples
    return {
        "loss": loss_sum / samples,
        "accuracy": correct / samples * 100.0,
        "correct": correct,
        "samples": samples,
    }


def run_experiment() -> None:
    args = parse_args()
    config = ARCHITECTURES[args.arch]
    dtype = FLOAT_DTYPES[args.dtype]
    seed_everything(args.seed)
    paths = configure_outputs(args)
    logger = configure_logger(paths.log)

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader, test_loader = create_data_loaders(config, args, dtype, generator)
    model = create_model(args.arch, config.num_classes, dtype, args.device)
    criterion = nn.NLLLoss()
    optimizer = DiagnosticMadam(
        model.parameters(),
        lr=args.lr,
        beta=args.beta,
        eps=args.eps,
        p_scale=args.p_scale,
        g_bound=args.g_bound,
        use_pow=True,
    )
    scheduler = create_scheduler(optimizer, args.epochs, args.lr)

    logger.info(
        "Training %s on %s | dtype=%s | epochs=%s",
        config.model_name,
        config.dataset_name,
        args.dtype,
        args.epochs,
    )
    logger.info(
        "Madam hyperparameters | initial_lr=%s | beta=%s | eps=%s | "
        "p_scale=%s | g_bound=%s",
        args.lr,
        args.beta,
        args.eps,
        args.p_scale,
        args.g_bound,
    )

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        batch_start = epoch_start
        learning_rate = float(optimizer.param_groups[0]["lr"])
        optimizer.rounding_stats.reset()
        total_loss = 0.0
        total_correct = 0
        total_samples = 0

        model.train()
        for batch_idx, (data, target) in enumerate(train_loader, start=1):
            if args.max_batches is not None and batch_idx > args.max_batches:
                break
            optimizer.zero_grad()
            target = target.to(args.device)
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            optimizer.step()

            batch_samples = int(target.size(0))
            batch_correct = int((output.argmax(dim=1) == target).sum().item())
            total_loss += float(loss.item()) * batch_samples
            total_correct += batch_correct
            total_samples += batch_samples

            if batch_idx % args.log_interval == 0:
                batch_end = time.time()
                logger.info(
                    "Epoch [%s/%s] | Batch %s | Loss: %.4f | "
                    "Correct: %s/%s | Elapsed Time: %.2fs",
                    epoch,
                    args.epochs,
                    batch_idx,
                    float(loss.item()),
                    batch_correct,
                    batch_samples,
                    batch_end - batch_start,
                )
                batch_start = batch_end

        if total_samples == 0:
            raise RuntimeError("the training loader produced no complete batches")

        scheduler.step()
        train_stats = {
            "loss": total_loss / total_samples,
            "accuracy": total_correct / total_samples * 100.0,
            "correct": total_correct,
            "samples": total_samples,
        }
        test_stats = evaluate(model, test_loader, criterion, args.device)
        rounding = optimizer.rounding_stats.summary()
        write_epoch_summary(
            paths.epoch_summary,
            epoch,
            learning_rate,
            train_stats,
            test_stats,
            rounding,
        )

        logger.info(
            "Epoch [%s/%s] complete | Train Loss: %.4f | Train Acc: %.2f%% | "
            "Test Loss: %.4f | Test Acc: %.2f%% | Time: %.2fs",
            epoch,
            args.epochs,
            train_stats["loss"],
            train_stats["accuracy"],
            test_stats["loss"],
            test_stats["accuracy"],
            time.time() - epoch_start,
        )
        logger.info(
            "Rounding | below->1: %s/%s (%.4f) | above->1: %s/%s (%.4f)",
            rounding["multipliers_rounded_to_one_from_below"],
            rounding["updates_below_one"],
            rounding["multiplier_to_one_rate_from_below"],
            rounding["multipliers_rounded_to_one_from_above"],
            rounding["updates_above_one"],
            rounding["multiplier_to_one_rate_from_above"],
        )

    logger.info("Epoch summaries: %s", paths.epoch_summary)


if __name__ == "__main__":
    run_experiment()
