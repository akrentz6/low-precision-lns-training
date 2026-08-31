from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
import logging
import os
import time

import torch
import torch.nn as nn
from torchdt.lns import LNS16, LNS32
from torchdt.optim import DTOptimizer, lr_scheduler
from torchdt.transforms import DTypeNormalize, ToDType
from torchvision import transforms

from models.mobilenetv1 import MobileNetV1
from models.resnet18 import ResNet18
from models.shufflenetv2 import ShuffleNetV2
from rounding_diagnostic import (
    ARCHITECTURES,
    OutputPaths,
    configure_logger,
    write_epoch_summary,
)


class LNSRoundingStats:

    def __init__(self) -> None:
        self.counts: torch.Tensor | None = None

    def reset(self) -> None:
        if self.counts is not None:
            self.counts.zero_()

    @torch.no_grad()
    def record(
        self,
        below: torch.Tensor,
        above: torch.Tensor,
        multiplier_one: torch.Tensor,
    ) -> None:
        counts = torch.stack(
            (
                torch.count_nonzero(below),
                torch.count_nonzero(above),
                torch.count_nonzero(~below & ~above),
                torch.count_nonzero(below & multiplier_one),
                torch.count_nonzero(above & multiplier_one),
            )
        )
        if self.counts is None:
            self.counts = torch.zeros_like(counts)
        self.counts.add_(counts)

    def summary(self) -> dict[str, float | int]:
        if self.counts is None:
            raise RuntimeError("no LNS MAdam updates were observed")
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


class DiagnosticLNSMadam(DTOptimizer):

    def __init__(
        self,
        dtype,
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
        defaults = dict(
            lr=lr,
            beta=beta,
            eps=eps,
            p_scale=p_scale,
            g_bound=g_bound,
            use_pow=use_pow,
            maximize=maximize,
        )
        super().__init__(dtype, params, defaults)
        self.convert_params("lr", "beta", "eps", "p_scale", "g_bound")
        self.validate_param("lr", lambda value: value >= self._zero)
        self.validate_param("eps", lambda value: value > self._zero)
        self.validate_param(
            "beta", lambda value: self._zero < value < self._one
        )
        self.validate_param("p_scale", lambda value: value > self._zero)
        self.validate_param("g_bound", lambda value: value > self._zero)
        self.rounding_stats = LNSRoundingStats()

    def _record_multipliers(
        self,
        ops,
        params,
        states,
        lr,
        eps,
        g_bound,
        bias_correction,
        use_pow: bool,
        maximize: bool,
    ) -> None:
        negative_bound = ops.neg(g_bound._int)
        for parameter, state in zip(params, states):
            corrected = ops.add(
                ops.div(state["exp_avg_sq"]._int, bias_correction._int),
                eps._int,
            )
            normalized = ops.div(parameter.grad._int, ops.sqrt(corrected))
            clipped = ops.clamp(normalized, negative_bound, g_bound._int)
            delta = ops.mul(
                ops.mul(lr._int, clipped),
                ops.sign(parameter._int),
            )
            if not maximize:
                delta = ops.neg(delta)

            if use_pow:
                multiplier = ops.exp(delta)
            else:
                multiplier = ops.add(ops.ones_like(delta), delta)

            below = ops.lt(delta, self._zero._int)
            above = ops.gt(delta, self._zero._int)
            multiplier_one = multiplier == self._one._int
            self.rounding_stats.record(below, above, multiplier_one)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            loss = closure()

        ops = self.dtype.ops.direct_for_device(self.device)
        for group in self.param_groups:
            step_cache = {}
            lr = group["lr"]
            beta = group["beta"]
            eps = group["eps"]
            p_scale = group["p_scale"]
            g_bound = group["g_bound"]
            use_pow = group["use_pow"]
            maximize = group["maximize"]

            active = [
                parameter
                for parameter in group["params"]
                if parameter.grad is not None
            ]
            step_groups = {}
            for parameter in active:
                state = self.state[parameter]
                if len(state) == 0:
                    rms = torch.sqrt(torch.mean(parameter * parameter))
                    state["max"] = p_scale * rms
                    state["step"] = 0
                    state["exp_avg_sq"] = torch.zeros_like(
                        parameter, dtype=self.dtype, device=self.device
                    )
                step = state["step"] + 1
                step_groups.setdefault(step, []).append(parameter)

            for step, params in step_groups.items():
                step_value = self.encoded_step(step, step_cache)
                bias_correction = self._one - beta ** step_value
                states = [self.state[parameter] for parameter in params]
                ops.madam_step(
                    [parameter._int for parameter in params],
                    [parameter.grad._int for parameter in params],
                    [state["exp_avg_sq"]._int for state in states],
                    [state["max"]._int for state in states],
                    lr._int,
                    beta._int,
                    eps._int,
                    g_bound._int,
                    bias_correction._int,
                    use_pow,
                    maximize,
                )

                self._record_multipliers(
                    ops,
                    params,
                    states,
                    lr,
                    eps,
                    g_bound,
                    bias_correction,
                    use_pow,
                    maximize,
                )
                for state in states:
                    state["step"] = step

        return loss

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train an LNS16 CIFAR model and measure whether MAdam multipliers "
            "round to one asymmetrically"
        )
    )
    parser.add_argument(
        "--arch", choices=ARCHITECTURES, default="resnet18"
    )
    parser.add_argument("--device", default="cuda:0")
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
    parser.add_argument(
        "--lns-prec", "--lns_prec", "--prec", dest="lns_prec", type=int, default=7
    )
    parser.add_argument(
        "--table", default=True, action=argparse.BooleanOptionalAction
    )
    parser.add_argument(
        "--accumulator",
        default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument(
        "--accumulator-prec",
        "--accumulator_prec",
        dest="accumulator_prec",
        type=int,
        default=16,
    )
    parser.add_argument(
        "--accumulator-table",
        "--accumulator_table",
        dest="accumulator_table",
        default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--data-dir", "--data_dir", dest="data_dir", default="./data"
    )
    parser.add_argument(
        "--download", default=True, action=argparse.BooleanOptionalAction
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

    if not args.device.startswith("cuda"):
        parser.error("LNS training requires a CUDA device")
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
    prefix = os.path.join(
        args.output_dir,
        f"{args.arch}_lns{args.lns_prec}_{timestamp}",
    )
    return OutputPaths(
        epoch_summary=f"{prefix}_epoch_summary.csv",
        log=f"{prefix}.log",
    )


def configure_lns(args: argparse.Namespace) -> None:
    table_stem = os.path.join(args.output_dir, "tab")
    if args.accumulator:
        LNS32.set_prec(
            args.accumulator_prec,
            table=args.accumulator_table,
            table_device=args.device,
            filestem=table_stem,
        )
    LNS16.set_prec(
        args.lns_prec,
        table=args.table,
        table_device=args.device,
        filestem=table_stem,
    )
    LNS16.enable_triton(accumulator=args.accumulator)


def create_model(arch: str, num_classes: int, device: str) -> nn.Module:
    kwargs = dict(
        num_classes=num_classes,
        cifar=True,
        madam=True,
        dtype=LNS16,
        device=device,
    )
    if arch == "mobilenetv1":
        return MobileNetV1(**kwargs)
    if arch == "shufflenetv2":
        return ShuffleNetV2(in_channels=3, **kwargs)
    return ResNet18(**kwargs)


def create_data_loaders(config, args, generator):
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            ToDType(LNS16, device=args.device),
            DTypeNormalize(
                LNS16, mean=config.mean, std=config.std, device=args.device
            ),
        ]
    )
    test_transform = transforms.Compose(
        [
            ToDType(LNS16, device=args.device),
            DTypeNormalize(
                LNS16, mean=config.mean, std=config.std, device=args.device
            ),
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
    warmup = lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.1,
        end_factor=1.0,
        total_iters=warmup_epochs,
    )
    cosine = lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs - warmup_epochs),
        eta_min=initial_lr * 1e-3,
    )
    return lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs],
    )


@torch.no_grad()
def evaluate(model, loader, criterion, device: str) -> dict[str, float | int]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    samples = 0
    for data, target in loader:
        target = target.to(device)
        output = model(data)
        batch_samples = int(target.size(0))
        loss_sum += float(criterion(output, target).item()) * batch_samples
        logits = output.to_float()
        correct += int((logits.argmax(dim=1) == target).sum().item())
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
    seed_everything(args.seed)
    paths = configure_outputs(args)
    logger = configure_logger(paths.log)
    configure_lns(args)

    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader, test_loader = create_data_loaders(config, args, generator)
    model = create_model(args.arch, config.num_classes, args.device)
    criterion = nn.NLLLoss()
    optimizer = DiagnosticLNSMadam(
        LNS16,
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
        "Training %s on %s | LNS16 precision=%s | table=%s | epochs=%s",
        config.model_name,
        config.dataset_name,
        args.lns_prec,
        args.table,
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
        learning_rate = float(optimizer.param_groups[0]["lr"].item())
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
            logits = output.to_float()
            batch_correct = int((logits.argmax(dim=1) == target).sum().item())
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
