from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime
import json
import os
import statistics
from typing import Callable

import torch
import torch.nn.functional as F
from torchdt.lns import LNS16, LNS32


LNS_DTYPES = {
    "lns16": LNS16,
    "lns32": LNS32,
}

LNS_STORAGE_BITS = {
    "lns16": 16,
    "lns32": 32,
}

FLOAT_DTYPES = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


@dataclass(frozen=True)
class Benchmark:
    name: str
    shape: str
    lns_fn: Callable[[], torch.Tensor]
    float_fn: Callable[[], torch.Tensor]
    work: float
    throughput_unit: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark TorchDT LNS emulation throughput against native "
            "PyTorch floating point"
        )
    )
    parser.add_argument(
        "--lns_dtype",
        type=str,
        choices=list(LNS_DTYPES),
        default="lns16",
        help="LNS storage datatype (default: lns16)",
    )
    parser.add_argument(
        "--prec",
        type=int,
        default=7,
        help="LNS fractional precision f (default: 7)",
    )
    parser.add_argument(
        "--float_dtype",
        type=str,
        choices=list(FLOAT_DTYPES),
        default="bfloat16",
        help="Floating-point baseline (default: bfloat16)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="CUDA device to benchmark (default: cuda:0)",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=10,
        help="Warm-up executions after compilation/autotuning (default: 10)",
    )
    parser.add_argument(
        "--iters",
        type=int,
        default=100,
        help="Timed executions per repeat (default: 100)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=10,
        help="Independent timing repeats; median is reported (default: 10)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="./outputs",
        help="Directory for CSV/JSON results (default: ./outputs)",
    )
    return parser.parse_args()


def configure(args: argparse.Namespace, lns_dtype) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this benchmark")

    os.makedirs(args.output_dir, exist_ok=True)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    lns_dtype.set_prec(
        args.prec,
        table=True,
        table_device=args.device,
        filestem=os.path.join(args.output_dir, "tab"),
    )
    lns_dtype.enable_triton()

    # Allow native PyTorch/cuDNN to choose its steady-state implementation.
    torch.backends.cudnn.benchmark = True


def as_lns(x: torch.Tensor, lns_dtype):
    return lns_dtype(x)


def benchmark_cuda(
    fn: Callable[[], torch.Tensor],
    warmup: int,
    iters: int,
    repeats: int,
) -> tuple[float, float]:

    # First execution may trigger Triton compilation/autotuning, cuDNN setup,
    # or other one-time initialization. Exclude it from timing.
    out = fn()
    torch.cuda.synchronize()

    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()

    samples_ms: list[float] = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()
        for _ in range(iters):
            out = fn()
        end.record()
        torch.cuda.synchronize()

        samples_ms.append(start.elapsed_time(end) / iters)

    _ = out
    return statistics.median(samples_ms), statistics.pstdev(samples_ms)


def build_benchmarks(
    device: str,
    float_dtype: torch.dtype,
    lns_dtype,
) -> list[Benchmark]:
    elem_shape = (4096, 4096)

    x32 = torch.randn(elem_shape, device=device, dtype=torch.float32)
    y32 = torch.randn(elem_shape, device=device, dtype=torch.float32)

    x_float = x32.to(float_dtype)
    y_float = y32.to(float_dtype)

    x_lns = as_lns(x32, lns_dtype)
    y_lns = as_lns(y32, lns_dtype)

    matrix_size = 2048

    a32 = torch.randn(
        (matrix_size, matrix_size),
        device=device,
        dtype=torch.float32,
    )
    b32 = torch.randn(
        (matrix_size, matrix_size),
        device=device,
        dtype=torch.float32,
    )

    a_float = a32.to(float_dtype)
    b_float = b32.to(float_dtype)

    a_lns = as_lns(a32, lns_dtype)
    b_lns = as_lns(b32, lns_dtype)

    conv_shape = (32, 64, 32, 32)
    weight_shape = (64, 64, 3, 3)

    conv32 = torch.randn(
        conv_shape,
        device=device,
        dtype=torch.float32,
    )
    weight32 = torch.randn(
        weight_shape,
        device=device,
        dtype=torch.float32,
    )

    conv_float = conv32.to(float_dtype)
    weight_float = weight32.to(float_dtype)

    conv_lns = as_lns(conv32, lns_dtype)
    weight_lns = as_lns(weight32, lns_dtype)

    elem_work = float(x32.numel())
    matmul_ops = float(2 * matrix_size**3)

    conv_out_elements = 32 * 64 * 32 * 32
    conv_ops = float(2 * conv_out_elements * 64 * 3 * 3)

    return [
        Benchmark(
            name="add",
            shape="4096x4096",
            lns_fn=lambda: x_lns + y_lns,
            float_fn=lambda: x_float + y_float,
            work=elem_work,
            throughput_unit="Gelem/s",
        ),
        Benchmark(
            name="mul",
            shape="4096x4096",
            lns_fn=lambda: x_lns * y_lns,
            float_fn=lambda: x_float * y_float,
            work=elem_work,
            throughput_unit="Gelem/s",
        ),
        Benchmark(
            name="sum",
            shape="4096x4096 -> 4096",
            lns_fn=lambda: torch.sum(x_lns, dim=1),
            float_fn=lambda: torch.sum(x_float, dim=1),
            work=elem_work,
            throughput_unit="Ginput/s",
        ),
        Benchmark(
            name="matmul",
            shape="2048x2048 @ 2048x2048",
            lns_fn=lambda: torch.matmul(a_lns, b_lns),
            float_fn=lambda: torch.matmul(a_float, b_float),
            work=matmul_ops,
            throughput_unit="TOP/s",
        ),
        Benchmark(
            name="conv2d",
            shape="32x64x32x32, 64x64x3x3",
            lns_fn=lambda: F.conv2d(conv_lns, weight_lns, padding=1),
            float_fn=lambda: F.conv2d(conv_float, weight_float, padding=1),
            work=conv_ops,
            throughput_unit="TOP/s",
        ),
    ]


def throughput(work: float, latency_ms: float, unit: str) -> float:
    per_second = work / (latency_ms * 1e-3)

    if unit in {"Gelem/s", "Ginput/s"}:
        return per_second / 1e9

    if unit == "TOP/s":
        return per_second / 1e12

    raise ValueError(f"Unknown throughput unit: {unit}")


def run(args: argparse.Namespace) -> list[dict[str, object]]:
    lns_dtype = LNS_DTYPES[args.lns_dtype]
    float_dtype = FLOAT_DTYPES[args.float_dtype]

    configure(args, lns_dtype)

    benchmarks = build_benchmarks(
        args.device,
        float_dtype,
        lns_dtype,
    )

    device_index = torch.device(args.device).index
    if device_index is None:
        device_index = torch.cuda.current_device()

    device_name = torch.cuda.get_device_name(device_index)
    float_label = args.float_dtype.upper()
    lns_label = args.lns_dtype.upper()

    print(f"Device: {device_name}")
    print(
        f"LNS: {lns_label}, f={args.prec}, lookup-table arithmetic, "
        f"native f={args.prec} accumulation"
    )
    print(f"Floating-point baseline: {float_label}")
    print(
        f"Timing: warmup={args.warmup}, "
        f"iters={args.iters}, repeats={args.repeats}\n"
    )

    results: list[dict[str, object]] = []

    header = (
        f"{'Operation':<10} {'Shape':<30} "
        f"{float_label + ' ms':>10} {lns_label + ' ms':>10} {'Slowdown':>10} "
        f"{float_label + ' thr.':>12} {lns_label + ' thr.':>12} {'Unit':>9}"
    )
    print(header)
    print("-" * len(header))

    for bench in benchmarks:
        float_ms, float_std = benchmark_cuda(
            bench.float_fn,
            args.warmup,
            args.iters,
            args.repeats,
        )

        lns_ms, lns_std = benchmark_cuda(
            bench.lns_fn,
            args.warmup,
            args.iters,
            args.repeats,
        )

        float_thr = throughput(
            bench.work,
            float_ms,
            bench.throughput_unit,
        )
        lns_thr = throughput(
            bench.work,
            lns_ms,
            bench.throughput_unit,
        )
        slowdown = lns_ms / float_ms

        print(
            f"{bench.name:<10} {bench.shape:<30} "
            f"{float_ms:>10.4f} {lns_ms:>10.4f} {slowdown:>9.2f}x "
            f"{float_thr:>12.3f} {lns_thr:>12.3f} "
            f"{bench.throughput_unit:>9}"
        )

        results.append(
            {
                "operation": bench.name,
                "shape": bench.shape,
                "float_dtype": args.float_dtype,
                "lns_dtype": args.lns_dtype,
                "lns_precision": args.prec,
                "float_latency_ms": float_ms,
                "float_latency_std_ms": float_std,
                "lns_latency_ms": lns_ms,
                "lns_latency_std_ms": lns_std,
                "slowdown_vs_float": slowdown,
                "float_throughput": float_thr,
                "lns_throughput": lns_thr,
                "throughput_unit": bench.throughput_unit,
            }
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    stem = (
        f"emulation_throughput_"
        f"{args.lns_dtype}_f{args.prec}_vs_{args.float_dtype}"
    )

    csv_path = os.path.join(
        args.output_dir,
        f"{stem}_{timestamp}.csv",
    )
    json_path = os.path.join(
        args.output_dir,
        f"{stem}_{timestamp}.json",
    )

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys()),
        )
        writer.writeheader()
        writer.writerows(results)

    metadata = {
        "device": device_name,
        "device_arg": args.device,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "float_baseline": {
            "name": args.float_dtype,
            "torch_dtype": str(float_dtype),
        },
        "lns": {
            "dtype": args.lns_dtype,
            "storage_bits": LNS_STORAGE_BITS[args.lns_dtype],
            "precision": args.prec,
            "table": True,
            "accumulator": f"native_f{args.prec}",
        },
        "timing": {
            "warmup": args.warmup,
            "iters": args.iters,
            "repeats": args.repeats,
            "statistic": "median of per-repeat mean CUDA-event latency",
        },
        "results": results,
    }

    with open(json_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved CSV:  {csv_path}")
    print(f"Saved JSON: {json_path}")

    return results


def main() -> None:
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
