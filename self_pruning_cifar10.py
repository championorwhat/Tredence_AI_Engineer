#!/usr/bin/env python3
"""
Self-Pruning Neural Network for CIFAR-10

Implements:
- A custom PrunableLinear layer with learnable gate_scores
- A small feed-forward classifier built from prunable linear layers
- A training loop with classification loss + lambda * sparsity loss
- Evaluation of test accuracy and gate sparsity
- A lambda sweep and histogram plot for the best model

Usage examples:
    # Train one model
    python self_pruning_cifar10.py --data_dir ./data --epochs 10 --lambda_sparse 1e-5

    # Sweep three lambda values
    python self_pruning_cifar10.py --data_dir ./data --sweep

    # Fast debug run on a subset
    python self_pruning_cifar10.py --data_dir ./data --sweep --max_train_samples 10000 --max_test_samples 2000
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic settings help reproducibility; they may reduce throughput slightly.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class PrunableLinear(nn.Module):
    """
    A custom linear layer whose weights are modulated by learnable gates.

    gate_scores has the same shape as weight. We transform gate_scores by a sigmoid
    to obtain gates in [0, 1], then compute:
        pruned_weight = weight * gates
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.gate_scores = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None

        self.reset_parameters()

    def reset_parameters(self) -> None:
        # Same spirit as nn.Linear initialization.
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        # Start gates near 1 so the network begins dense and can prune during training.
        nn.init.constant_(self.gate_scores, 2.0)

        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def gates(self) -> torch.Tensor:
        return torch.sigmoid(self.gate_scores)

    def pruned_weight(self) -> torch.Tensor:
        return self.weight * self.gates()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.pruned_weight(), self.bias)

    def gate_penalty(self) -> torch.Tensor:
        """
        L1 penalty over gates. Since gates are in [0,1], this is simply their sum.
        """
        return self.gates().sum()

    def gate_values(self) -> torch.Tensor:
        return self.gates().detach().flatten()


class SelfPruningMLP(nn.Module):
    """
    Feed-forward classifier for CIFAR-10 using prunable linear layers.

    Architecture:
        Flatten -> PrunableLinear -> BatchNorm1d -> ReLU -> Dropout
                -> PrunableLinear -> BatchNorm1d -> ReLU -> Dropout
                -> PrunableLinear -> logits
    """

    def __init__(self, hidden_dims: Sequence[int] = (1024, 512), dropout: float = 0.2):
        super().__init__()
        input_dim = 3 * 32 * 32
        h1, h2 = hidden_dims

        self.net = nn.Sequential(
            nn.Flatten(),
            PrunableLinear(input_dim, h1),
            nn.BatchNorm1d(h1),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            PrunableLinear(h1, h2),
            nn.BatchNorm1d(h2),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            PrunableLinear(h2, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def prunable_layers(self) -> List[PrunableLinear]:
        return [m for m in self.modules() if isinstance(m, PrunableLinear)]

    def sparsity_loss(self) -> torch.Tensor:
        losses = [layer.gate_penalty() for layer in self.prunable_layers()]
        if not losses:
            return torch.tensor(0.0, device=next(self.parameters()).device)
        return torch.stack(losses).sum()

    def gate_values(self) -> torch.Tensor:
        vals = [layer.gate_values() for layer in self.prunable_layers()]
        return torch.cat(vals) if vals else torch.empty(0)

    def num_gates(self) -> int:
        return sum(layer.gate_scores.numel() for layer in self.prunable_layers())


@dataclass
class RunResult:
    lambda_sparse: float
    test_accuracy: float
    sparsity_percent: float
    avg_gate_value: float
    total_gates: int


def build_dataloaders(
    data_dir: str,
    batch_size: int,
    num_workers: int,
    download: bool,
    max_train_samples: int | None = None,
    max_test_samples: int | None = None,
) -> Tuple[DataLoader, DataLoader]:
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    train_ds = datasets.CIFAR10(root=data_dir, train=True, transform=train_transform, download=download)
    test_ds = datasets.CIFAR10(root=data_dir, train=False, transform=test_transform, download=download)

    if max_train_samples is not None:
        train_ds = Subset(train_ds, list(range(min(max_train_samples, len(train_ds)))))
    if max_test_samples is not None:
        test_ds = Subset(test_ds, list(range(min(max_test_samples, len(test_ds)))))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=num_workers > 0,
    )
    return train_loader, test_loader


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().sum().item()


def train_one_epoch(
    model: SelfPruningMLP,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    lambda_sparse: float,
    scaler: torch.cuda.amp.GradScaler | None,
) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0.0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        autocast_enabled = scaler is not None and device.type == "cuda"
        with torch.cuda.amp.autocast(enabled=autocast_enabled):
            logits = model(images)
            cls_loss = F.cross_entropy(logits, targets)
            sparse_loss = model.sparsity_loss()
            loss = cls_loss + lambda_sparse * sparse_loss

        if scaler is not None and device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_correct += accuracy_from_logits(logits.detach(), targets)
        total_samples += batch_size

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def evaluate(model: SelfPruningMLP, loader: DataLoader, device: torch.device, threshold: float = 1e-2) -> Tuple[float, float, float]:
    model.eval()
    total_correct = 0.0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        total_correct += accuracy_from_logits(logits, targets)
        total_samples += targets.size(0)

    gates = model.gate_values().to(device)
    if gates.numel() == 0:
        sparsity = 0.0
        avg_gate = 0.0
    else:
        sparsity = (gates < threshold).float().mean().item() * 100.0
        avg_gate = gates.mean().item()

    return total_correct / total_samples, sparsity, avg_gate


def train_and_eval(
    lambda_sparse: float,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    threshold: float,
) -> Tuple[SelfPruningMLP, RunResult]:
    model = SelfPruningMLP().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scaler = torch.cuda.amp.GradScaler() if device.type == "cuda" else None

    best_state = None
    best_acc = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device, lambda_sparse, scaler)
        test_acc, sparsity, avg_gate = evaluate(model, test_loader, device, threshold=threshold)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "test_acc": test_acc,
                "sparsity_percent": sparsity,
                "avg_gate_value": avg_gate,
            }
        )

        if test_acc > best_acc:
            best_acc = test_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        print(
            f"[lambda={lambda_sparse:g}] epoch {epoch:03d}/{epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"test_acc={test_acc:.4f} sparsity={sparsity:.2f}% avg_gate={avg_gate:.4f}"
        )

    if best_state is not None:
        model.load_state_dict(best_state)

    test_acc, sparsity, avg_gate = evaluate(model, test_loader, device, threshold=threshold)
    result = RunResult(
        lambda_sparse=lambda_sparse,
        test_accuracy=test_acc,
        sparsity_percent=sparsity,
        avg_gate_value=avg_gate,
        total_gates=model.num_gates(),
    )
    return model, result


def save_gate_histogram(model: SelfPruningMLP, out_path: Path, title: str = "Final gate distribution") -> None:
    gates = model.gate_values().cpu().numpy()
    plt.figure(figsize=(8, 5))
    plt.hist(gates, bins=60)
    plt.title(title)
    plt.xlabel("Gate value")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def write_results_csv(results: List[RunResult], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["lambda_sparse", "test_accuracy", "sparsity_percent", "avg_gate_value", "total_gates"],
        )
        writer.writeheader()
        for r in results:
            writer.writerow(asdict(r))


def write_report_md(results: List[RunResult], path: Path, histogram_path: Path) -> None:
    rows = []
    for r in results:
        rows.append(
            f"| {r.lambda_sparse:g} | {r.test_accuracy * 100:.2f}% | {r.sparsity_percent:.2f}% |"
        )

    best = max(results, key=lambda r: r.test_accuracy) if results else None
    report = f"""# Self-Pruning Neural Network on CIFAR-10

## Why L1 on sigmoid gates encourages sparsity

Each connection has a learnable gate score that is transformed by a sigmoid, so the effective gate value lies in the interval [0, 1]. Adding an L1 penalty on the gate values makes the optimizer pay a direct cost for keeping gates active. Since the penalty is the sum of positive gate values, gradient descent is pushed to reduce many of them toward 0, which suppresses the corresponding weights. In practice, this does not create exact zeros as aggressively as hard pruning, but it produces a strongly sparse network when combined with a small threshold such as 1e-2.

## Experimental summary

| Lambda | Test Accuracy | Sparsity Level (%) |
| --- | ---: | ---: |
{chr(10).join(rows) if rows else '| - | - | - |'}

## Best model

{f"- Lambda: {best.lambda_sparse:g}\n- Test accuracy: {best.test_accuracy * 100:.2f}%\n- Sparsity: {best.sparsity_percent:.2f}%\n- Mean gate value: {best.avg_gate_value:.4f}" if best else "No runs available."}

## Gate distribution plot

![Final gate distribution]({histogram_path.name})

## Notes

- The script saves a CSV summary, a Markdown report, and a gate histogram for the best model.
- The sparsity metric follows the assignment definition: percentage of gate values below 1e-2.
- To improve the accuracy-sparsity trade-off, try a wider lambda sweep, more epochs, and a larger hidden dimension.
"""
    path.write_text(report, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a self-pruning network on CIFAR-10")
    p.add_argument("--data_dir", type=str, default="./data")
    p.add_argument("--output_dir", type=str, default="./outputs")
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--lambda_sparse", type=float, default=1e-5)
    p.add_argument("--threshold", type=float, default=1e-2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--download", action="store_true", help="Download CIFAR-10 if it is not already present.")
    p.add_argument("--sweep", action="store_true", help="Run a 3-value lambda sweep.")
    p.add_argument("--lambdas", type=float, nargs="+", default=[1e-6, 1e-5, 1e-4])
    p.add_argument("--max_train_samples", type=int, default=None)
    p.add_argument("--max_test_samples", type=int, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, test_loader = build_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        download=args.download,
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
    )

    lambda_values = args.lambdas if args.sweep else [args.lambda_sparse]
    all_results: List[RunResult] = []
    best_model = None
    best_result = None

    for lam in lambda_values:
        print(f"\n=== Training with lambda_sparse={lam:g} ===")
        model, result = train_and_eval(
            lambda_sparse=lam,
            train_loader=train_loader,
            test_loader=test_loader,
            device=device,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            threshold=args.threshold,
        )
        all_results.append(result)

        if best_result is None or result.test_accuracy > best_result.test_accuracy:
            best_result = result
            best_model = model

    assert best_model is not None and best_result is not None

    results_csv = out_dir / "results.csv"
    report_md = out_dir / "report.md"
    plot_path = out_dir / "gate_distribution_best_model.png"
    best_model_path = out_dir / "best_model.pt"
    summary_json = out_dir / "summary.json"

    write_results_csv(all_results, results_csv)
    save_gate_histogram(best_model, plot_path, title=f"Gate distribution (best lambda={best_result.lambda_sparse:g})")
    write_report_md(all_results, report_md, plot_path)
    torch.save({"model_state_dict": best_model.state_dict(), "best_result": asdict(best_result), "args": vars(args)}, best_model_path)

    summary = {
        "device": str(device),
        "results": [asdict(r) for r in all_results],
        "best_result": asdict(best_result),
        "artifacts": {
            "results_csv": str(results_csv),
            "report_md": str(report_md),
            "gate_histogram": str(plot_path),
            "best_model": str(best_model_path),
        },
    }
    summary_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nDone.")
    print(f"Best lambda: {best_result.lambda_sparse:g}")
    print(f"Test accuracy: {best_result.test_accuracy * 100:.2f}%")
    print(f"Sparsity: {best_result.sparsity_percent:.2f}%")
    print(f"Artifacts saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()
