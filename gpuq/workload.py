"""Small, real workloads used by the simulator's checkpoints.

These are deliberately tiny so they can run inside the simulator, but they are
real stateful computations: a checkpoint contains the complete state needed to
resume and produce exactly the same output as an uninterrupted run.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict

from .models import WorkloadKind


class Workload:
    kind: WorkloadKind
    total_units: int

    @property
    def units_done(self) -> int:  # pragma: no cover - interface
        raise NotImplementedError

    def advance(self, units: int) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def state(self) -> Dict[str, Any]:  # pragma: no cover - interface
        raise NotImplementedError

    def restore(self, state: Dict[str, Any]) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def output(self) -> Dict[str, Any]:  # pragma: no cover - interface
        raise NotImplementedError

    @property
    def done(self) -> bool:
        return self.units_done >= self.total_units


@dataclass
class CountingWorkload(Workload):
    """Counts integers and accumulates a checksum. Unit = one integer."""

    total_units: int
    kind: WorkloadKind = WorkloadKind.COUNTING
    next_value: int = 0
    checksum: int = 0

    @property
    def units_done(self) -> int:
        return self.next_value

    def advance(self, units: int) -> None:
        stop = min(self.total_units, self.next_value + max(0, units))
        value = self.next_value
        checksum = self.checksum
        while value < stop:
            checksum = (checksum + (value + 1) * (value + 1)) % 1_000_000_007
            value += 1
        self.next_value = value
        self.checksum = checksum

    def state(self) -> Dict[str, Any]:
        return {
            "kind": self.kind.value,
            "total_units": self.total_units,
            "next_value": self.next_value,
            "checksum": self.checksum,
        }

    def restore(self, state: Dict[str, Any]) -> None:
        if state.get("kind") != self.kind.value:
            raise ValueError(f"cannot restore {state.get('kind')} into {self.kind.value}")
        if int(state["total_units"]) != self.total_units:
            raise ValueError("workload total_units mismatch")
        self.next_value = int(state["next_value"])
        self.checksum = int(state["checksum"])

    def output(self) -> Dict[str, Any]:
        return {"kind": self.kind.value, "count": self.next_value, "checksum": self.checksum}


@dataclass
class TrainingWorkload(Workload):
    """One-feature linear regression trained with deterministic SGD.

    Each unit is one SGD update. The data point is a deterministic function of
    the step and seed, so no RNG state needs to be checkpointed.
    """

    total_units: int
    seed: int = 0
    kind: WorkloadKind = WorkloadKind.TRAINING
    weight: float = 0.0
    bias: float = 0.0
    step: int = 0
    loss_sum: float = 0.0
    learning_rate: float = 0.05

    @property
    def units_done(self) -> int:
        return self.step

    def _sample(self, step: int) -> tuple[float, float]:
        # Deterministic, bounded, and nonlinear enough to be non-trivial.
        x = ((step * 37 + self.seed * 17) % 101) / 50.5 - 1.0
        noise = math.sin(step * 0.37 + self.seed) * 0.05
        y = 2.5 * x - 0.75 + noise
        return x, y

    def advance(self, units: int) -> None:
        stop = min(self.total_units, self.step + max(0, units))
        weight = self.weight
        bias = self.bias
        loss_sum = self.loss_sum
        lr = self.learning_rate
        step = self.step
        while step < stop:
            x, y = self._sample(step)
            pred = weight * x + bias
            err = pred - y
            loss_sum += err * err
            weight -= lr * 2.0 * err * x
            bias -= lr * 2.0 * err
            step += 1
        self.weight = weight
        self.bias = bias
        self.loss_sum = loss_sum
        self.step = step

    def state(self) -> Dict[str, Any]:
        return {
            "kind": self.kind.value,
            "total_units": self.total_units,
            "seed": self.seed,
            "weight": self.weight,
            "bias": self.bias,
            "step": self.step,
            "loss_sum": self.loss_sum,
            "learning_rate": self.learning_rate,
        }

    def restore(self, state: Dict[str, Any]) -> None:
        if state.get("kind") != self.kind.value:
            raise ValueError(f"cannot restore {state.get('kind')} into {self.kind.value}")
        if int(state["total_units"]) != self.total_units:
            raise ValueError("workload total_units mismatch")
        if int(state["seed"]) != self.seed:
            raise ValueError("workload seed mismatch")
        self.weight = float(state["weight"])
        self.bias = float(state["bias"])
        self.step = int(state["step"])
        self.loss_sum = float(state["loss_sum"])
        self.learning_rate = float(state["learning_rate"])

    def output(self) -> Dict[str, Any]:
        return {
            "kind": self.kind.value,
            "weight": round(self.weight, 12),
            "bias": round(self.bias, 12),
            "loss": round(self.loss_sum / max(1, self.step), 12),
            "steps": self.step,
        }


def make_workload(kind: WorkloadKind, seed: int, total_units: int) -> Workload:
    if total_units <= 0:
        raise ValueError("total_units must be positive")
    if kind == WorkloadKind.COUNTING:
        return CountingWorkload(total_units=total_units)
    if kind == WorkloadKind.TRAINING:
        return TrainingWorkload(total_units=total_units, seed=seed)
    raise ValueError(f"unknown workload kind: {kind}")


def workload_from_state(kind: WorkloadKind, seed: int, total_units: int, state: Dict[str, Any]) -> Workload:
    workload = make_workload(kind, seed, total_units)
    workload.restore(state)
    return workload
