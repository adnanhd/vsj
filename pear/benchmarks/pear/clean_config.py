"""Binary-knapsack protocol constants and the PEAR arm used by clean_worker.py."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Arm:
    name: str
    backward: str
    learning_rate: float = 0.01
    mu: float = 0.1
    entropy_metric: bool = False
    seeds: tuple[int, ...] = (0, 1, 2)
    evaluate_test: bool = False
    vjp_source: str = "pear"
    metric_style: str = "curvature"
    vjp_strength: float = 1.0
    prediction_anchor: float = 0.0
    ni_strength: float = 0.0
    source_ni: float | None = None
    prior_style: str = "curvature"
    capacity_mu_scale: float = 1.0
    signal: str = "decision"

    def record(self):
        return asdict(self)


ARMS = (Arm("pear_native", "native", seeds=tuple(range(5)), evaluate_test=True),)
ARM_BY_NAME = {arm.name: arm for arm in ARMS}
TRAIN_SIZE, VAL_SIZE, TEST_SIZE = 1000, 500, 500
BATCH_SIZE, MAX_EPOCHS, MAX_SECONDS = 32, 10000, 600
CURVATURE, RIDGE, INJECTION, DELTA, EPSILON = 0.1, 1e-8, 0.1, 1e-6, 0.01


def validate_degree(degree):
    """Accept only the released integer polynomial degrees, never bool/float."""
    if type(degree) is not int or degree not in (4, 6, 8):
        raise ValueError("Degree must be an integer in (4, 6, 8)")
    return degree


def cache_name(seed, degree=8):
    degree = validate_degree(degree)
    return f"ks_seed{seed}_n2000_feat5_deg{degree}_noise0.0_items100.npz"


def cpu_partitions(allowed, workers, topology=Path("/sys/devices/system/cpu")):
    """Keep SMT siblings together; do not assign sibling threads to rivals."""
    cores = {}
    for cpu in sorted(allowed):
        folder = topology / f"cpu{cpu}" / "topology"
        try:
            key = (
                int((folder / "physical_package_id").read_text()),
                int((folder / "core_id").read_text()),
            )
        except FileNotFoundError:
            key = (0, cpu)
        cores.setdefault(key, []).append(cpu)
    groups = list(cores.values())
    if len(groups) < workers:
        raise ValueError("Need at least one distinct physical core per worker")
    return [
        sorted(cpu for group in groups[i::workers] for cpu in group)
        for i in range(workers)
    ]