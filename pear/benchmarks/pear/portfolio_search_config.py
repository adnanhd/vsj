"""Pure, validation-only portfolio search policy; no execution or file I/O.

Run both gate arms on authors' seeds 0--4 BEFORE screening. A controller must
call ``require_gate`` and let its ValueError stop the campaign on any failure.
Both selection entry points also enforce that gate. Every trial uses the full
100-epoch budget with the released early-stopping patience of 10 (not a smoke
budget); early stopping need not actually reach epoch 100. No seed promotion,
test scoring, PEAR tuning, retries, or third search stage is part of this policy.

Rows contain arm.record(), complete=True, validation_mean_percent,
worst_seed_validation_percent, and ordered per_seed records with seed and
validation_percent. Each percentage is 100 * the native normalized-regret
ratio, NOT MSE, raw regret, or a percentage change against PEAR. Aggregates are
checked against all five seed values; only those values determine ranking.
Optional completion/exit flags are checked when present. Failed and incomplete
observations remain in validation_report()['rows'], never in its ranking.

Only the shared seed constant is imported: protocol.PEAR_LEARNING_RATE is the
KNAPSACK rate, not the released portfolio rate of .001. mu affects the VSJ
backward only; forward risk aversion remains 2 for every arm. This module is a
configuration contract, not a replacement training worker or controller.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
import json
import math
import re
from statistics import mean

from benchmarks.pear.protocol import BENCHMARK_SEEDS


METRICS = ("covariance", "diagonal", "identity", "entropy", "risk_entropy")
PRIORS = ("covariance", "diagonal", "identity")
# Supported geometry is broader than the historical, immutable screening grid.
# The separate factorial policy opts into these choices without expanding the
# legacy 200-training budget or changing its 30 screening arms.
SUPPORTED_METRICS = SUPPORTED_PRIORS = (*METRICS, "log_barrier")
MU_VALUES = (0.0, 1e-6, 1e-4, 1e-2, 0.1, 1.0, 10.0)
LR_VALUES = (0.0003, 0.003)
NI_VALUES = (0.01, 0.1)
LR_BOUNDS = (0.0001, 0.01)  # Inclusive; never applied to tune PEAR/matched.
PORTFOLIO_LEARNING_RATE = 0.001
TRAINING_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10
FORWARD_RISK_AVERSION = 2.0
STABILITY_FACTOR = 1.5
TOTAL_MAX = 200
BUDGET = {"gate": 10, "screen": 150, "interactions_max": 40, "total_max": TOTAL_MAX}


def _finite_number(value):
    """JSON numbers only: reject bools, numeric strings, NaN and infinity."""
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class PortfolioArm:
    name: str
    family: str
    mu: float = 0.01
    lr: float = PORTFOLIO_LEARNING_RATE
    metric: str = "covariance"
    prior: str = "covariance"
    ni: float = 0.0

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Za-z0-9_]+", self.name):
            raise ValueError("Arm names must be safe, nonempty path components")
        if self.family not in ("pear", "matched", "native", "vjp"):
            raise ValueError("Unsupported portfolio family")
        for field in ("mu", "lr", "ni"):
            value = getattr(self, field)
            if not _finite_number(value) or value < 0:
                raise ValueError(f"{field} must be an actual finite nonnegative number")
            # Canonicalize integer-valued floats and negative zero for identity.
            object.__setattr__(self, field, float(value) if value else 0.0)
        if not LR_BOUNDS[0] <= self.lr <= LR_BOUNDS[1]:
            raise ValueError("lr must be in the inclusive range [0.0001, 0.01]")
        if self.metric not in SUPPORTED_METRICS or self.prior not in SUPPORTED_PRIORS:
            raise ValueError("Unsupported portfolio metric or prior")
        if self.ni not in (0.0, *NI_VALUES):
            raise ValueError("Native NI must be 0, 0.01 or 0.1")
        if self.family in ("pear", "matched") and (
            self.mu, self.lr, self.metric, self.prior, self.ni
        ) != (0.0, PORTFOLIO_LEARNING_RATE, "covariance", "covariance", 0.0):
            raise ValueError("PEAR and matched controls are fixed, including mu=0")
        if self.family == "vjp" and (self.prior != "covariance" or self.ni != 0):
            raise ValueError("VJP's ignored prior stays covariance; NI is native-only")

    def record(self):
        """Return a fresh JSON-serializable dictionary of every field."""
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        """Validate a dictionary; unknown fields are rejected, not discarded."""
        if not isinstance(value, Mapping):
            raise ValueError("Arm record must be a mapping")
        try:
            return cls(**dict(value))
        except TypeError as exc:
            raise ValueError("Unknown or missing arm fields") from exc

    @classmethod
    def from_record(cls, value):
        return cls.from_dict(value)


def validate_search_arm(arm):
    """Return a validated arm from either a PortfolioArm or its record."""
    return PortfolioArm.from_dict(arm.record() if isinstance(arm, PortfolioArm) else arm)


def identity(arm):
    """Canonical configuration identity ignores ONLY the display name."""
    fields = validate_search_arm(arm).record()
    del fields["name"]
    return json.dumps(fields, sort_keys=True, separators=(",", ":"), allow_nan=False)


PEAR = PortfolioArm("pear_reference", "pear", mu=0)
MATCHED = PortfolioArm("vsj_matched", "matched", mu=0)
NATIVE = PortfolioArm("ref_native", "native")
VJP = PortfolioArm("ref_vjp", "vjp")
GATE_ARMS = (PEAR, MATCHED)
_MU_TAGS = ("0", "1em6", "1em4", "1em2", "0p1", "1", "10")
SCREEN_ARMS = (
    *(base if mu == base.mu else replace(base, name=f"s_{base.family}_mu_{tag}", mu=mu)
      for base in (NATIVE, VJP) for tag, mu in zip(_MU_TAGS, MU_VALUES)),
    *(replace(base, name=f"s_{base.family}_lr_{tag}", lr=lr)
      for base in (NATIVE, VJP) for tag, lr in (("0003", 0.0003), ("003", 0.003))),
    *(replace(base, name=f"s_{base.family}_metric_{metric}", metric=metric)
      for base in (NATIVE, VJP) for metric in METRICS[1:]),
    *(replace(NATIVE, name=f"s_native_prior_{prior}", prior=prior) for prior in PRIORS[1:]),
    *(replace(NATIVE, name=f"s_native_ni_{tag}", ni=ni)
      for tag, ni in (("001", 0.01), ("01", 0.1))),
)
_SCREEN_IDENTITIES = frozenset(identity(arm) for arm in SCREEN_ARMS)
_DECLARED_IDENTITIES = _SCREEN_IDENTITIES | frozenset(identity(arm) for arm in GATE_ARMS)

SELECTION_RULE = (
    "Ten fixed PEAR/matched gate trials, then 150 screen trials, then at most 40 "
    "interaction trials; every arm uses authors' seeds 0--4 with 100 epochs and "
    "native early stopping patience 10. Require complete, successful, finite, "
    "ordered five-seed validation; mean normalized regret ratio times 100 is "
    "minimized, ties by configuration identity then name. Require worst seed "
    "<=1.5 times the original same-family mu=.01/lr=.001/covariance/NI=0 "
    "incumbent's worst seed, including for interaction results and finalists. "
    "Keep all outcomes; incomplete/failed/unstable arms cannot be ranked. "
    "Interaction parents are single-axis SCREEN arms only. Select best stable "
    "nondefault metric and best stable nondefault metric/prior geometry even "
    "if worse than base (predeclared exploration); LR and mu pools include base. "
    "Per family: metric x best LR at base mu; selected geometry at base mu*.1 "
    "and base mu*10; best mu x best LR. Native's first slot instead uses best "
    "positive NI x best LR only if NI strictly beats base AND the selected "
    "metric (or base if no eligible metric). Ties do not enable NI. Skip any "
    "existing configuration without replacement or fallback; at most four "
    "interactions per family, no third stage. No tests or PEAR winner search."
)


def training_config(arm):
    """Native checkpoint settings; forward risk is FORWARD_RISK_AVERSION.

    Only VSJ learning rates vary. All other released training/solver settings
    must remain unchanged in the consumer; mu must never set forward risk.
    """
    arm = validate_search_arm(arm)
    return {
        "seq_len": 63, "pred_len": 21, "n_epochs": TRAINING_EPOCHS,
        "batch_size": 64, "lr": arm.lr, "patience": EARLY_STOPPING_PATIENCE,
        "n_assets": 89, "projection_backend": None,
    }


def method_kind(arm):
    arm = validate_search_arm(arm)
    if arm.family == "pear":
        return "released PEAR"
    if arm.family == "matched":
        return "PEAR-matched VSJ control (not pure task-loss VSJ)"
    if arm.family == "vjp":
        return "PEAR-input VSJ VJP"
    return "native VSJ + NI hybrid" if arm.ni else "native three-tuple VSJ"


def _reject_test_flag(record):
    # Do not inspect test score payloads, even when they are present.
    if "test_evaluated" in record and record["test_evaluated"] is not False:
        raise ValueError("Selection is validation-only: test_evaluated must be False or absent")


def _success_problem(record):
    for key in ("complete", "success"):
        if key in record and record[key] is not True:
            return f"{key} is not True"
    if "failed" in record and record["failed"] is not False:
        return "failed is not False"
    if "status" in record and record["status"] not in ("completed", "success", "succeeded", "ok"):
        return "unsuccessful status"
    for key in ("returncode", "exit_code"):
        if key in record and (type(record[key]) is not int or record[key] != 0):
            return f"unsuccessful {key}"
    return None


def _validation_problem(row):
    if row.get("complete") is not True:
        return "incomplete arm"
    problem = _success_problem(row)
    if problem:
        return problem
    records = row.get("per_seed")
    if not isinstance(records, (list, tuple)) or len(records) != len(BENCHMARK_SEEDS):
        return "require all five ordered author seeds 0--4"
    for seed, record in zip(BENCHMARK_SEEDS, records):
        if not isinstance(record, Mapping) or type(record.get("seed")) is not int or record["seed"] != seed:
            return "require all five ordered author seeds 0--4"
        problem = _success_problem(record)
        if problem:
            return f"seed {seed}: {problem}"
        if not _finite_number(record.get("validation_percent")):
            return f"seed {seed}: validation must be an actual finite number"
    scores = [record["validation_percent"] for record in records]
    for key, expected in (("validation_mean_percent", mean(scores)),
                          ("worst_seed_validation_percent", max(scores))):
        if not _finite_number(row.get(key)) or not math.isclose(
            row[key], expected, rel_tol=1e-12, abs_tol=1e-12
        ):
            return f"{key} disagrees with the five seed values or is nonfinite"
    return None


def _records(rows):
    records, names, identities = [], set(), set()
    extra_counts = {"native": 0, "vjp": 0}
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("Validation rows must be mappings")
        _reject_test_flag(row)
        seed_records = row.get("per_seed")
        if isinstance(seed_records, (list, tuple)):
            for record in seed_records:
                if isinstance(record, Mapping):
                    _reject_test_flag(record)
        arm = validate_search_arm(row.get("arm"))
        key = identity(arm)
        if arm.name in names or key in identities:
            raise ValueError("Duplicate arm name or configuration identity")
        names.add(arm.name)
        identities.add(key)
        if key not in _DECLARED_IDENTITIES:
            extra_counts[arm.family] += 1
            if extra_counts[arm.family] > 4:
                raise ValueError("At most four interaction arms per family are allowed")
        records.append((row, arm))
        if len(records) * len(BENCHMARK_SEEDS) > TOTAL_MAX:
            raise ValueError("Total full-training trial budget exceeded")
    return records


def _require_complete(records, arm, role):
    reference = next((row for row, candidate in records if identity(candidate) == identity(arm)), None)
    if reference is None:
        raise ValueError(f"Missing {role}: {arm.name}; stop the controller")
    problem = _validation_problem(reference)
    if problem:
        raise ValueError(f"Failed {role}: {arm.name}: {problem}; stop the controller")
    return reference


def _require_gate(records):
    for arm in GATE_ARMS:
        _require_complete(records, arm, "gate")


def require_gate(rows):
    """Raise on a missing/failed gate; return None only after all ten successes."""
    _require_gate(_records(rows))


def _rank_key(row):
    # Rank recomputed seed means, never a rounded or stale supplied aggregate.
    return (mean(record["validation_percent"] for record in row["per_seed"]),
            identity(row["arm"]), row["arm"]["name"])


def validation_report(rows):
    """Return all rows, stable VSJ ranking and exclusion reasons without mutation.

    Gate or original-incumbent failures raise, rather than inventing a stability
    baseline from surviving configurations. Missing optional success flags mean
    the consumer's complete=True attests successful completion; explicit failure
    flags always override it. The report retains original row objects verbatim.
    """
    records = _records(rows)
    _require_gate(records)
    limits = {}
    for base in (NATIVE, VJP):
        reference = _require_complete(records, base, "family incumbent")
        limit = STABILITY_FACTOR * max(value["validation_percent"] for value in reference["per_seed"])
        if not math.isfinite(limit):
            raise ValueError("Nonfinite family stability limit")
        limits[base.family] = limit
    ranking, excluded = [], []
    for row, arm in records:
        problem = _validation_problem(row)
        if arm.family not in limits:
            continue  # Fixed controls are never candidates in a winner hunt.
        if problem is None and max(value["validation_percent"] for value in row["per_seed"]) > limits[arm.family]:
            problem = "worst seed exceeds original family incumbent stability limit"
        if problem is None:
            ranking.append(row)
        else:
            excluded.append({"arm": arm.record(), "reason": problem})
    return {
        "rows": [row for row, _ in records],
        "ranking": sorted(ranking, key=_rank_key),
        "excluded": excluded,
        "stability_limits_percent": limits,
        "seeds": list(BENCHMARK_SEEDS),
        "test_evaluated": False,
        "selection_rule": SELECTION_RULE,
    }


def _axis_rows(rows, base, axis, include_base=False):
    fields = ("family", "mu", "lr", "metric", "prior", "ni")
    result = []
    for row in rows:
        arm = validate_search_arm(row["arm"])
        if all(getattr(arm, key) == getattr(base, key) for key in fields if key != axis):
            if include_base or getattr(arm, axis) != getattr(base, axis):
                result.append(row)
    return result


def _best(rows):
    return min(rows, key=_rank_key) if rows else None


def interaction_design(rows):
    """At most eight unseen arms, in native then VJP and declared slot order.

    Only gate/screen rows are accepted, so results of this stage cannot seed a
    further stage. Missing/failed components produce fewer arms, not backfill.
    Declared screen identities remain reserved even if their results are absent.
    The returned rows/exclusions retain poor outcomes for the consumer's report.
    """
    rows = list(rows)
    report = validation_report(rows)
    if any(identity(row["arm"]) not in _DECLARED_IDENTITIES for row in rows):
        raise ValueError("Interactions use screen validation only; no third search stage")
    seen = set(_DECLARED_IDENTITIES)
    names = {arm.name for arm in GATE_ARMS + SCREEN_ARMS} | {row["arm"]["name"] for row in rows}
    entries = []

    def add(arm, slot, parents):
        key = identity(arm)
        if key in seen:
            return
        stem = f"i_{arm.family}_{slot}"
        name, suffix = stem, 2
        while name in names:
            name, suffix = f"{stem}_{suffix}", suffix + 1
        arm = replace(arm, name=name)
        entries.append({
            "arm": arm.record(), "slot": slot,
            "parents": [parent["arm"]["name"] for parent in parents],
            "stability_limit_percent": report["stability_limits_percent"][arm.family],
        })
        seen.add(key)
        names.add(name)

    for base in (NATIVE, VJP):
        eligible = [row for row in report["ranking"] if row["arm"]["family"] == base.family]
        reference = next(row for row in rows if identity(row["arm"]) == identity(base))
        metric = _best(_axis_rows(eligible, base, "metric"))
        geometry = _best(_axis_rows(eligible, base, "metric") + _axis_rows(eligible, base, "prior"))
        rate = _best(_axis_rows(eligible, base, "lr", include_base=True))
        mu = _best(_axis_rows(eligible, base, "mu", include_base=True))
        injection = _best(_axis_rows(eligible, base, "ni")) if base.family == "native" else None
        first, slot = metric, "metric_lr"
        if injection is not None and _rank_key(injection)[0] < min(
            _rank_key(reference)[0], _rank_key(metric if metric is not None else reference)[0]
        ):
            first, slot = injection, "ni_lr"
        if first is not None and rate is not None:
            add(replace(PortfolioArm.from_dict(first["arm"]), lr=rate["arm"]["lr"]), slot, [first, rate])
        if geometry is not None:
            for factor, slot in ((0.1, "geometry_mu_0p1"), (10.0, "geometry_mu_10")):
                add(replace(PortfolioArm.from_dict(geometry["arm"]), mu=base.mu * factor),
                    slot, [geometry, reference])
        if mu is not None and rate is not None:
            add(replace(PortfolioArm.from_dict(mu["arm"]), lr=rate["arm"]["lr"]), "mu_lr", [mu, rate])
    return {
        "entries": entries, "seeds": list(BENCHMARK_SEEDS), "test_evaluated": False,
        "trials": len(entries) * len(BENCHMARK_SEEDS),
        "planned_total_trials": BUDGET["gate"] + BUDGET["screen"] + len(entries) * len(BENCHMARK_SEEDS),
        "selection_rule": SELECTION_RULE, "rows": report["rows"], "excluded": report["excluded"],
    }


def selected_finalists(rows):
    """Return original best rows, retaining a separate NI-free native finalist."""
    ranking = validation_report(rows)["ranking"]
    groups = {
        "native_three_tuple": [row for row in ranking if row["arm"]["family"] == "native" and row["arm"]["ni"] == 0],
        "native_family": [row for row in ranking if row["arm"]["family"] == "native"],
        "vjp": [row for row in ranking if row["arm"]["family"] == "vjp"],
    }
    if any(not candidates for candidates in groups.values()):
        raise ValueError("No complete stable finalist in a required VSJ family")
    return {name: candidates[0] for name, candidates in groups.items()}