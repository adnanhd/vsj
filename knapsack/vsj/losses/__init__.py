"""Surrogate losses for decision-focused learning."""

from vsj.losses.caching_po import CachingPO
from vsj.losses.vsj import VSJDBB, VSJFY, VSJIMLE, VSJSPO
from vsj.losses.fenchel_young import (
    FenchelYoung,
    FenchelYoungFn,
    fenchel_young_loss,
)
from vsj.losses.identity_update import (
    IdentityUpdate,
    IdentityUpdateFn,
    identity_update,
    identity_update_gradient,
)
from vsj.losses.jacobian_form import (
    FORM_KEYS,
    JacobianForm,
    JacobianFormFn,
    PathJacobian,
    jacobian_form,
)
from vsj.losses.ranking import (
    VSJRank,
    argsort_relation,
    error_driven_relation,
)
from vsj.losses.spo import SPO, SPOFn, spo_loss

__all__ = [
    "VSJSPO",
    "VSJDBB",
    "VSJFY",
    "VSJIMLE",
    "VSJRank",
    "argsort_relation",
    "error_driven_relation",
    "CachingPO",
    "FenchelYoung",
    "FenchelYoungFn",
    "fenchel_young_loss",
    "IdentityUpdate",
    "IdentityUpdateFn",
    "identity_update",
    "identity_update_gradient",
    "FORM_KEYS",
    "JacobianForm",
    "JacobianFormFn",
    "PathJacobian",
    "jacobian_form",
    "SPO",
    "SPOFn",
    "spo_loss",
]
