"""Surrogate losses for decision-focused learning."""

from effect_by_residual.losses.caching_po import CachingPO
from effect_by_residual.losses.ebr import EbRDBB, EbRFY, EbRIMLE, EbRSPO
from effect_by_residual.losses.fenchel_young import (
    FenchelYoung,
    FenchelYoungFn,
    fenchel_young_loss,
)
from effect_by_residual.losses.identity_update import (
    IdentityUpdate,
    IdentityUpdateFn,
    identity_update,
    identity_update_gradient,
)
from effect_by_residual.losses.jacobian_form import (
    FORM_KEYS,
    JacobianForm,
    JacobianFormFn,
    PathJacobian,
    jacobian_form,
)
from effect_by_residual.losses.ranking import (
    EbRRank,
    argsort_relation,
    error_driven_relation,
)
from effect_by_residual.losses.spo import SPO, SPOFn, spo_loss

__all__ = [
    "EbRSPO",
    "EbRDBB",
    "EbRFY",
    "EbRIMLE",
    "EbRRank",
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
