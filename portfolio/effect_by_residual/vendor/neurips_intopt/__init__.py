"""The AUTHOR's own IntOpt, vendored verbatim.

Mandi & Guns, "Interior Point Solving for LP-based prediction+optimisation",
NeurIPS 2020 -- https://github.com/JayMan91/NeurIPSIntopt, MIT (c) 2020 JayMan91,
see LICENSE beside this file. Only the import of ``remove_redundancy`` is made
relative; nothing else is touched, which is the point: a subsumption claim
against the method should be against the method's own code, not against a
benchmark's adaptation of it.

Why it is here rather than reusing ``vendor/intopt``: that one came through
predopt, and predopt's copy is what the Table 2 pairing already uses, so it
cannot also be the independent reference. Held side by side, the two agree on
the structure that decides the intopt row -- BOTH standardize the problem by
adding slack variables (``_get_Abc``) and BOTH crop the answer back with
``x = x[:n_x]  # all the rest of the variables were artificial``. So the
2n-to-n restriction is the method's, not predopt's, which is what this vendoring
was fetched to settle.
"""

from .ip_model_alter import IPOfunc

__all__ = ["IPOfunc"]
