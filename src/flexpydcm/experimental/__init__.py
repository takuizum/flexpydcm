"""Experimental estimators: Bayesian estimation by Gibbs sampling.

Everything here may change without a deprecation period; calling an estimator emits
:class:`ExperimentalWarning` (a :class:`~flexpydcm.errors.FlexpydcmWarning`). Import it
explicitly: ``from flexpydcm.experimental import fit_gibbs``.
"""

from __future__ import annotations

from flexpydcm.errors import MissingDependencyError
from flexpydcm.experimental import diagnostics
from flexpydcm.experimental._checks import LabelSwitching, PosteriorPredictiveCheck
from flexpydcm.experimental._warnings import ExperimentalWarning
from flexpydcm.experimental.diagnostics import (
    ess_basic,
    ess_bulk,
    ess_tail,
    mcse_mean,
    mcse_sd,
    rhat,
    rhat_basic,
)
from flexpydcm.experimental.gibbs import GibbsPriors, GibbsResult, fit_gibbs
from flexpydcm.experimental.gibbs_general_q import (
    GeneralQMatrixGibbsResult,
    estimate_general_q_matrix_gibbs,
)
from flexpydcm.experimental.gibbs_mc_sdt import MCSDTGibbsResult, fit_mc_sdt_gibbs
from flexpydcm.experimental.gibbs_q import QMatrixGibbsResult, estimate_q_matrix_gibbs

__all__ = [
    "ExperimentalWarning",
    "GeneralQMatrixGibbsResult",
    "GibbsPriors",
    "GibbsResult",
    "LabelSwitching",
    "MCSDTGibbsResult",
    "MissingDependencyError",
    "PosteriorPredictiveCheck",
    "QMatrixGibbsResult",
    "diagnostics",
    "ess_basic",
    "ess_bulk",
    "ess_tail",
    "estimate_general_q_matrix_gibbs",
    "estimate_q_matrix_gibbs",
    "fit_gibbs",
    "fit_mc_sdt_gibbs",
    "mcse_mean",
    "mcse_sd",
    "rhat",
    "rhat_basic",
]
