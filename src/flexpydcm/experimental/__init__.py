"""Experimental estimators: Bayesian estimation by Gibbs sampling.

Everything here may change without a deprecation period; calling an estimator emits
:class:`ExperimentalWarning` (a :class:`~flexpydcm.errors.FlexpydcmWarning`). Import it
explicitly: ``from flexpydcm.experimental import fit_gibbs``.
"""

from __future__ import annotations

from flexpydcm.experimental import diagnostics
from flexpydcm.experimental._checks import LabelSwitching, PosteriorPredictiveCheck
from flexpydcm.experimental._warnings import ExperimentalWarning, MissingDependencyError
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
from flexpydcm.experimental.gibbs_mc_sdt import MCSDTGibbsResult, fit_mc_sdt_gibbs
from flexpydcm.experimental.gibbs_q import QMatrixGibbsResult, estimate_q_matrix_gibbs

__all__ = [
    "ExperimentalWarning",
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
    "estimate_q_matrix_gibbs",
    "fit_gibbs",
    "fit_mc_sdt_gibbs",
    "mcse_mean",
    "mcse_sd",
    "rhat",
    "rhat_basic",
]
