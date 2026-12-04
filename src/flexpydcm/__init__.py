"""flexpydcm: diagnostic classification models, built on JAX."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from flexpydcm import datasets, errors
from flexpydcm._identifiability import QMatrixIdentifiability, check_identifiability
from flexpydcm._longitudinal import LongitudinalFitResult
from flexpydcm.fit import fit
from flexpydcm.items import ACDM, DINA, DINO, GDINA, GDM, LLM, RRUM, ItemModel
from flexpydcm.latent import HigherOrder, Independent, LatentSpec, LogLinear, Saturated
from flexpydcm.method import EM, VB
from flexpydcm.model import Model
from flexpydcm.priors import BetaPrior, DirichletPrior
from flexpydcm.q_estimation import (
    PenalizedEM,
    PenalizedEMEstimate,
    QMatrixEstimate,
    StochasticVB,
    StochasticVBEstimate,
    align_q_matrix,
    estimate_q_matrix,
)
from flexpydcm.result import (
    ClassificationAccuracy,
    FitResult,
    QMatrixValidation,
    VBFitResult,
    lr_test,
)
from flexpydcm.simulate import SimulatedData, simulate

try:
    __version__ = version("flexpydcm")
except PackageNotFoundError:  # pragma: no cover - only when running from an unbuilt source tree
    __version__ = "0.0.0+unknown"

__all__ = [
    "ACDM",
    "DINA",
    "DINO",
    "EM",
    "GDINA",
    "GDM",
    "LLM",
    "RRUM",
    "VB",
    "BetaPrior",
    "ClassificationAccuracy",
    "DirichletPrior",
    "FitResult",
    "HigherOrder",
    "Independent",
    "ItemModel",
    "LatentSpec",
    "LogLinear",
    "LongitudinalFitResult",
    "Model",
    "PenalizedEM",
    "PenalizedEMEstimate",
    "QMatrixEstimate",
    "QMatrixIdentifiability",
    "QMatrixValidation",
    "Saturated",
    "SimulatedData",
    "StochasticVB",
    "StochasticVBEstimate",
    "VBFitResult",
    "__version__",
    "align_q_matrix",
    "check_identifiability",
    "datasets",
    "errors",
    "estimate_q_matrix",
    "fit",
    "lr_test",
    "simulate",
]
