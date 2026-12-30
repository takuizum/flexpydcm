"""flexpydcm: diagnostic classification models, built on JAX.

The analyses that need no model (``item_analysis``, ``coefficient_alpha``, ``mantel_haenszel``,
...) are defined in flexpyctt and re-exported here.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from flexpyctt.dif import DIFResult, logistic_dif, mantel_haenszel
from flexpyctt.item_analysis import (
    AlphaResult,
    OmegaResult,
    coefficient_alpha,
    coefficient_omega,
    distractor_analysis,
    item_analysis,
    score_responses,
)

from flexpydcm import datasets, errors
from flexpydcm._history import History
from flexpydcm._identifiability import QMatrixIdentifiability, check_identifiability
from flexpydcm._logit_vb import LogitVBFitResult
from flexpydcm._longitudinal import LongitudinalFitResult, LongitudinalVBFitResult
from flexpydcm._mc_rdina import UtilityVBFitResult
from flexpydcm._multilevel import MultilevelFitResult
from flexpydcm.ability_linking import (
    AbilityChainResult,
    AbilityLinkResult,
    chain_ability_links,
    link_abilities,
)
from flexpydcm.bootstrap import BootstrapResult
from flexpydcm.cache import enable_compilation_cache
from flexpydcm.compare import compare_fits
from flexpydcm.dif import DIFScreenResult, dif_effect_sizes, dif_screen
from flexpydcm.dimensionality import (
    AttributeNumberComparison,
    ParallelAnalysis,
    compare_n_attributes,
    parallel_analysis,
)
from flexpydcm.equating import EquatingResult, equate_observed_scores, score_distribution
from flexpydcm.fit import fit
from flexpydcm.items import ACDM, DINA, DINO, FAM, GDINA, GDM, LLM, RRUM, SPCDM, ItemModel
from flexpydcm.latent import (
    BayesNet,
    HigherOrder,
    Independent,
    LatentSpec,
    LogLinear,
    Saturated,
    Tetrachoric,
)
from flexpydcm.linking import (
    CommonItemScreeningResult,
    LinkedFitResult,
    fix_common_items,
    propagate_bank_uncertainty,
    screen_common_items,
)
from flexpydcm.mc_sdt import MCSDTResult, fit_mc_sdt
from flexpydcm.method import EM, VB
from flexpydcm.model import Model
from flexpydcm.nonparametric import (
    GNPC,
    MCNPC,
    NPC,
    GNPCResult,
    MCNPCResult,
    NPCResult,
    QRefinement,
    classify,
    refine_q_matrix,
)
from flexpydcm.plausible import PooledEstimate, pool_plausible_values
from flexpydcm.priors import BetaPrior, DirichletPrior, NormalPrior
from flexpydcm.q_estimation import (
    FactorLoading,
    FactorLoadingEstimate,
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
    "FAM",
    "GDINA",
    "GDM",
    "GNPC",
    "LLM",
    "MCNPC",
    "NPC",
    "RRUM",
    "SPCDM",
    "VB",
    "AbilityChainResult",
    "AbilityLinkResult",
    "AlphaResult",
    "AttributeNumberComparison",
    "BayesNet",
    "BetaPrior",
    "BootstrapResult",
    "ClassificationAccuracy",
    "CommonItemScreeningResult",
    "DIFResult",
    "DIFScreenResult",
    "DirichletPrior",
    "EquatingResult",
    "FactorLoading",
    "FactorLoadingEstimate",
    "FitResult",
    "GNPCResult",
    "HigherOrder",
    "History",
    "Independent",
    "ItemModel",
    "LatentSpec",
    "LinkedFitResult",
    "LogLinear",
    "LogitVBFitResult",
    "LongitudinalFitResult",
    "LongitudinalVBFitResult",
    "MCNPCResult",
    "MCSDTResult",
    "Model",
    "MultilevelFitResult",
    "NPCResult",
    "NormalPrior",
    "OmegaResult",
    "ParallelAnalysis",
    "PenalizedEM",
    "PenalizedEMEstimate",
    "PooledEstimate",
    "QMatrixEstimate",
    "QMatrixIdentifiability",
    "QMatrixValidation",
    "QRefinement",
    "Saturated",
    "SimulatedData",
    "StochasticVB",
    "StochasticVBEstimate",
    "Tetrachoric",
    "UtilityVBFitResult",
    "VBFitResult",
    "__version__",
    "align_q_matrix",
    "chain_ability_links",
    "check_identifiability",
    "classify",
    "coefficient_alpha",
    "coefficient_omega",
    "compare_fits",
    "compare_n_attributes",
    "datasets",
    "dif_effect_sizes",
    "dif_screen",
    "distractor_analysis",
    "enable_compilation_cache",
    "equate_observed_scores",
    "errors",
    "estimate_q_matrix",
    "fit",
    "fit_mc_sdt",
    "fix_common_items",
    "item_analysis",
    "link_abilities",
    "logistic_dif",
    "lr_test",
    "mantel_haenszel",
    "parallel_analysis",
    "pool_plausible_values",
    "propagate_bank_uncertainty",
    "refine_q_matrix",
    "score_distribution",
    "score_responses",
    "screen_common_items",
    "simulate",
]
