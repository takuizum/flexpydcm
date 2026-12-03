"""Real data sets for examples and checks.

Both data sets are widely analysed with diagnostic classification models and ship with the R
packages CDM (``data.ecpe``, ``fraction.subtraction.data``) and GDINA (``realdata_ECPE``,
``realdata_Tatsuoka1990``). The files bundled here come from the R package edmdata 1.3.0
(MIT License; see ``flexpydcm/data/LICENSE-edmdata``) and are identical to the copies in CDM
and GDINA.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources

import pandas as pd

__all__ = ["Dataset", "load_ecpe", "load_fraction_subtraction"]


@dataclass(frozen=True, eq=False)
class Dataset:
    """Item responses with their Q-matrix."""

    responses: pd.DataFrame
    """Responses coded 0/1, one row per person and one column per item."""
    q_matrix: pd.DataFrame
    """Q-matrix coded 0/1: index = items, columns = attributes."""
    description: str
    """Source and meaning of the attributes."""


def _read(name: str, *, index: bool) -> pd.DataFrame:
    path = resources.files("flexpydcm") / "data" / name
    with path.open("r", encoding="utf-8") as handle:
        return pd.read_csv(handle, index_col=0 if index else None)


def load_ecpe() -> Dataset:
    """Grammar section of the Examination for the Certificate of Proficiency in English (ECPE).

    2,922 persons, 28 items and 3 attributes: ``morphosyntactic``, ``cohesive`` and
    ``lexical`` rules (Templin & Hoffman, 2013). The items are named ``E1`` to ``E28`` as in
    R CDM's ``data.ecpe``.

    Returns
    -------
    Dataset

    References
    ----------
    Templin, J., & Hoffman, L. (2013). Obtaining diagnostic classification model estimates
    using Mplus. *Educational Measurement: Issues and Practice*, 32(2), 37-50.
    """
    return Dataset(
        responses=_read("ecpe_responses.csv", index=False),
        q_matrix=_read("ecpe_q_matrix.csv", index=True),
        description=(
            "ECPE grammar section (Templin & Hoffman, 2013): 2922 persons, 28 items, "
            "attributes morphosyntactic, cohesive and lexical rules."
        ),
    )


def load_fraction_subtraction() -> Dataset:
    """Tatsuoka's fraction subtraction data.

    536 middle-school students, 20 items and 8 attributes, with the Q-matrix of de la Torre
    and Douglas (2004) and DeCarlo (2011). The attributes are

    - ``convert_whole``: convert a whole number to a fraction,
    - ``separate_whole``: separate a whole number from a fraction,
    - ``simplify_first``: simplify before subtracting,
    - ``common_denominator``: find a common denominator,
    - ``borrow_whole``: borrow from the whole number part,
    - ``column_borrow``: column borrow to subtract the second numerator from the first,
    - ``subtract_numerators``: subtract numerators,
    - ``reduce_answer``: reduce answers to simplest form.

    The items are named ``F1`` to ``F20``.

    Returns
    -------
    Dataset

    References
    ----------
    Tatsuoka, K. K. (1990). Toward an integration of item-response theory and cognitive error
    diagnosis. In N. Frederiksen, R. Glaser, A. Lesgold, & M. Shafto (Eds.), *Diagnostic
    monitoring of skill and knowledge acquisition* (pp. 453-488). Erlbaum.

    de la Torre, J., & Douglas, J. A. (2004). Higher-order latent trait models for cognitive
    diagnosis. *Psychometrika*, 69(3), 333-353.

    DeCarlo, L. T. (2011). On the analysis of fraction subtraction data: The DINA model,
    classification, latent class sizes, and the Q-matrix. *Applied Psychological
    Measurement*, 35(1), 8-26.
    """
    return Dataset(
        responses=_read("fraction_subtraction_responses.csv", index=False),
        q_matrix=_read("fraction_subtraction_q_matrix.csv", index=True),
        description=(
            "Tatsuoka's fraction subtraction data: 536 persons, 20 items, 8 attributes "
            "(Q-matrix of de la Torre & Douglas, 2004)."
        ),
    )
