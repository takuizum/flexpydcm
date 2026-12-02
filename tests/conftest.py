import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

Q_MATRIX = np.array(
    [
        [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [1, 0, 0], [0, 1, 0], [0, 0, 1],
        [1, 1, 0], [1, 0, 1], [0, 1, 1],
        [1, 1, 0], [1, 0, 1], [0, 1, 1],
        [1, 1, 1], [1, 1, 1],
    ]
)  # fmt: skip


@pytest.fixture
def q_matrix() -> np.ndarray:
    return Q_MATRIX


def numpy_loglik(result, responses) -> float:
    """Marginal log-likelihood recomputed without JAX."""
    probs = result.item_class_probs
    values = np.asarray(responses, dtype=float)
    observed = ~np.isnan(values)
    x = np.where(observed, values, 0)
    loglik = (observed * x) @ np.log(probs) + (observed * (1 - x)) @ np.log1p(-probs)
    return float(np.log(np.exp(loglik) @ result.class_probs).sum())
