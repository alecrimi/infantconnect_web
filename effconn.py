
# effconn.py
"""
Effective-connectivity estimators.

Provides:
    compute_granger(data, lag=5)
        -> (n_channels, n_channels) matrix

    compute_transfer_entropy(data, bins=4, lag=1)
        -> (n_channels, n_channels) matrix

    compute_effective_connectivity(data, method='granger', **kwargs)

Conventions
-----------
* data is (n_samples, n_channels).
* Returned matrix M is directed:
      M[i, j] measures influence from j -> i.

* compute_granger returns -log10(p-value).
  Values >= 1.3 indicate nominal significance at p < 0.05.

* compute_transfer_entropy returns natural-log TE (nats).

Dependencies
------------
    pip install numpy statsmodels
"""

import numpy as np
from statsmodels.regression.linear_model import OLS


# ---------------------------------------------------------------------------
# Granger causality (optimized Statsmodels OLS implementation)
# ---------------------------------------------------------------------------
def compute_granger(data, lag=5):
    """
    Pairwise Granger causality using Statsmodels OLS.

    Fits reduced and full OLS models and uses Statsmodels'
    compare_f_test() to obtain the nested-model F-test.

    The reduced model contains the target's own past.
    The full model additionally contains the source's past.

    Parameters
    ----------
    data : ndarray, shape (n_samples, n_channels)
        Multivariate time series.
    lag : int
        Number of autoregressive lags.

    Returns
    -------
    matrix : ndarray, shape (n_channels, n_channels)
        matrix[i, j] = -log10(p-value) for j -> i.

        Larger values indicate stronger statistical evidence
        against the null hypothesis of no Granger causality.
    """
    data = np.asarray(data, dtype=float)

    if data.ndim != 2:
        raise ValueError(
            "data must have shape (n_samples, n_channels)"
        )

    T, n = data.shape

    if lag < 1:
        raise ValueError("lag must be >= 1")

    matrix = np.zeros((n, n), dtype=float)

    if n < 2 or T <= 2 * lag + 1:
        return matrix

    if not np.all(np.isfinite(data)):
        raise ValueError(
            "Input data contains NaN or infinite values."
        )

    # -------------------------------------------------------
    # Construct lagged data matrices once.
    # -------------------------------------------------------
    Y = data[lag:]

    lagged = np.column_stack([
        data[lag - l:T - l]
        for l in range(1, lag + 1)
    ])

    # Intercept.
    intercept = np.ones((len(Y), 1))

    # -------------------------------------------------------
    # Pairwise Granger causality.
    # -------------------------------------------------------
    for target in range(n):

        y = Y[:, target]

        # Reduced model: target's own past.
        target_lags = lagged[:, [
            l * n + target
            for l in range(lag)
        ]]

        X_reduced = np.column_stack([
            intercept,
            target_lags
        ])

        try:
            reduced_fit = OLS(
                y,
                X_reduced
            ).fit(method="qr")

        except (
            ValueError,
            np.linalg.LinAlgError
        ):
            continue

        for source in range(n):

            if source == target:
                continue

            # Source's past.
            source_lags = lagged[:, [
                l * n + source
                for l in range(lag)
            ]]

            # Full model: target's past + source's past.
            X_full = np.column_stack([
                X_reduced,
                source_lags
            ])

            try:
                full_fit = OLS(
                    y,
                    X_full
                ).fit(method="qr")

                # Nested-model F-test.
                f_stat, p_value, df_diff = (
                    full_fit.compare_f_test(reduced_fit)
                )

                if not np.isfinite(p_value):
                    continue

                # Avoid log10(0).
                p_value = max(float(p_value), 1e-10)

                # Source -> target.
                matrix[target, source] = -np.log10(p_value)

            except (
                ValueError,
                np.linalg.LinAlgError,
                ZeroDivisionError
            ):
                continue

    return matrix


# ---------------------------------------------------------------------------
# Transfer entropy (pairwise, binned estimator)
# ---------------------------------------------------------------------------
def _quantile_bin(x, bins):
    """
    Discretize x into approximately `bins` quantile bins.

    Robust to ties and constant signals.
    """
    x = np.asarray(x, dtype=float)

    if x.size == 0:
        return np.zeros(0, dtype=int)

    std = x.std()

    if not np.isfinite(std) or std < 1e-12:
        return np.zeros_like(x, dtype=int)

    q = np.quantile(
        x,
        np.linspace(0, 1, bins + 1)[1:-1]
    )

    return np.digitize(x, q)


def _pairwise_te(x_disc, y_disc, bins, lag):
    """
    Transfer entropy X -> Y using a binned plug-in estimator.

    TE = sum p(y_future, y_past, x_past) *
         log[
             p(y_future, y_past, x_past) * p(y_past)
             /
             (p(y_future, y_past) * p(y_past, x_past))
         ]
    """
    n = len(x_disc)

    if n <= lag + 1:
        return 0.0

    x_past = x_disc[:-lag]
    y_past = y_disc[:-lag]
    y_future = y_disc[lag:]

    # Flatten 3D histogram into a single bincount operation.
    flat = (
        y_future * bins * bins
        + y_past * bins
        + x_past
    )

    hist = np.bincount(
        flat,
        minlength=bins ** 3
    ).reshape(bins, bins, bins)

    total = float(hist.sum())

    if total <= 0:
        return 0.0

    joint = hist / total

    p_yp_xp = joint.sum(axis=0)
    p_yf_yp = joint.sum(axis=2)
    p_yp = p_yp_xp.sum(axis=1)

    # Vectorized computation over nonzero joint probabilities.
    yf_idx, yp_idx, xp_idx = np.nonzero(joint)

    pj = joint[yf_idx, yp_idx, xp_idx]

    num = pj * p_yp[yp_idx]

    den = (
        p_yf_yp[yf_idx, yp_idx]
        * p_yp_xp[yp_idx, xp_idx]
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(
            den > 0,
            num / den,
            1.0
        )

        te = float(np.sum(pj * np.log(ratio)))

    return max(te, 0.0)


def compute_transfer_entropy(data, bins=4, lag=1):
    """
    Pairwise transfer entropy.

    Parameters
    ----------
    data : ndarray, shape (n_samples, n_channels)
        Multivariate time series.
    bins : int
        Number of quantization bins per channel.
    lag : int
        Embedding lag in samples.

    Returns
    -------
    matrix : ndarray, shape (n_channels, n_channels)
        matrix[i, j] = TE from j -> i (nats).
    """
    data = np.asarray(data, dtype=float)

    if data.ndim != 2:
        raise ValueError(
            "data must have shape (n_samples, n_channels)"
        )

    if bins < 2:
        raise ValueError("bins must be >= 2")

    if lag < 1:
        raise ValueError("lag must be >= 1")

    if not np.all(np.isfinite(data)):
        raise ValueError(
            "Input data contains NaN or infinite values."
        )

    T, n = data.shape

    matrix = np.zeros((n, n), dtype=float)

    if n < 2 or T <= lag + 2:
        return matrix

    # Discretize each channel once.
    disc = np.column_stack([
        _quantile_bin(data[:, k], bins)
        for k in range(n)
    ])

    for i in range(n):
        for j in range(n):

            if i == j:
                continue

            # Source j -> target i.
            matrix[i, j] = _pairwise_te(
                disc[:, j],
                disc[:, i],
                bins,
                lag
            )

    return matrix


# ---------------------------------------------------------------------------
# Unified entry point
# ---------------------------------------------------------------------------
def compute_effective_connectivity(
    data,
    method="granger",
    **kwargs
):
    """
    Unified effective-connectivity dispatcher.

    Parameters
    ----------
    data : ndarray
        Time series, shape (n_samples, n_channels).

    method : str
        'granger' / 'gc'
        'transfer_entropy' / 'te'

    kwargs
        Parameters passed to the selected estimator.

    Returns
    -------
    matrix : ndarray
        Directed connectivity matrix.
        matrix[i, j] represents j -> i.
    """
    method = method.lower()

    if method in ("granger", "gc"):
        return compute_granger(data, **kwargs)

    if method in ("transfer_entropy", "te"):
        return compute_transfer_entropy(data, **kwargs)

    raise ValueError(
        f"Unknown effective-connectivity method: {method!r}"
    )


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    rng = np.random.default_rng(42)
    n_samples = 3000

    # x0 drives x1 with a one-sample delay.
    # x2 is independent noise.
    x0 = rng.normal(size=n_samples)

    x1 = np.zeros(n_samples)
    x2 = rng.normal(size=n_samples)

    for t in range(1, n_samples):
        x1[t] = (
            0.7 * x1[t - 1]
            + 0.4 * x0[t - 1]
            + 0.1 * rng.normal()
        )

    data = np.column_stack([
        x0,
        x1,
        x2
    ])

    # -------------------------------------------------------
    # Granger causality
    # -------------------------------------------------------
    print("Granger causality (-log10 p):")

    gc = compute_effective_connectivity(
        data,
        method="granger",
        lag=2
    )

    print(np.round(gc, 3))

    # -------------------------------------------------------
    # Transfer entropy
    # -------------------------------------------------------
    print("\nTransfer entropy (nats):")

    te = compute_effective_connectivity(
        data,
        method="transfer_entropy",
        bins=4,
        lag=1
    )

    print(np.round(te, 4))

    print("\nExpected:")
    print("Strong directed edge: 0 -> 1")
    print("Matrix position: [1, 0]")

