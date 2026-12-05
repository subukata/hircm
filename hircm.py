"""HiRCM (hinge-weighted rough c-means): reference implementation with NumPy.

S. Ubukata, M. Okimoto, A. Notsu, K. Honda, "Rough c-means from a single objective function: Uniqueness within a
class of separable objectives and a probabilistic reading of its tolerances" (submitted for publication).

Rough c-means describes a cluster by its lower approximation (the objects that belong to this cluster only) and its
boundary (the objects that it shares with another cluster).  HiRCM obtains both from one objective function with two
tolerances alpha >= 1 and beta >= 0.  With d1 <= d2 the squared distances of an object to its two nearest centers:

  memberships  the object is shared by its two nearest clusters (membership 1/2 in each) if
               d2 < alpha^2 d1 + beta^2, and belongs to its nearest cluster (membership 1) otherwise;
  centers      weighted means with the weight 1 for an object that belongs to one cluster and the weight
               a = 1 / (1 + alpha^2) for a shared object;
  objective    both updates are exact minimizers of J = sum of d1 + a beta^2 (one cluster) or a (d1 + d2) (shared)
               over the objects, so J never increases, and the iteration stops when no membership changes;
               (alpha, beta) = (1, 0) is k-means;
  tolerances   under an equal-weight mixture of isotropic Student-t components with the scale sigma^2 and nu degrees
               of freedom in p dimensions, the rule shares an object exactly when the posterior odds between its two
               nearest components are below rho = tau / (1 - tau) for alpha^2 = rho^(2 / (nu + p)) and
               beta^2 = (alpha^2 - 1) nu sigma^2 (Gaussian components: alpha = 1, beta^2 = 2 sigma^2 ln rho), so
               that both tolerances follow from one confidence level tau and the shape of the clusters.

    import hircm
    result = hircm.fit_confidence(X, n_clusters=3, tau=0.9)    # k-means -> (nu, sigma^2) -> tolerances -> HiRCM
    result = hircm.fit(X, n_clusters=3, alpha=1.3, beta=1.0)   # given tolerances

This file favors clarity over speed.  Ties between equidistant centers go to the smaller index throughout.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["fit", "fit_confidence", "kmeans", "tolerances", "estimate_shape", "objective", "certificate", "kmeanspp",
           "Result"]

NU_GRID = (0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 64.0, 128.0, math.inf)


@dataclass
class Result:
    centers: np.ndarray        # (C, p)
    nearest: np.ndarray        # nearest cluster of every object
    second: np.ndarray         # second cluster of a shared object, -1 for an object that belongs to one cluster
    objective: float           # value of the objective function at the returned memberships and centers
    n_iter: int                # number of membership updates
    converged: bool            # True if the run stopped because no membership changed
    alpha: float = 1.0
    beta: float = 0.0
    nu: float | None = None    # estimates of fit_confidence
    sigma2: float | None = None

    @property
    def shared(self) -> np.ndarray:
        """True for the objects of the boundary."""
        return self.second >= 0

    @property
    def lower(self) -> np.ndarray:
        """Cluster whose lower approximation contains the object, -1 for a shared object."""
        return np.where(self.second < 0, self.nearest, -1)

    @property
    def memberships(self) -> np.ndarray:
        """(n, C) matrix with one entry 1 or two entries 1/2 in every row."""
        n = len(self.nearest)
        U = np.zeros((n, len(self.centers)))
        rows = np.arange(n)
        U[rows, self.nearest] = np.where(self.shared, 0.5, 1.0)
        U[rows[self.shared], self.second[self.shared]] = 0.5
        return U


# ------------------------------------------------------------------------------------------- the two exact updates
def _sqdist(X: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared distances between the objects X (n, p) and the centers B (C, p); the coordinates are added one at a
    time in their order."""
    D = np.zeros((len(X), len(B)))
    for k in range(X.shape[1]):
        D += np.subtract.outer(X[:, k], B[:, k]) ** 2
    return D


def _two_nearest(D: np.ndarray):
    """Nearest and second nearest centers of every object and the squared distances to them."""
    rows = np.arange(len(D))
    c1 = D.argmin(axis=1)
    d1 = D[rows, c1]
    if D.shape[1] == 1:
        return c1, np.zeros_like(c1), d1, np.full(len(D), np.inf)
    rest = D.copy()
    rest[rows, c1] = np.inf
    c2 = rest.argmin(axis=1)
    return c1, c2, d1, rest[rows, c2]


def _memberships(X: np.ndarray, B: np.ndarray, alpha2: float, beta2: float):
    """Membership update: (nearest, second or -1, value of the objective at these memberships and B)."""
    c1, c2, d1, d2 = _two_nearest(_sqdist(X, B))
    a = 1.0 / (1.0 + alpha2)
    shared = d2 < alpha2 * d1 + beta2
    value = float(np.where(shared, a * (d1 + d2), d1 + a * beta2).sum())
    return c1, np.where(shared, c2, -1), value


def _centers(X: np.ndarray, c1: np.ndarray, c2: np.ndarray, a: float, B: np.ndarray) -> np.ndarray:
    """Center update: weighted means; a cluster with no object keeps its center.  The objects are added in their
    order."""
    n = len(X)
    index = np.column_stack([c2, c1]).ravel()
    weight = np.repeat(np.where(c2 >= 0, a, 1.0), 2)
    rows = np.repeat(np.arange(n), 2)
    keep = index >= 0
    total = np.zeros(len(B))
    sums = np.zeros_like(B)
    np.add.at(total, index[keep], weight[keep])
    np.add.at(sums, index[keep], weight[keep, None] * X[rows[keep]])
    new = B.copy()
    filled = total > 0.0
    new[filled] = sums[filled] / total[filled, None]
    return new


# ------------------------------------------------------------------------------------------------------- algorithm
def kmeanspp(X: np.ndarray, n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ seeding (Arthur and Vassilvitskii, 2007): the seeds are objects."""
    n = len(X)
    B = np.empty((n_clusters, X.shape[1]))
    B[0] = X[int(rng.integers(n))]
    closest = _sqdist(X, B[:1])[:, 0]
    for c in range(1, n_clusters):
        cum = np.cumsum(closest)
        if cum[-1] <= 0.0:                     # fewer distinct objects than clusters
            j = int(rng.integers(n))
        else:
            j = min(int(np.searchsorted(cum, rng.random() * cum[-1], side="right")), n - 1)
        B[c] = X[j]
        closest = np.minimum(closest, _sqdist(X, B[c:c + 1])[:, 0])
    return B


def fit(X, n_clusters: int | None = None, alpha: float = 1.0, beta: float = 0.0, init=None, seed: int = 0,
        max_iter: int = 300) -> Result:
    """HiRCM with the tolerances alpha >= 1 and beta >= 0 from the centers init (C, p), or from k-means++ seeds."""
    if alpha < 1.0 or beta < 0.0:
        raise ValueError("need alpha >= 1 and beta >= 0")
    X = np.ascontiguousarray(X, dtype=np.float64)
    if init is None:
        if n_clusters is None:
            raise ValueError("give n_clusters or init")
        B = kmeanspp(X, n_clusters, np.random.default_rng(seed))
    else:
        B = np.array(init, dtype=np.float64)
    alpha2, beta2 = float(alpha) ** 2, float(beta) ** 2
    a = 1.0 / (1.0 + alpha2)
    c1 = c2 = None
    for t in range(max_iter):
        n1, n2, value = _memberships(X, B, alpha2, beta2)
        if c1 is not None and np.array_equal(n1, c1) and np.array_equal(n2, c2):
            return Result(B, c1, c2, value, t + 1, True, float(alpha), float(beta))
        c1, c2 = n1, n2
        B = _centers(X, c1, c2, a, B)
    n1, n2, value = _memberships(X, B, alpha2, beta2)       # memberships of the final centers
    converged = np.array_equal(n1, c1) and np.array_equal(n2, c2)
    return Result(B, n1, n2, value, max_iter + 1, converged, float(alpha), float(beta))


def kmeans(X, n_clusters: int | None = None, init=None, seed: int = 0, max_iter: int = 300) -> Result:
    """k-means (Lloyd's method), the case (alpha, beta) = (1, 0)."""
    return fit(X, n_clusters, 1.0, 0.0, init, seed, max_iter)


def objective(X, centers, alpha: float, beta: float) -> float:
    """Objective function at the centers with the optimal memberships."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    return _memberships(X, np.asarray(centers, dtype=np.float64), float(alpha) ** 2, float(beta) ** 2)[2]


def certificate(X, centers, alpha: float, beta: float) -> bool:
    """True if the objective at the centers is below 2 L / (1 + alpha^2), where L is the spectral lower bound of
    Ding and He (2004) on the k-means objective with C - 1 centers.  Then every configuration in which two centers
    coincide has a larger objective than these centers, so that no global minimizer has merged centers."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    centers = np.asarray(centers, dtype=np.float64)
    Z = X - X.mean(axis=0)
    eigenvalues = np.sort(np.linalg.eigvalsh(Z.T @ Z))[::-1]
    bound = float(eigenvalues.sum() - eigenvalues[:max(len(centers) - 2, 0)].sum())
    return objective(X, centers, alpha, beta) < 2.0 * bound / (1.0 + float(alpha) ** 2)


# ------------------------------------------------------------------------- tolerances from a confidence level
def tolerances(tau: float, nu: float, sigma2: float, p: int) -> tuple[float, float]:
    """(alpha, beta) for the confidence level 1/2 < tau < 1, the degrees of freedom nu (math.inf: Gaussian), the
    scale sigma2 and the dimension p."""
    if not 0.5 < tau < 1.0:
        raise ValueError("need 1/2 < tau < 1")
    rho = tau / (1.0 - tau)
    if math.isinf(nu):
        return 1.0, math.sqrt(2.0 * sigma2 * math.log(rho))
    exponent = 2.0 * math.log(rho) / (nu + p)
    if exponent < 1.0e-5:                      # alpha^2 - 1 by expm1: the difference below would cancel
        excess = math.expm1(4.0 * math.atanh(2.0 * tau - 1.0) / (nu + p))
        return math.sqrt(1.0 + excess), math.sqrt(excess * nu * sigma2)
    alpha2 = rho ** (2.0 / (nu + p))
    return math.sqrt(alpha2), math.sqrt((alpha2 - 1.0) * nu * sigma2)


def _em_step(D: np.ndarray, nu: float, p: int, s: float):
    """One EM update of the common scale from s for the squared distances D (m, C) to fixed centers: returns the new
    scale and the log-likelihood at s without the terms that are the same for all objects."""
    if math.isinf(nu):
        V = -0.5 * D / s
        weighted = D
    else:
        V = -0.5 * (nu + p) * np.log1p(D / (nu * s))
        weighted = D * (nu + p) / (nu + D / s)
    top = V.max(axis=1, keepdims=True)
    E = np.exp(V - top)
    z = E.sum(axis=1)
    scale = float(((E * weighted).sum(axis=1) / z).sum() / (D.shape[0] * p))
    return scale, float((top[:, 0] + np.log(z)).sum())


def _profile(D: np.ndarray, nu: float, p: int, start: float, tol: float = 1e-9, max_updates: int = 400):
    """Scale that the EM iteration reaches for this nu (accelerated by Aitken's extrapolation of three successive
    values, with the plain update as the fallback) and the log-likelihood at it."""
    s, updates = start, 0
    while updates < max_updates:
        s1, _ = _em_step(D, nu, p, s)
        updates += 1
        if abs(s1 - s) <= tol * s:
            s = s1
            break
        s2, _ = _em_step(D, nu, p, s1)
        updates += 1
        if abs(s2 - s1) <= tol * s1:
            s = s2
            break
        denom = s2 - 2.0 * s1 + s
        candidate = s2
        if denom != 0.0:
            aitken = s - (s1 - s) ** 2 / denom
            low, high = min(s, s2), max(s, s2)
            if aitken > 0.0 and math.isfinite(aitken) and 0.1 * low <= aitken <= 10.0 * high:
                candidate = aitken
        s = candidate
    m, C = D.shape
    if math.isinf(nu):
        const = -0.5 * p * math.log(2.0 * math.pi * s)
    else:
        const = math.lgamma(0.5 * (nu + p)) - math.lgamma(0.5 * nu) - 0.5 * p * math.log(math.pi * nu * s)
    return nu, s, _em_step(D, nu, p, s)[1] + m * (const - math.log(C))


def estimate_shape(X, centers, subsample: int | None = 5000, seed: int = 0, refine: int = 8) -> tuple[float, float]:
    """Degrees of freedom nu in [0.5, inf] and scale sigma^2 of an equal-weight mixture of isotropic Student-t
    components at the given centers, by maximum likelihood without labels.

    For a fixed nu, the scale is found by the EM iteration for mixtures of t distributions restricted to fixed
    locations and one scale.  The grid NU_GRID is searched by bisection on the sign of the difference of the
    log-likelihood between neighboring values, and the best grid value is refined by a golden-section search over
    1 / nu between its two neighbors (1 / nu = 0 is the Gaussian case).  If there are more than `subsample` objects,
    a random subsample of that size is used, because only two scalars are estimated."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    n, p = X.shape
    if subsample is not None and n > subsample:
        X = X[np.sort(np.random.default_rng(seed).choice(n, subsample, replace=False))]
    D = _sqdist(X, np.asarray(centers, dtype=np.float64))
    start = float(D.min(axis=1).mean() / p)
    done: dict[int, tuple[float, float, float]] = {}       # grid index -> (nu, scale, log-likelihood)

    def evaluate(i: int) -> float:
        if i not in done:                                  # start from the scale of the nearest evaluated value
            first = done[min(done, key=lambda j: abs(j - i))][1] if done else start
            done[i] = _profile(D, NU_GRID[i], p, first)
        return done[i][2]

    low, high = 0, len(NU_GRID) - 1
    while low < high:                                      # the log-likelihood rises up to its maximum, then falls
        mid = (low + high) // 2
        if evaluate(mid + 1) > evaluate(mid):
            low = mid + 1
        else:
            high = mid
    evaluate(low)
    best = max(done, key=lambda i: done[i][2])
    nu, sigma2, top = done[best]

    inverse = lambda v: 0.0 if math.isinf(v) else 1.0 / v                                     # noqa: E731
    lo = inverse(NU_GRID[min(best + 1, len(NU_GRID) - 1)])
    hi = inverse(NU_GRID[max(best - 1, 0)])
    if refine > 0 and hi > lo:
        golden = (math.sqrt(5.0) - 1.0) / 2.0
        at = lambda u: _profile(D, math.inf if u <= 0.0 else 1.0 / u, p, sigma2)             # noqa: E731
        x1, x2 = hi - golden * (hi - lo), lo + golden * (hi - lo)
        f1, f2 = at(x1), at(x2)
        tried = [f1, f2]
        for _ in range(refine):
            if f1[2] < f2[2]:
                lo, x1, f1 = x1, x2, f2
                x2 = lo + golden * (hi - lo)
                f2 = at(x2)
                tried.append(f2)
            else:
                hi, x2, f2 = x2, x1, f1
                x1 = hi - golden * (hi - lo)
                f1 = at(x1)
                tried.append(f1)
        better = max(tried, key=lambda row: row[2])
        if better[2] > top:
            nu, sigma2, top = better
    return float(nu), float(sigma2)


def fit_confidence(X, n_clusters: int | None = None, tau: float = 0.9, init=None, n_init: int = 10, seed: int = 0,
                   subsample: int | None = 5000, max_iter: int = 300) -> Result:
    """HiRCM with the tolerances set from the confidence level tau, without labels:
    (i) k-means (from init, or the best of n_init runs from k-means++ seeds); (ii) nu and sigma^2 at its centers by
    estimate_shape; (iii) the tolerances by tolerances; (iv) HiRCM from the k-means solution."""
    X = np.ascontiguousarray(X, dtype=np.float64)
    if init is not None:
        start = kmeans(X, init=init, max_iter=max_iter)
    else:
        if n_clusters is None:
            raise ValueError("give n_clusters or init")
        rng = np.random.default_rng(seed)
        runs = [kmeans(X, init=kmeanspp(X, n_clusters, rng), max_iter=max_iter) for _ in range(n_init)]
        start = min(runs, key=lambda run: run.objective)
    nu, sigma2 = estimate_shape(X, start.centers, subsample, seed)
    alpha, beta = tolerances(tau, nu, sigma2, X.shape[1])
    result = fit(X, alpha=alpha, beta=beta, init=start.centers, max_iter=max_iter)
    result.nu, result.sigma2 = nu, sigma2
    return result
