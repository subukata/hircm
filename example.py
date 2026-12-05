"""Example of HiRCM: one confidence level sets both tolerances and the size of the boundary.

270 objects are drawn from three isotropic Student-t clusters in the plane (4 degrees of freedom).  For each
confidence level tau, the tolerances are set without labels (k-means, then the scale and the degrees of freedom of
the clusters by maximum likelihood, then the closed forms for alpha and beta) and HiRCM starts from the k-means
solution.  A larger tau shares more objects: 3, 11, 22 and 42 objects for tau = 0.6, 0.8, 0.9 and 0.95.

    python example.py
"""
import numpy as np

import hircm

CENTERS = [(0.0, 0.0), (4.4, 0.5), (2.0, 3.7)]
TAUS = (0.6, 0.8, 0.9, 0.95)


def make_data(seed=7, n_per=90, nu=4.0, sigma=0.78):
    rng = np.random.default_rng(seed)
    blocks = []
    for center in CENTERS:
        z = rng.standard_normal((n_per, 2)) / np.sqrt(rng.chisquare(nu, n_per) / nu)[:, None]
        blocks.append(np.array(center) + sigma * z)
    return np.vstack(blocks)


def main():
    X = make_data()
    start = hircm.kmeans(X, init=np.array(CENTERS))
    print(f"k-means:     objective = {start.objective:.2f}   cluster sizes = {np.bincount(start.nearest).tolist()}")

    results = [hircm.fit_confidence(X, tau=tau, init=start.centers) for tau in TAUS]
    print(f"estimates:   nu = {results[0].nu:.2f}   sigma^2 = {results[0].sigma2:.3f}")
    for tau, res in zip(TAUS, results):
        sizes = np.bincount(res.lower[res.lower >= 0], minlength=3).tolist()
        print(f"tau = {tau:4.2f}:  alpha = {res.alpha:.3f}  beta = {res.beta:.3f}  shared = {int(res.shared.sum()):3d}"
              f"  lower approximations = {sizes}  objective = {res.objective:.2f}")
    shared = [int(res.shared.sum()) for res in results]
    assert shared == sorted(shared), "a larger confidence level shares more objects"
    certified = [tau for tau, res in zip(TAUS, results) if hircm.certificate(X, res.centers, res.alpha, res.beta)]
    print(f"certificate (a sufficient test that no global minimizer has merged centers) holds for tau = {certified}")

    # The objective never increases: 20 runs of tau = 0.9 from k-means++ seeds, followed one iteration at a time.
    res = results[2]
    finals = []
    for seed in range(20):
        centers = hircm.kmeanspp(X, 3, np.random.default_rng(seed))
        values = [hircm.objective(X, centers, res.alpha, res.beta)]
        for _ in range(300):
            step = hircm.fit(X, alpha=res.alpha, beta=res.beta, init=centers, max_iter=1)
            centers = step.centers
            values.append(step.objective)
            if step.converged:
                break
        assert all(b <= a * (1 + 1e-12) for a, b in zip(values, values[1:])), "the objective never increases"
        finals.append(values[-1])
    reached = sum(abs(v - res.objective) <= 1e-9 * res.objective for v in finals)
    print(f"20 runs from k-means++ seeds (tau = 0.9): the objective never increased, and {reached} runs reached "
          f"the objective {res.objective:.2f} of the run from the k-means solution")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.0), sharex=True, sharey=True, layout="constrained")
    colors = np.array(["tab:blue", "tab:red", "tab:green"])
    for ax, tau, res in zip(axes, TAUS, results):
        inside = ~res.shared
        ax.scatter(X[inside, 0], X[inside, 1], c=colors[res.nearest[inside]], s=9)
        ax.scatter(X[res.shared, 0], X[res.shared, 1], facecolors="none", edgecolors="gray", s=16)
        ax.scatter(res.centers[:, 0], res.centers[:, 1], c="black", marker="x", s=50)
        ax.set_title(f"tau = {tau} ({int(res.shared.sum())} shared)")
        ax.set_xlim(-3.5, 8.0)
        ax.set_ylim(-3.5, 7.5)
        ax.set_aspect("equal")
    fig.savefig("example.png", dpi=200)
    print("figure written to example.png (gray circles: shared objects)")


if __name__ == "__main__":
    main()
