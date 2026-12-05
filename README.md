# hircm

Reference implementation of **HiRCM (hinge-weighted rough *c*-means)**, a rough clustering method in which the
rule that shares objects between clusters and the weights of the centers follow from one objective function.

Rough *c*-means describes a cluster by its lower approximation (the objects that belong to this cluster only) and
its boundary (the objects that it shares with another cluster). HiRCM shares an object between its two nearest
clusters when the squared distance to the second nearest center is below `alpha^2` times the squared distance to
the nearest center plus `beta^2`. This rule is the exact membership update of an objective function whose center
update is a weighted mean, so the objective never increases and the iteration stops when no membership changes;
each iteration has the cost of an iteration of *k*-means, and `(alpha, beta) = (1, 0)` is *k*-means. Under a
mixture of Student-*t* clusters, the rule thresholds the posterior odds between the two nearest clusters, so both
tolerances follow from one confidence level `tau` and the shape of the clusters, which is estimated from the data
without labels.

The method is described in the paper

> S. Ubukata, M. Okimoto, A. Notsu, K. Honda, "Rough *c*-means from a single objective function: Uniqueness within
> a class of separable objectives and a probabilistic reading of its tolerances" (submitted for publication).

## Usage

```python
import hircm

result = hircm.fit_confidence(X, n_clusters=3, tau=0.9)   # X: array of n objects in p dimensions
result.centers      # centers
result.lower        # cluster whose lower approximation contains the object, -1 for a shared object
result.shared       # True for the objects of the boundary
result.nearest, result.second                             # the two clusters of a shared object
result.alpha, result.beta, result.nu, result.sigma2       # tolerances and the estimated shape of the clusters
```

- `hircm.fit_confidence(X, n_clusters, tau)` sets the tolerances from the confidence level: it runs *k*-means (the
  best of `n_init` runs from k-means++ seeds, or one run from `init`), estimates the scale and the degrees of
  freedom of the clusters at the *k*-means centers, computes the tolerances, and runs HiRCM from the *k*-means
  solution. An object is committed to a cluster when this cluster is `tau / (1 - tau)` times more probable than
  the next one; a larger `tau` shares more objects.
- `hircm.fit(X, n_clusters, alpha, beta)` runs HiRCM with given tolerances `alpha >= 1` and `beta >= 0` from
  k-means++ seeds (`seed`) or from the centers `init`. `result.objective` is the value of the objective function,
  `result.memberships` the matrix of the memberships (1, or 1/2 in two clusters).
- `hircm.tolerances(tau, nu, sigma2, p)` gives `(alpha, beta)` in closed form, and
  `hircm.estimate_shape(X, centers)` the estimates `(nu, sigma2)` (`nu = inf` is the Gaussian case).
- `hircm.kmeans(X, n_clusters)` is *k*-means, `hircm.objective(X, centers, alpha, beta)` the objective at given
  centers, and `hircm.certificate(X, centers, alpha, beta)` a sufficient test that no global minimizer of the
  objective has two centers at the same place.

`python example.py` runs the example of the paper in which the confidence levels 0.6, 0.8, 0.9 and 0.95 share
3, 11, 22 and 42 of 270 objects.

This file favors clarity over speed. The experiments reported in the paper used a faster implementation of the same
algorithm (compiled inner loops).

## Requirements

Python 3 with NumPy (tested with Python 3.14 and 3.15, NumPy 2.5). Matplotlib is used only for the figure that the
example writes.

## License

MIT License; see [LICENSE](LICENSE).
