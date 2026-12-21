from functools import partial
from typing import Literal

import polars as pl

from fairfetched.prep.sar_expr import Metric, _validated_distance
from fairfetched.prep.split_expr import (
    _X,
    Records,
    _as_expr,
    _as_records,
    _pack,
    _records,
    _unique_apply,
)

ClusterMethod = Literal[
    "kmeans",
    "dbscan",
    "hdbscan",
    "sphere_exclusion",
    "bitbirch",
    "maxmin",
    "leader_picker",
    "hash_dummy",
    "random",
]
_LABELS = "__labels__"


def cluster(
    descriptors: str | pl.Expr,
    *,
    method: ClusterMethod,
    **kwargs,
) -> pl.Expr:
    """Cluster id per row (pl.Int32), from a descriptor column.

    Wraps `nanoom.cluster` (extra: ``fairfetched[split]``).

    descriptors: pl.Array column, e.g. a fingerprint or embedding.
    method: bit-vector methods ("sphere_exclusion", "bitbirch", "maxmin",
        "leader_picker") need 0/1 descriptors; others take any numeric array.
    kwargs: passed to `nanoom.cluster`, e.g. `n_clusters`, `threshold`.

    Output feeds `kfold(groups=...)`. With nanoom > 0.1.0a20261207, "dbscan" and
    "hdbscan" noise gets one singleton cluster per distinct descriptor; older
    nanoom labels all noise -1, which `kfold` treats as one group.

    Raises on null arrays or null elements.

    >>> df = df.with_columns(cluster=cluster("fp", method="leader_picker"))  # doctest: +SKIP
    """
    expr = pl.col(descriptors) if isinstance(descriptors, str) else descriptors
    return expr.map_batches(
        partial(_array_to_clusters, method=method, **kwargs),
        return_dtype=pl.Int32,
    )


def _array_to_clusters(s: pl.Series, method: ClusterMethod, **kwargs) -> pl.Series:
    """`map_batches` worker: pl.Array column -> cluster id per row."""
    from nanoom import cluster as nanoom_cluster

    if s.explode().null_count():
        raise ValueError("`descriptors` contains nulls")
    labels = nanoom_cluster(s.to_numpy(), method, **kwargs)
    return pl.Series(s.name, labels, dtype=pl.Int32)


def merge_clusters(
    labels: str | pl.Expr, descriptors: str | pl.Expr, **kwargs
) -> pl.Expr:
    """Merged cluster id per row (pl.Int32, 0..k-1), chained onto `cluster()` or
    `groups()`: clusters whose centroids lie close are joined.

    Wraps `nanoom.merge_clusters` (extra: ``fairfetched[split]``).

    descriptors: the pl.Array column the centroids are computed on.
    kwargs: passed to `nanoom.merge_clusters`: one of `threshold` or
        `n_clusters`, and `linkage`, `metric`.

    Noise (-1) stays -1. Raises on null labels, arrays or array elements.

    >>> df = df.with_columns(
    ...     cluster=cluster("fp", method="leader_picker").pipe(
    ...         merge_clusters, "fp", n_clusters=50
    ...     )
    ... )  # doctest: +SKIP
    """
    return pl.struct(
        _as_expr(labels).alias(_LABELS), _as_expr(descriptors).alias(_X)
    ).map_batches(partial(_struct_to_merged, **kwargs), return_dtype=pl.Int32)


def _struct_to_merged(s: pl.Series, **kwargs) -> pl.Series:
    """`map_batches` worker: struct{labels, X} -> merged cluster id per row."""
    from nanoom import merge_clusters as nanoom_merge

    df = s.struct.unnest()
    labels, X = df.get_column(_LABELS), df.get_column(_X)
    if labels.null_count() or X.explode().null_count():
        raise ValueError("`labels` or `descriptors` contain nulls")
    out = nanoom_merge(X.to_numpy(), labels.to_numpy(), **kwargs)
    return pl.Series(s.name, out, dtype=pl.Int32)


def silhouette(
    labels: str | pl.Expr,
    *,
    X: dict[str, Metric],
    weights: dict[str, float] | None = None,
    max_rows: int = 10_000,
) -> pl.Expr:
    """Mean silhouette coefficient of `labels` (pl.Float64 scalar, -1..1).

    Wraps `nanoom.clustering.evaluate` on the distance of `roughness`, with the
    same `X`, `weights` and `max_rows` (extras: ``fairfetched[split]``,
    ``fairfetched[sar]``).

    labels: cluster id per row, e.g. `cluster()` output. Noise (-1) counts as
        one cluster, as in `kfold`; filter it out to score the clusters alone.

    Raises on null `labels`, as `roughness` on `X`, and (sklearn) unless
    2 <= number of labels < number of rows.

    Reduces to one value, so it is valid per group:

    >>> df.select(s=silhouette("cluster", X={"fp": "tanimoto"}))  # doctest: +SKIP
    """
    return pl.struct(_as_expr(labels).alias(_LABELS), *X).map_batches(
        partial(_struct_to_silhouette, metrics=X, weights=weights, max_rows=max_rows),
        return_dtype=pl.Float64,
        returns_scalar=True,
    )


def _struct_to_silhouette(
    s: pl.Series,
    metrics: dict[str, Metric],
    weights: dict[str, float] | None,
    max_rows: int,
) -> float:
    """`map_batches` worker: struct{labels, *X} -> `_validated_distance` -> `evaluate`."""
    from nanoom.clustering import evaluate
    from scipy.spatial.distance import squareform

    df = s.struct.unnest()
    labels = df.get_column(_LABELS)
    if n := labels.null_count():
        raise ValueError(f"`labels` contains {n} nulls")
    d = squareform(_validated_distance(df, metrics, weights, max_rows))
    return evaluate(
        d,
        labels.to_numpy(),
        method="silhouette",
        metric="precomputed",
        sample_size=None,
    )


def groups(
    X: Records,
    *,
    splitter: str,
    seed: int = 0,
    n_jobs: int = 1,
    **params,
) -> pl.Expr:
    """Group id per row (pl.Int32, 0..g-1) from a group-forming `chemsplit`
    splitter, e.g. "murcko_scaffold" or "butina" (`split_expr.splitters()` lists
    them); feeds `kfold(groups=...)` or `holdout(groups=...)`, like `cluster()`.

    X: a SMILES, pl.Array descriptor or (compound, target) pair of columns,
        already standardized; grouped on its distinct values, so equal
        structures share a group.
    params: splitter parameters, e.g. `cutoff` for "butina".

    Raises on null `X`, and chemsplit's `ScalabilityError` when a similarity
    splitter exceeds its size limit. Dataset-independent scaffold ids are
    `MolExpr.scaffold_cluster`.

    >>> df = df.with_columns(scaffold=groups("canonical_smiles", splitter="murcko_scaffold"))  # doctest: +SKIP
    """
    return _pack(X=_as_records(X)).map_batches(
        partial(
            _struct_to_groups,
            splitter=splitter,
            seed=seed,
            n_jobs=n_jobs,
            params=params,
        ),
        return_dtype=pl.Int32,
    )


def _struct_to_groups(
    s: pl.Series, splitter: str, seed: int, n_jobs: int, params: dict
) -> pl.Series:
    """`map_batches` worker: struct{X} -> group id per row."""
    from chemsplit import get_splitter

    sp = get_splitter(splitter, random_state=seed, n_jobs=n_jobs, **params)

    def fn(distinct: pl.DataFrame) -> pl.Series:
        labels = sp.compute_groups(_records(distinct.get_column(_X)), standardize=False)
        return pl.Series(labels, dtype=pl.Int32)

    return _unique_apply(s, fn)


__all__ = ["cluster", "groups", "merge_clusters", "silhouette"]
