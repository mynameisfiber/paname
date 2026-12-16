# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Computation, storing, and export of performance metrics for MIAs."""

import csv
from collections.abc import Iterable, Sequence
from typing import Any, Self

from paname.metrics.analysis import Analysis, RocAUC, SingleMetricAnalysis, TprAtFpr
from paname.metrics.base import Results


# False positive rates of the TPR metrics computed by default
DEFAULT_TPR_FPRS: list[float] = [1e-2, 1e-4]


def build_mia_metrics(tpr_fprs: Sequence[float] | None = None) -> list[SingleMetricAnalysis]:
    """Builds the MIA metrics: the AUC and the TPR at each given false positive rate.

    Parameters
    ----------
    tpr_fprs : sequence of floats, default=None
        False positive rates at which the TPR is computed; one ``"TPR@{fpr}%"`` analysis per value.
        If set to ``None``, ``DEFAULT_TPR_FPRS`` is used.

    Returns
    -------
    analyses : list[SingleMetricAnalysis]
        The metric analyses to compute, as unbound thin analyses (e.g. :class:`RocAUC` and
        :class:`TprAtFpr`). A :class:`~paname.metrics.mia.MIAResult` binds them to the
        membership labels and scores of the evaluation.

    Raises
    ------
    ValueError
        If a false positive rate is not strictly between 0 and 1, or if two values give the same
        metric name.
    """
    if tpr_fprs is None:
        tpr_fprs = DEFAULT_TPR_FPRS
    fprs = [float(fpr) for fpr in tpr_fprs]
    for fpr in fprs:
        if not 0 < fpr < 1:
            raise ValueError(f"Each TPR false positive rate should be strictly between 0 and 1; got {fpr}")
    analyses: list[SingleMetricAnalysis] = [RocAUC()]
    analyses += [TprAtFpr(fpr) for fpr in fprs]
    names = [analysis.name for analysis in analyses]
    if len(set(names)) != len(names):
        raise ValueError(f"The TPR false positive rates should give distinct metric names; got {names}")
    return analyses


# Default metrics of an MIAResult, as unbound thin analyses (see build_mia_metrics).
DEFAULT_METRICS: list[SingleMetricAnalysis] = build_mia_metrics()


def _to_analysis(item: Any, membership: Iterable[bool], mia_scores: Iterable[float]) -> Analysis:
    """Coerces a collection element into a thin analysis bound to the given inputs.

    Parameters
    ----------
    item : Analysis or (name, callable)
        Either an :class:`~paname.metrics.analysis.Analysis` object (a `SingleMetricAnalysis`
        is re-bound to ``membership``/``mia_scores``; a composite analysis is returned as-is),
        or a ``(name, callable)`` tuple being wrapped into a
        :class:`~paname.metrics.analysis.SingleMetricAnalysis`.
    membership : array-like
        Membership labels of the target samples.
    mia_scores : array-like
        Membership scores of the target samples.

    Returns
    -------
    analysis : Analysis
        A thin analysis whose metric is ready to be evaluated on ``membership`` and ``mia_scores``.
    """
    if isinstance(item, Analysis):
        if isinstance(item, SingleMetricAnalysis):
            return item.retarget(membership, mia_scores)
        return item
    name, metric = item
    return SingleMetricAnalysis(name, metric, membership, mia_scores)


class MIAResult(Results):
    """Handles the computation, storing, and export of MIA results and
    performance metrics for MIAs.

    Parameters
    ----------
    membership : array-like of shape (n_samples,), dtype=bool
        Membership labels of the target samples (``True`` means that the sample
        is a member of the training set).
    mia_scores : array-like of shape (n_samples,), dtype=floating
        Membership scores of the target samples (a higher score means a higher
        likelihood of being a member of the training set).
    metrics : sequence of Analysis or (name, callable) tuples, default=None
        Performance metrics to compute. Each element is either:

        - an :class:`~paname.metrics.analysis.Analysis` object (e.g. one returned by
          :func:`build_mia_metrics`, or a thin analysis such as
          :class:`~paname.metrics.analysis.RocAUC`); or
        - a ``(name, callable)`` tuple, where the callable implements a scikit-learn-style
          metric function taking two arguments: the membership labels (``membership``) and the
          membership scores (``mia_scores``). Such tuples are wrapped in a
          :class:`~paname.metrics.analysis.SingleMetricAnalysis`.

        The analysis ``name`` is used for the accounting of :class:`MIAResult` (the keys of its
        ``metrics``, ``standard_errors`` and ``p_values`` maps).

        If set to ``None``, the default metrics are used: the analyses returned by
        :func:`build_mia_metrics` for ``tpr_fprs``.

        Note: a TPR at a given FPR is only measurable if ``membership`` contains at least 1 / FPR
        non-members; otherwise its value, standard error and p-value are ``nan`` and a warning is
        emitted (see :func:`~paname.metrics.metrics.tpr_at_fpr`).
    tpr_fprs : sequence of floats, default=None
        False positive rates at which the TPR metrics are computed when ``metrics`` is set to
        ``None`` (a ``"TPR@{fpr}%"`` analysis per value, plus the AUC). If set to ``None``,
        ``DEFAULT_TPR_FPRS`` is used.

    Raises
    ------
    ValueError
        If both ``metrics`` and ``tpr_fprs`` are provided, or if a FPR of ``tpr_fprs`` is invalid
        (see :func:`build_mia_metrics`).

    Attributes
    ----------
    analyses : dict
        The per-metric :class:`~paname.metrics.analysis.Analysis` objects, keyed by metric name.
    metrics : dict
        Performance metrics, stored as a metric_name -> metric_value map.
    standard_errors : dict
        Standard errors of the performance metrics, stored as a metric_name -> metric_standard_error map.
    p_values : dict
        P-values for the performance metrics, stored as a metric_name -> metric_p_value map.
    results : dict
        Raw MIA results.
    """

    def __init__(
        self: Self,
        membership: Iterable[bool],
        mia_scores: Iterable[float],
        metrics: Sequence[Any] | None = None,
        tpr_fprs: Sequence[float] | None = None,
    ):
        super().__init__()
        if metrics is not None and tpr_fprs is not None:
            raise ValueError("Provide either the 'metrics' sequence or 'tpr_fprs', not both.")
        if metrics is None:
            metrics = build_mia_metrics(tpr_fprs)
        self.results = {"mia_scores": list(mia_scores), "membership": list(membership)}
        for item in metrics:
            analysis = _to_analysis(item, membership, mia_scores)
            self.analyses[analysis.name] = analysis
            # Eagerly evaluate (emits the measurability warnings at construction) and cache
            analysis.result()
        # Backward-compatible scalar views derived from the analyses, keyed by analysis name
        self.metrics = {name: analysis.value for name, analysis in self.analyses.items()}
        self.standard_errors = {name: analysis.standard_error for name, analysis in self.analyses.items()}
        self.p_values = {name: analysis.p_value for name, analysis in self.analyses.items()}

    def _json_preprocessed_results(self: Self) -> dict:
        """Returns the raw results as a JSON-serializable dictionary.

        NumPy scalar values (e.g. ``numpy.float32``/``numpy.float64`` scores or ``numpy.bool_``
        labels) are converted to native Python scalars so that the returned dictionary can be
        serialized by ``json.dumps``.

        Returns
        -------
        json_preprocessed_results : dict
            Raw MIA results represented using JSON-serializable types.
        """

        return {
            "mia_scores": [float(score) for score in self.results["mia_scores"]],
            "membership": [bool(label) for label in self.results["membership"]],
        }

    def _write_results_to_csv(self: Self, file_path: str = "results.csv"):
        """Writes the raw results to a CSV-formatted file.

        Parameters
        ----------
        file_path : str, default=``"results.csv"``
            Path to the output file.
        """

        with open(file_path, "w", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["MIA score", "Membership"])
            writer.writeheader()
            for score, label in zip(self.results["mia_scores"], self.results["membership"], strict=True):
                writer.writerow({"MIA score": score, "Membership": label})
