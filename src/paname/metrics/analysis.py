# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Analysis objects: per-metric (or per-question) computed results.

An :class:`Analysis` is the first-class unit of a computation's output (issue #828). It
wraps one or more *underlying* metric functions — which stay stateless, scikit-learn-style
functions — and is *fitted* to a particular set of inputs through :meth:`Analysis.fit`,
which performs the computation and caches the resulting (possibly nested) dictionary of
values. That dictionary is then exposed through :meth:`Analysis.result`. Thin analyses wrap
a single metric function; thorough analyses (to come) gather several computed results about
one question.

A thin analysis can be built as a *specification* (e.g. by
:func:`~paname.metrics.mia.build_mia_metrics`) without any data and bound to actual inputs
later, e.g. ``analysis.fit(membership, mia_scores)``.

Concrete analyses here:
    - :class:`SingleMetricAnalysis` — thin wrapper around any metric function;
    - :class:`RocAUC`, :class:`TprAtFpr` — convenience thin analyses over the MIA metrics.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

from paname.metrics.metrics import roc_auc, tpr_at_fpr


# Sentinel marking that an analysis has not been computed yet.
_UNSET: Any = object()


class Analysis(ABC):
    """Base class for a single computed analysis of an extraction technique.

    An analysis produces a (possibly nested) dictionary of computed values. A concrete
    analysis is bound to a particular set of inputs and made to compute and cache its
    results by calling :meth:`fit`, which each concrete analysis implements. The resulting
    dictionary is returned by :meth:`result`.

    Scalar metric results follow a conventional shape: when the analysis reports a single
    headline value it stores it under the ``"value"`` key, with optional ``"standard_error"``
    and ``"p_value"`` keys. Thin analyses therefore expose convenient ``.value``,
    ``.standard_error`` and ``.p_value`` accessors; richer analyses that have no single
    headline value make those accessors raise a :class:`KeyError` pointing to
    :meth:`result`.

    Rendering to report text and figures is delegated to render mixins. The methods
    :meth:`describe` and :meth:`render_figure` are *stubs* defined here and implemented in
    the report work of issues #833 / #824.
    """

    _name: str
    # Sentinel marking that the analysis has not been fitted yet.
    _cached: Any = _UNSET

    @property
    def name(self) -> str:
        """The name of this analysis, i.e. its key within a :class:`~paname.metrics.base.Results`."""
        return self._name

    @abstractmethod
    def fit(self: "Analysis", *args: Any, **kwargs: Any) -> None:
        """Binds this analysis to a particular set of inputs and computes its results.

        Concrete analyses implement this method to store the reference to their inputs,
        run their computation (through the underlying stateless metric functions) and cache
        the output so that :meth:`result` (and the scalar accessors) can be read back without
        recomputing.

        Parameters
        ----------
        *args, **kwargs
            The inputs bound to this analysis (e.g. ``y_true`` and ``y_score`` for a thin
            metric analysis). The exact signature depends on the concrete analysis.
        """

    def result(self) -> dict:
        """Returns this analysis's full computed results.

        The analysis must have been fitted first via :meth:`fit`; fitting computes and caches
        the results, so :meth:`result` does not recompute anything.

        Returns
        -------
        result : dict
            The computed results of this analysis, as a (possibly nested) dictionary.

        Raises
        ------
        RuntimeError
            If :meth:`fit` has not been called yet.
        """
        if self._cached is _UNSET:
            raise RuntimeError(f"{type(self).__name__} has not been fitted: call .fit(...) before reading its results.")
        return self._cached

    def __getitem__(self, key: str) -> Any:
        """Returns a single entry of :meth:`result`."""
        return self.result()[key]

    def _scalar(self, key: str) -> Any:
        result = self.result()
        if key not in result:
            raise KeyError(
                f"{type(self).__name__} has no {key!r}: use .result() and .__getitem__ "
                "to access its (possibly multiple) results."
            )
        return result[key]

    @property
    def value(self) -> Any:
        """The headline scalar value of this analysis, if it has one."""
        return self._scalar("value")

    @property
    def standard_error(self) -> Any:
        """The standard error of this analysis's headline value, if reported."""
        return self._scalar("standard_error")

    @property
    def p_value(self) -> Any:
        """The p-value of this analysis's headline value, if reported."""
        return self._scalar("p_value")

    # Render mixins — STUBBED. Implemented in #833 / #824 (report blocks and templates).
    def describe(self, lexicon: Any) -> str:
        """Returns the localized description of this analysis (report mixin stub)."""
        raise NotImplementedError("Render mixins are implemented in issue #833 / #824.")

    def render_figure(self, results: Any, path: Any, lexicon: Any) -> Any:
        """Renders this analysis's figure into ``path`` (report mixin stub)."""
        raise NotImplementedError("Render mixins are implemented in issue #833 / #824.")


class SingleMetricAnalysis(Analysis):
    """A thin analysis wrapping a single (scikit-learn-style) metric function.

    The wrapped callable is invoked — once fitted via :meth:`fit` — with the positional and
    keyword arguments passed to :meth:`fit`, and may return either:

    - a ``(value, standard_error, p_value)`` triple, in which case the result dict carries
      all three keys; or
    - any other single value, stored under the ``"value"`` key.

    The analysis is built as a *specification* (its name and metric callable) and must be
    fitted before reading its results, e.g. ``SingleMetricAnalysis("AUC", roc_auc).fit(
    y_true, y_score)``.

    Parameters
    ----------
    name : str
        Name of this analysis (its key within a :class:`~paname.metrics.base.Results`).
    metric : Callable
        The underlying metric function. It stays a plain function; this analysis only
        wraps it and caches its output.

    Attributes
    ----------
    result : dict
        ``{"value": ..., "standard_error": ..., "p_value": ...}`` when ``metric`` returns a
        triple, otherwise ``{"value": value}``. Computed when fitted and cached.
    """

    def __init__(self: "SingleMetricAnalysis", name: str, metric: Callable):
        self._name = name
        self._metric = metric

    def fit(self: "SingleMetricAnalysis", *args: Any, **kwargs: Any) -> None:
        self._args = args
        self._kwargs = kwargs
        value = self._metric(*args, **kwargs)
        if isinstance(value, tuple) and len(value) == 3:
            self._cached = {
                "value": value[0],
                "standard_error": value[1],
                "p_value": value[2],
            }
        else:
            self._cached = {"value": value}


def format_tpr_fpr(fpr: float) -> str:
    """Formats a false positive rate as the percentage written in a TPR metric name
    (e.g. ``1`` for 1%, ``0.01`` for 0.01%)."""
    return f"{fpr * 100:.10f}".rstrip("0").rstrip(".")


class RocAUC(SingleMetricAnalysis):
    """Thin analysis over the area under the ROC curve (``metrics.roc_auc``).

    Build it as a specification and fit it to ``(y_true, y_score)``, e.g.
    ``RocAUC().fit(y_true, y_score)``.

    Parameters
    ----------
    name : str, optional
        Name of the analysis. Defaults to ``"AUC"``.
    """

    def __init__(self: "RocAUC", *, name: str = "AUC"):
        super().__init__(name, roc_auc)


class TprAtFpr(SingleMetricAnalysis):
    """Thin analysis over the true positive rate at a fixed false positive rate
    (``metrics.tpr_at_fpr``).

    Build it as a specification and fit it to ``(y_true, y_score)``, e.g.
    ``TprAtFpr(0.2).fit(y_true, y_score)``.

    Parameters
    ----------
    fpr : float
        False positive rate at which the TPR is computed, strictly between 0 and 1.
    name : str, optional
        Name of the analysis. Defaults to ``"TPR@{fpr}%"``.
    """

    def __init__(self: "TprAtFpr", fpr: float, *, name: str | None = None):
        if name is None:
            name = f"TPR@{format_tpr_fpr(fpr)}%"

        def metric(y_true, y_score):
            return tpr_at_fpr(y_true, y_score, fpr=fpr, random_state=0)

        super().__init__(name, metric)
