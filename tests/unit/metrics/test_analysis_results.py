# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Unit tests for the Analysis and Results objects (issue #828)."""

import numpy as np
import pandas as pd
import pytest

from paname.metrics.analysis import Analysis, RocAUC, SingleMetricAnalysis, TprAtFpr
from paname.metrics.base import Results


@pytest.fixture(name="mia_arrays")
def fixture_mia_arrays():
    labels = [0, 1, 0, 0, 1, 0, 1, 1, 0, 1]
    scores = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    return labels, scores


# --------------------------------------------------------------------------------------
# SingleMetricAnalysis
# --------------------------------------------------------------------------------------


def test_single_metric_analysis_triple(mia_arrays):
    """A metric returning a (value, se, p) triple populates value/standard_error/p_value."""
    labels, scores = mia_arrays

    analysis = SingleMetricAnalysis("AUC", _dummy_triple_metric)
    analysis.fit(labels, scores)

    assert analysis.name == "AUC"
    assert analysis.value == 1.0
    assert analysis.standard_error == 0.1
    assert analysis.p_value == 0.5
    assert analysis.result() == {"value": 1.0, "standard_error": 0.1, "p_value": 0.5}
    assert analysis["value"] == 1.0


def test_single_metric_analysis_scalar(mia_arrays):
    """A metric returning a bare scalar populates only the value key."""
    labels, scores = mia_arrays

    analysis = SingleMetricAnalysis("n", len)
    analysis.fit(labels)

    assert analysis.value == len(labels)
    with pytest.raises(KeyError):
        _ = analysis.standard_error


def test_single_metric_analysis_caches(mia_arrays):
    """fit() computes the metric once and caches the output."""
    labels, scores = mia_arrays
    calls = {"count": 0}

    def counting_metric(labels, scores):
        calls["count"] += 1
        return _dummy_triple_metric(labels, scores)

    analysis = SingleMetricAnalysis("AUC", counting_metric)
    analysis.fit(labels, scores)

    analysis.result()
    analysis.result()
    _ = analysis.value

    assert calls["count"] == 1


def test_single_metric_analysis_accepts_keyword_arguments(mia_arrays):
    """Keyword arguments are forwarded to the wrapped metric function."""
    labels, scores = mia_arrays

    analysis = SingleMetricAnalysis("scaled", lambda labels, scores, factor: factor * sum(labels))
    analysis.fit(labels, scores, factor=3)

    assert analysis.value == 3 * sum(labels)


def test_single_metric_analysis_unfitted_raises():
    """Reading the results of an unfitted analysis raises a pointed error."""
    analysis = SingleMetricAnalysis("AUC", _dummy_triple_metric)

    with pytest.raises(RuntimeError, match="not been fitted"):
        _ = analysis.result()

    analysis.fit([0, 1, 0], [0.1, 0.9, 0.5])
    assert analysis.value == 1.0


# --------------------------------------------------------------------------------------
# Analysis structural scalar convention
# --------------------------------------------------------------------------------------


def test_analysis_missing_scalar_raises_clear_error():
    """A thorough analysis with no 'value' key makes .value raise a pointed KeyError."""

    class Composite(Analysis):
        def fit(self):
            self._cached = {"precision": 0.5, "count": 7}

    analysis = Composite()
    analysis.fit()

    with pytest.raises(KeyError) as excinfo:
        _ = analysis.value
    assert "use .result()" in str(excinfo.value)
    # __getitem__ and result() still work
    assert analysis["precision"] == 0.5
    assert analysis.result() == {"precision": 0.5, "count": 7}


def test_analysis_is_abstract():
    """Analysis is abstract: it cannot be instantiated without a fit() implementation."""
    with pytest.raises(TypeError):
        Analysis()  # type: ignore[abstract]


def test_analysis_render_mixins_stubbed():
    """The render mixins raise NotImplementedError (implemented in #833 / #824)."""
    analysis = RocAUC()

    with pytest.raises(NotImplementedError):
        analysis.describe(object())
    with pytest.raises(NotImplementedError):
        analysis.render_figure(object(), "fig.png", object())


# --------------------------------------------------------------------------------------
# RocAUC / TprAtFpr
# --------------------------------------------------------------------------------------


def test_roc_auc(mia_arrays):
    """RocAUC names itself 'AUC' by default and exposes the AUC as its value."""
    labels, scores = mia_arrays
    from paname.metrics.metrics import roc_auc

    analysis = RocAUC()
    analysis.fit(labels, scores)

    assert analysis.name == "AUC"
    assert analysis.value == pytest.approx(roc_auc(labels, scores)[0])


def test_tpr_at_fpr(mia_arrays):
    """TprAtFpr names itself 'TPR@{fpr}%' and computes the TPR at the given FPR."""
    labels, scores = mia_arrays
    from paname.metrics.metrics import tpr_at_fpr

    analysis = TprAtFpr(0.2)
    analysis.fit(labels, scores)

    expected = tpr_at_fpr(labels, scores, fpr=0.2, random_state=0)[0]
    assert analysis.name == "TPR@20%"
    assert analysis.value == pytest.approx(expected)


def test_tpr_at_fpr_custom_name(mia_arrays):
    """TprAtFpr honours an explicit name."""
    labels, scores = mia_arrays

    analysis = TprAtFpr(0.2, name="Custom")
    analysis.fit(labels, scores)

    assert analysis.name == "Custom"


# --------------------------------------------------------------------------------------
# Results container
# --------------------------------------------------------------------------------------


class _DummyResults(Results):
    """A concrete Results subclass for tests (Results is abstract)."""

    def __init__(self, analyses):
        super().__init__()
        self.analyses = analyses
        # Legacy scalar views derived from the thin analyses only
        self.metrics = {name: a.value for name, a in self.analyses.items() if "value" in a.result()}
        self.standard_errors = {
            name: a.standard_error for name, a in self.analyses.items() if "standard_error" in a.result()
        }
        self.p_values = {name: a.p_value for name, a in self.analyses.items() if "p_value" in a.result()}

    def _json_preprocessed_results(self):
        return self.result()

    def _write_results_to_csv(self, file_path="results.csv"):
        raise AssertionError("Not used in these tests.")


def _dummy_triple_metric(labels, scores):
    return (1.0, 0.1, 0.5)


def _make_results(mia_arrays, with_extra_scalar=True, with_composite=True):
    labels, scores = mia_arrays
    analyses: dict[str, Analysis] = {
        "AUC": SingleMetricAnalysis("AUC", _dummy_triple_metric),
        "TPR@20%": SingleMetricAnalysis("TPR@20%", _dummy_triple_metric),
    }

    class _Composite(Analysis):
        def fit(self):
            self._cached = {"precision": 0.4, "count": 3}

    if with_extra_scalar:
        analyses["Extra"] = SingleMetricAnalysis("Extra", _dummy_scalar)
    if with_composite:
        analyses["Composite"] = _Composite()
    for analysis in analyses.values():
        if isinstance(analysis, SingleMetricAnalysis):
            analysis.fit(labels, scores)
        else:
            analysis.fit()
    return _DummyResults(analyses)


def _dummy_scalar(labels, scores):
    return 5


def test_results_getitem_keys_iter_len(mia_arrays):
    results = _make_results(mia_arrays)

    assert results["AUC"].name == "AUC"
    assert results.keys() == ["AUC", "TPR@20%", "Extra", "Composite"]
    assert list(results) == ["AUC", "TPR@20%", "Extra", "Composite"]
    assert len(results) == 4


def test_results_result_nests_deeply(mia_arrays):
    results = _make_results(mia_arrays)

    nested = results.result()
    assert set(nested) == {"AUC", "TPR@20%", "Extra", "Composite"}
    assert nested["AUC"] == {"value": 1.0, "standard_error": 0.1, "p_value": 0.5}
    assert nested["Composite"] == {"precision": 0.4, "count": 3}


def test_results_metric_quick_scalar(mia_arrays):
    """metric() returns the headline scalar of a thin analysis."""
    results = _make_results(mia_arrays)

    assert results.metric("AUC") == pytest.approx(1.0)


def test_results_to_flat_dict(mia_arrays):
    results = _make_results(mia_arrays)

    flat = results.to_flat_dict()
    assert flat["AUC.value"] == 1.0
    assert flat["AUC.standard_error"] == 0.1
    assert flat["Composite.precision"] == 0.4
    # No 'value' leaf for the composite analysis
    assert "Composite.value" not in flat


def test_results_to_frame(mia_arrays):
    results = _make_results(mia_arrays)

    frame = results.to_frame()
    assert isinstance(frame, pd.DataFrame)
    assert list(frame.index) == ["AUC", "TPR@20%", "Extra", "Composite"]
    assert frame.loc["AUC", "value"] == pytest.approx(1.0)
    assert frame.loc["AUC", "standard_error"] == pytest.approx(0.1)
    assert frame.loc["AUC", "p_value"] == pytest.approx(0.5)
    # Composite analysis has no scalar columns
    assert np.isnan(frame.loc["Composite", "value"])


def test_results_subset(mia_arrays):
    results = _make_results(mia_arrays)

    subset = results.subset("AUC", "Extra")

    assert subset.keys() == ["AUC", "Extra"]
    assert subset.metric("AUC") == pytest.approx(1.0)
    # The original is left untouched
    assert "TPR@20%" in results


def test_results_to_csv(mia_arrays, tmp_path):
    results = _make_results(mia_arrays, with_extra_scalar=False)
    metrics_path = tmp_path / "metrics.csv"

    results.to_csv(str(metrics_path))

    content = metrics_path.read_text(encoding="utf-8")
    assert "Metric,Value,Std. error,p-value" in content
    assert "AUC,1.0,0.1,0.5" in content
    assert content.strip().splitlines()[1].startswith("AUC")


def test_results_to_json(mia_arrays, tmp_path):
    results = _make_results(mia_arrays, with_extra_scalar=False)
    output_path = tmp_path / "out.json"

    results.to_json(str(output_path))

    import json

    loaded = json.loads(output_path.read_text(encoding="utf-8"))
    assert "metrics" in loaded
    assert loaded["metrics"]["AUC"] == pytest.approx(1.0)


def test_results_str(mia_arrays):
    results = _make_results(mia_arrays, with_extra_scalar=False, with_composite=False)

    table = str(results)
    assert "AUC\t1.000" in table
    assert "Metric" in table


def test_extraction_technique_results_alias():
    """ExtractionTechniqueResults remains importable as an alias of Results."""
    from paname.metrics.base import ExtractionTechniqueResults

    assert ExtractionTechniqueResults is Results
