# SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
#
# SPDX-License-Identifier: MIT

"""Base classes for handling performance metrics."""

import copy
import csv
import json
import numbers
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Any, Self

import pandas as pd


class Results(ABC):
    """Per-technique collection of named :class:`~paname.metrics.analysis.Analysis` objects.

    A :class:`Results` gathers the analyses of one extraction technique evaluation (e.g. one
    MIA, or one reconstruction attack) and lets you operate on them together: navigate them
    (``results["AUC"]``, ``keys()``), select a subset, flatten them into an overall results
    dictionary (:meth:`result` / :meth:`to_flat_dict`), tabulate the scalar ones
    (:meth:`to_frame`), and export them (:meth:`to_csv`, :meth:`to_json`).

    The legacy scalar dictionaries (``metrics``, ``standard_errors``, ``p_values``) and the
    raw ``results`` dictionary are kept as backward-compatible views over the analyses for a
    given evaluation; they are the shared mutable objects indexed by analysis name.

    Attributes
    ----------
    analyses : dict[str, Analysis]
        This technique's analyses, keyed by name.
    metrics : dict
        Performance metrics, stored as a metric_name -> metric_value map (legacy view).
    standard_errors : dict
        Standard errors of the metrics, stored as a metric_name -> metric_standard_error map.
    p_values : dict
        P-values of significance tests for the metrics, stored as a metric_name -> metric_p_value map.
    results : dict
        Raw extraction technique results.
    """

    def __init__(self: Self):
        self.analyses: dict[str, Any] = {}
        self.metrics: dict[str, Any] = {}
        self.standard_errors: dict[str, Any] = {}
        self.p_values: dict[str, Any] = {}
        self.results: dict[str, Any] = {}

    # --- navigation helpers over the analyses -------------------------------------------

    def __getitem__(self: Self, name: str) -> Any:
        """Returns the analysis of the given name."""
        return self.analyses[name]

    def __iter__(self: Self) -> Iterator[str]:
        """Iterates over the analysis names, in insertion order."""
        return iter(self.analyses)

    def __contains__(self: Self, name: str) -> bool:
        """Returns whether an analysis of the given name is present."""
        return name in self.analyses

    def __len__(self: Self) -> int:
        """Number of analyses."""
        return len(self.analyses)

    def keys(self: Self) -> list[str]:
        """Returns the analysis names, in insertion order."""
        return list(self.analyses.keys())

    # --- operating on all analyses together ---------------------------------------------

    def result(self: Self) -> dict[str, dict]:
        """Nests the results of all analyses into an overall results dictionary.

        Returns
        -------
        results : dict[str, dict]
            ``{analysis_name: analysis.result()}`` for every analysis, in insertion order.
        """
        return {name: analysis.result() for name, analysis in self.analyses.items()}

    def metric(self: Self, name: str) -> Any:
        """Returns the headline scalar value of the given (thin) analysis.

        Raises
        ------
        KeyError
            If the analysis has no ``"value"`` entry (e.g. a composite analysis).
        """
        return self.analyses[name].value

    def subset(self: Self, *names: str) -> "Results":
        """Returns a new :class:`Results` restricted to the analyses of the given names.

        The new object shares the raw results of this one but only keeps the requested
        analyses and their corresponding scalar views.

        Parameters
        ----------
        *names : str
            Names of the analyses to keep.

        Returns
        -------
        subset : Results
            A shallow copy of this object restricted to ``names``.
        """
        new = copy.copy(self)
        new.analyses = {name: self.analyses[name] for name in names}
        new.metrics = {name: self.metrics[name] for name in names}
        new.standard_errors = {name: self.standard_errors[name] for name in names if name in self.standard_errors}
        new.p_values = {name: self.p_values[name] for name in names if name in self.p_values}
        return new

    def to_flat_dict(self: Self) -> dict[str, Any]:
        """Flattens all analyses into a single ``"analysis.key"`` -> value dictionary.

        This is useful for CSV/JSON export or building a wide table across techniques.

        Returns
        -------
        flat : dict[str, Any]
            One entry per leaf of each analysis's result, keyed ``"<analysis>.<leaf>"``.
        """
        return {
            f"{name}.{key}": value
            for name, analysis in self.analyses.items()
            for key, value in analysis.result().items()
        }

    def to_frame(self: Self) -> pd.DataFrame:
        """Builds a :class:`pandas.DataFrame` of the scalar results of all analyses.

        Rows are the analyses (indexed by name); columns hold the scalar ``value``,
        ``standard_error`` and ``p_value`` when the analysis reports them.

        Returns
        -------
        frame : pd.DataFrame
            Scalar results of each analysis, one row per analysis.
        """
        rows = []
        for name, analysis in self.analyses.items():
            result = analysis.result()
            row: dict[str, Any] = {"analysis": name}
            for key in ("value", "standard_error", "p_value"):
                if key in result:
                    row[key] = result[key]
            rows.append(row)
        return pd.DataFrame(rows).set_index("analysis")

    # --- export --------------------------------------------------------------------------

    def to_csv(self: Self, file_path_metrics: str = "metrics.csv", file_path_results: str | None = None):
        """Writes computed metrics and (optionally) the raw results to separate CSV-formatted
        files.

        Parameters
        ----------
        file_path_metrics : str, default=``"metrics.csv"``
            Path to the output file for performance metrics.
        file_path_results : str, default=None
            Path to the output file for the raw results.
            If set to ``None``, then the raw results are not exported.
        """

        # Write metrics
        fieldnames = ["Metric", "Value"]
        if self.standard_errors:
            fieldnames.append("Std. error")
        if self.p_values:
            fieldnames.append("p-value")
        with open(file_path_metrics, "w", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            for name, value in self.metrics.items():
                row = {"Metric": name, "Value": value}
                if self.standard_errors:
                    row["Std. error"] = self.standard_errors[name]
                if self.p_values:
                    row["p-value"] = self.p_values[name]
                writer.writerow(row)

        # Write raw results
        if file_path_results:
            self._write_results_to_csv(file_path=file_path_results)

    def to_json(self: Self, file_path: str = "results.json", write_results: bool = False):
        """Writes the computed metrics and (optionally) the raw results to a JSON-formatted file.

        Parameters
        ----------
        file_path : str, default=``"results.json"``
            Path to the output file.
        write_results : bool, default=False
            If true, the raw results are included in the output file.
            Otherwise, only the performance metrics are exported.
        """

        to_write = {"metrics": self.metrics}
        if self.standard_errors:
            to_write["standard_errors"] = self.standard_errors
        if self.p_values:
            to_write["p_values"] = self.p_values
        if write_results:
            to_write["results"] = self._json_preprocessed_results()
        with open(file_path, "w", encoding="utf-8") as file:
            file.write(json.dumps(to_write))

    @abstractmethod
    def _json_preprocessed_results(self: Self) -> dict:
        """Returns the raw results as a JSON-serializable dictionary.

        Returns
        -------
        json_preprocessed_results : dict
            Raw extraction technique results represented using JSON-serializable types.
        """
        ...

    @abstractmethod
    def _write_results_to_csv(self: Self, file_path: str = "results.csv"):
        """Writes the raw results to a CSV-formatted file.

        Parameters
        ----------
        file_path : str, default=``"results.csv"``
            Path to the output file.
        """
        ...

    def __str__(self: Self) -> str:
        """Returns a plaintext table containing the computed metrics.

        Returns
        -------
        table : str
            Plaintext table containing the computed performance metrics.
        """

        lines = ["Metric\tValue"]
        for name, value in self.metrics.items():
            is_number = isinstance(value, numbers.Real) and not isinstance(value, bool)
            lines.append(f"{name}\t{value:.3f}" if is_number else f"{name}\t{value}")
        return "\n".join(lines)


# Backwards-compatible alias: this class was previously named ``ExtractionTechniqueResults``.
ExtractionTechniqueResults = Results
