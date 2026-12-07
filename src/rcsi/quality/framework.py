"""Reusable data profiling and validation framework.

* ``profile_table``  — column-level profile (nulls, cardinality, ranges, distributions)
* ``Rule``           — a named, severity-tagged check returning a boolean "failed" mask
* ``run_rules``      — evaluates rules, applies severity thresholds, returns result rows
* ``enforce_gate``   — raises QualityGateError when a critical rule breaches its threshold

Results are persisted to ``monitoring.dq_results`` and ``monitoring.data_profile``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from ..common.runtime import utcnow


class QualityGateError(RuntimeError):
    """Critical data quality failure — dependent processing must stop."""


@dataclass
class Rule:
    table: str
    name: str
    description: str
    severity: str                                  # critical | high | medium
    check: Callable[[pd.DataFrame, dict], pd.Series]   # returns boolean mask of FAILED rows
    why: str = ""                                  # why the rule protects downstream quality

    def evaluate(self, df: pd.DataFrame, refs: dict) -> tuple[int, int]:
        if df is None or len(df) == 0:
            # an empty table only fails the explicit non-empty completeness rule
            return (1, 1) if self.name == "table_not_empty" else (0, 0)
        failed = self.check(df, refs)
        return len(df), int(np.asarray(failed, dtype=bool).sum())


def profile_table(df: pd.DataFrame, table: str, layer: str, run_id: str) -> pd.DataFrame:
    rows = []
    n = len(df)
    for col in [c for c in df.columns if not c.startswith("_")]:
        s = df[col]
        row = dict(run_id=run_id, layer=layer, table_name=table, column_name=col, dtype=str(s.dtype),
                   row_count=n, null_count=int(s.isna().sum()),
                   null_pct=float(s.isna().mean()) if n else 0.0,
                   distinct_count=int(s.nunique(dropna=True)),
                   cardinality_ratio=float(s.nunique(dropna=True) / n) if n else 0.0,
                   min_value=None, max_value=None, mean_value=None, std_value=None,
                   p25=None, p50=None, p75=None, top_values=None, profiled_at=utcnow())
        num = pd.to_numeric(s, errors="coerce") if s.dtype == object else s
        if pd.api.types.is_bool_dtype(s):
            row["top_values"] = str(s.value_counts(dropna=True).head(3).to_dict())
        elif pd.api.types.is_numeric_dtype(num) and num.notna().mean() > 0.95 and not pd.api.types.is_bool_dtype(num):
            d = num.dropna().astype(float)
            if len(d):
                row.update(min_value=str(d.min()), max_value=str(d.max()), mean_value=float(d.mean()),
                           std_value=float(d.std()) if len(d) > 1 else 0.0,
                           p25=float(d.quantile(.25)), p50=float(d.quantile(.5)), p75=float(d.quantile(.75)))
        elif pd.api.types.is_datetime64_any_dtype(s) or col.endswith(("_date", "_timestamp", "last_updated")):
            d = pd.to_datetime(s, errors="coerce").dropna()
            if len(d):
                row.update(min_value=str(d.min()), max_value=str(d.max()))
        else:
            row["top_values"] = str(s.astype(str).value_counts().head(5).to_dict())
        rows.append(row)
    return pd.DataFrame(rows)


def run_rules(rules: list[Rule], tables: dict[str, pd.DataFrame], refs: dict, thresholds: dict,
              layer: str, run_id: str) -> pd.DataFrame:
    out = []
    now = utcnow()
    for r in rules:
        df = tables.get(r.table)
        if df is None:
            continue
        try:
            checked, failed = r.evaluate(df, refs)
            err = ""
        except Exception as exc:  # a broken rule is itself a failure, never silently skipped
            checked, failed, err = len(df), len(df), f"rule error: {exc}"
        pct = failed / checked if checked else 0.0
        thr = float(thresholds.get(r.severity, 0.0))
        status = "PASS" if failed == 0 else ("WARN" if pct <= thr else "FAIL")
        out.append(dict(run_id=run_id, layer=layer, table_name=r.table, rule_name=r.name,
                        rule_description=r.description + (f" [{err}]" if err else ""), severity=r.severity,
                        records_checked=checked, failed_records=failed, failure_pct=round(pct, 6),
                        threshold=thr, status=status, why_it_matters=r.why, executed_at=now))
    return pd.DataFrame(out)


def enforce_gate(results: pd.DataFrame, stop_on_critical: bool = True) -> None:
    if results.empty:
        return
    bad = results[(results["severity"] == "critical") & (results["status"] == "FAIL")]
    if len(bad) and stop_on_critical:
        detail = "; ".join(f"{r.table_name}.{r.rule_name}: {r.failure_pct:.2%} > {r.threshold:.2%}"
                           for r in bad.itertuples())
        raise QualityGateError(f"Critical data quality failure(s) — stopping dependent processing: {detail}")
