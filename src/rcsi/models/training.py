"""Training, temporal evaluation, model selection and registration.

Protocol (all cut-offs are half-open):
  history ........................ | validation (30d) | test (60d) |
                                   val_start          test_start   data_end

  A. Fit at val_start -> tune ALS hyper-parameters and hybrid weights on the VALIDATION window
  B. Evaluate every strategy (tuned) on validation -> SELECT the champion here
  C. Refit at test_start -> report unbiased TEST metrics for every strategy
  D. Refit on all data (cutoff = data_end) with the champion as default strategy
     -> log the bundle as an MLflow pyfunc -> register -> alias "champion"

Selection never looks at the test window, so the reported test metrics are an honest
(synthetic-data) estimate. Every number written to ml.* tables is also logged to MLflow.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ..common.mlflow_utils import registered_model_name, setup_mlflow
from ..common.runtime import RunContext, utcnow
from ..evaluation.ground_truth import build_ground_truth
from ..evaluation.metrics import category_hit_rate, evaluate
from ..features.build import SilverData, split_dates
from ..inference.engine import RecommendationEngine
from .als import ALSRecommender
from .bundle import STRATEGIES, ModelBundle, build_bundle, training_data


def dataset_version(sd: SilverData) -> str:
    t = sd.transactions
    sig = f"{len(t)}|{t['net_amount'].sum():.2f}|{t['transaction_date'].max()}|{len(sd.products)}|{len(sd.customers)}"
    return "silver.transactions@" + hashlib.sha1(sig.encode()).hexdigest()[:12]


def evaluate_bundle(bundle: ModelBundle, sd: SilverData, start, end, strategies, cfg, gt=None) -> tuple[list[dict], dict]:
    """Evaluate strategies of a bundle on [start, end). Returns (metric rows, ground-truth)."""
    gt = gt or build_ground_truth(sd.transactions, sd.products, start, end)
    k_values = [int(k) for k in cfg.get("evaluation.k_values", [5, 10])]
    warm_ids = np.sort(gt["warm"]["customer_id"].unique())
    max_c = cfg.get("evaluation.max_eval_customers")
    if max_c and len(warm_ids) > int(max_c):
        warm_ids = np.random.default_rng(0).choice(warm_ids, int(max_c), replace=False)
    cold_ids = gt["cold"]["customer_id"].unique()
    engine = RecommendationEngine(bundle)
    catalog = len(bundle.products)
    rows = []
    for s in strategies:
        t0 = time.perf_counter()
        recs = engine.recommend(np.concatenate([warm_ids, cold_ids]), strategy=s, top_k=max(k_values),
                                apply_availability=bool(cfg.get("evaluation.apply_availability_filter", False)),
                                apply_inactive=False, run_id="evaluation")
        infer_s = time.perf_counter() - t0
        rr = recs.rename(columns={"recommended_entity_id": "product_id", "recommendation_rank": "rank"})
        segments = {"warm": gt["warm"][gt["warm"]["customer_id"].isin(warm_ids)],
                    "light_history": gt["light"][gt["light"]["customer_id"].isin(warm_ids)],
                    "cold_start": gt["cold"]}
        for seg, truth in segments.items():
            if truth.empty:
                continue
            m = evaluate(rr, truth, k_values, catalog, bundle.products)
            if seg == "warm":
                m["category_hit_rate_at_10"] = category_hit_rate(rr, gt["new_categories"], max(k_values), bundle.products)
                m["model_recommendation_share"] = float((rr["recommendation_source"] == "model").mean())
                m["inference_seconds"] = infer_s
            for name, val in m.items():
                rows.append(dict(model_name=s, segment=seg, metric=name, value=float(val)))
    return rows, gt


def _metric(rows, model, metric, segment="warm"):
    for r in rows:
        if r["model_name"] == model and r["metric"] == metric and r["segment"] == segment:
            return r["value"]
    return float("nan")


def train_and_register(ctx: RunContext) -> dict:
    import mlflow
    from mlflow.models import infer_signature
    from mlflow.types.schema import ColSpec, Schema

    cfg, store = ctx.cfg, ctx.store
    backend = cfg.get("storage.backend", "local")
    setup_mlflow(cfg, backend)
    sd = SilverData.load(store)
    sp = split_dates(sd.data_end, int(cfg.get("split.validation_days", 30)), int(cfg.get("split.test_days", 60)))
    primary = cfg.get("evaluation.primary_metric", "ndcg_at_10")
    strategies = [s for s in cfg.get("models.enabled", list(STRATEGIES)) if s in STRATEGIES]
    dsv = dataset_version(sd)
    feature_cfg = cfg.section("features")
    eval_rows, tuning_rows = [], []

    with mlflow.start_run(run_name=f"training-{ctx.run_id}") as parent:
        mlflow.set_tags({"pipeline_run_id": ctx.run_id, "environment": cfg.environment, "dataset_version": dsv,
                         "poc": "synthetic-data", "stage": "training"})
        mlflow.log_params({"val_start": sp["val_start"].date(), "test_start": sp["test_start"].date(),
                           "data_end": sp["data_end"].date(), "primary_metric": primary, "dataset_version": dsv,
                           "feature_config": json.dumps(feature_cfg)[:500]})

        # ---------------------------------------------------------------- A. tuning on validation
        val_end = sp["test_start"]
        td_val = training_data(sd, sp["val_start"], cfg)
        bundle_val, _ = build_bundle(sd, sp["val_start"], cfg, td=td_val)
        gt_val = build_ground_truth(sd.transactions, sd.products, sp["val_start"], val_end)
        grid = cfg.section("models.als.tuning_grid") or {}
        keys = list(grid)
        best_als, best_score = None, -1.0
        base_als = {k: v for k, v in cfg.section("models.als").items() if k != "tuning_grid"}
        for combo in itertools.product(*[grid[k] for k in keys]) if keys else [()]:
            params = {**base_als, **dict(zip(keys, combo))}
            with mlflow.start_run(run_name="tune-als", nested=True):
                t0 = time.perf_counter()
                bundle_val.als = ALSRecommender(**params).fit(td_val)
                dur = time.perf_counter() - t0
                rows, _ = evaluate_bundle(bundle_val, sd, sp["val_start"], val_end, ["als"], cfg, gt_val)
                score = _metric(rows, "als", primary)
                mlflow.log_params(params)
                mlflow.log_metrics({f"val_{primary}": score, "training_seconds": dur,
                                    "final_loss": bundle_val.als.loss_history[-1]})
                mlflow.set_tags({"tuning": "als", "window": "validation"})
            tuning_rows.append(dict(tuning="als", params=json.dumps(params), metric=primary, value=score,
                                    training_seconds=dur))
            if score > best_score:
                best_score, best_als = score, params
        bundle_val.als = ALSRecommender(**best_als).fit(td_val)

        best_w, best_score = cfg.get("models.hybrid.weights"), -1.0
        for w in cfg.get("models.hybrid.tuning_grid", []) or [best_w]:
            bundle_val.hybrid_weights = dict(w)
            rows, _ = evaluate_bundle(bundle_val, sd, sp["val_start"], val_end, ["hybrid"], cfg, gt_val)
            score = _metric(rows, "hybrid", primary)
            tuning_rows.append(dict(tuning="hybrid_weights", params=json.dumps(w), metric=primary, value=score,
                                    training_seconds=0.0))
            with mlflow.start_run(run_name="tune-hybrid", nested=True):
                mlflow.log_params({f"w_{k}": v for k, v in w.items()})
                mlflow.log_metric(f"val_{primary}", score)
                mlflow.set_tags({"tuning": "hybrid_weights", "window": "validation"})
            if score > best_score:
                best_score, best_w = score, dict(w)
        bundle_val.hybrid_weights = best_w

        # ---------------------------------------------------------------- B. validation of all strategies
        val_rows, _ = evaluate_bundle(bundle_val, sd, sp["val_start"], val_end, strategies, cfg, gt_val)
        for r in val_rows:
            eval_rows.append({**r, "window": "validation", "window_start": sp["val_start"], "window_end": val_end})

        # ---------------------------------------------------------------- C. test (refit at test_start)
        bundle_test, timings = build_bundle(sd, sp["test_start"], cfg, als_params=best_als, hybrid_weights=best_w)
        test_rows, gt_test = evaluate_bundle(bundle_test, sd, sp["test_start"], sp["data_end"], strategies, cfg)
        for r in test_rows:
            eval_rows.append({**r, "window": "test", "window_start": sp["test_start"], "window_end": sp["data_end"]})
        timings["hybrid"] = timings["als"] + timings["association"] + timings["popularity"]

        model_params = {"popularity": bundle_test.popularity.params, "association": bundle_test.association.params,
                        "als": best_als, "hybrid": {"weights": best_w, **bundle_test.meta["candidate_sizes"]}}
        run_ids = {}
        for s in strategies:
            with mlflow.start_run(run_name=f"model-{s}", nested=True) as r:
                run_ids[s] = r.info.run_id
                flat = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in model_params[s].items()}
                mlflow.log_params(flat)
                mlflow.log_params({"model_name": s, "dataset_version": dsv,
                                   "training_period": f"< {sp['test_start'].date()}",
                                   "evaluation_period": f"[{sp['test_start'].date()}, {sp['data_end'].date()})",
                                   "validation_period": f"[{sp['val_start'].date()}, {val_end.date()})"})
                mlflow.set_tags({"model_family": s, "poc": "synthetic-data"})
                metrics = {f"{'val' if r_['window'] == 'validation' else 'test'}_{r_['segment']}_{r_['metric']}": r_["value"]
                           for r_ in eval_rows if r_["model_name"] == s}
                metrics["training_seconds"] = float(timings.get(s, 0.0))
                mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in metrics.items() if np.isfinite(v)})

        # ---------------------------------------------------------------- selection (validation only)
        guard = cfg.section("evaluation.guardrails")
        cand = []
        for s in strategies:
            score = _metric(val_rows, s, primary)
            cov = _metric(val_rows, s, "customer_coverage")
            cat_cov = _metric(val_rows, s, "catalog_coverage")
            ok = cov >= guard.get("min_customer_coverage", 0) and cat_cov >= guard.get("min_catalog_coverage", 0)
            cand.append(dict(model_name=s, val_primary=score, customer_coverage=cov, catalog_coverage=cat_cov,
                             guardrails_passed=ok, test_primary=_metric(test_rows, s, primary)))
        sel = pd.DataFrame(cand).sort_values("val_primary", ascending=False)
        passed = sel[sel["guardrails_passed"]]
        champion = (passed if len(passed) else sel).iloc[0]["model_name"]
        base = sel[sel["model_name"] == "popularity"]
        lift_txt = ""
        if len(base) and champion != "popularity":
            b = float(base["val_primary"].iloc[0])
            c = float(sel[sel["model_name"] == champion]["val_primary"].iloc[0])
            lift_txt = f" That is {c / b:.1f}x the popularity baseline ({b:.4f})." if b > 0 else ""
        champ = sel[sel["model_name"] == champion].iloc[0]
        reason = (f"'{champion}' has the highest validation {primary} ({float(champ['val_primary']):.4f}) "
                  f"among strategies passing guardrails (customer coverage >= {guard.get('min_customer_coverage')}, "
                  f"catalog coverage >= {guard.get('min_catalog_coverage')}).{lift_txt} "
                  f"Its untouched test-window {primary} is {float(champ['test_primary']):.4f}. "
                  f"Results are on synthetic data and do not establish real-world effectiveness.")
        mlflow.log_param("champion_strategy", champion)
        mlflow.set_tag("selection_reason", reason[:5000])

        # ---------------------------------------------------------------- D. final fit + register
        t0 = time.perf_counter()
        final, _ = build_bundle(sd, sp["data_end"], cfg, als_params=best_als, hybrid_weights=best_w,
                                default_strategy=champion)
        final.meta.update(training_run_id=ctx.run_id, dataset_version=dsv, trained_at=str(utcnow()),
                          mlflow_parent_run_id=parent.info.run_id)
        final_secs = time.perf_counter() - t0
        model_name = registered_model_name(cfg, backend)
        from ..serving.pyfunc_model import CrossSellRecommenderModel
        with tempfile.TemporaryDirectory() as tmp:
            bdir = final.save(Path(tmp) / "bundle")
            example_in = pd.DataFrame({"customer_id": [final.history["customer_id"].iloc[0]], "top_k": [5],
                                       "strategy": [champion]})
            schema_in = Schema([ColSpec("string", "customer_id"), ColSpec("long", "top_k", required=False),
                                ColSpec("string", "strategy", required=False)])
            ex_out = RecommendationEngine(final).recommend(example_in["customer_id"], top_k=5)
            for c in ["generated_at", "valid_until"]:
                ex_out[c] = ex_out[c].astype(str)
            sig = infer_signature(example_in, ex_out)
            sig = type(sig)(inputs=schema_in, outputs=sig.outputs)
            with mlflow.start_run(run_name="champion-bundle", nested=True) as fr:
                import mlflow.pyfunc
                import scipy
                import pyarrow
                reqs = [f"mlflow=={mlflow.__version__}", f"pandas=={pd.__version__}", f"numpy=={np.__version__}",
                        f"scipy=={scipy.__version__}", f"pyarrow=={pyarrow.__version__}"]
                info = mlflow.pyfunc.log_model(
                    name="model", python_model=CrossSellRecommenderModel(), artifacts={"bundle": str(bdir)},
                    code_paths=[str(Path(__import__("rcsi").__file__).parent)], signature=sig, input_example=example_in,
                    pip_requirements=reqs, model_config={"max_top_k": int(cfg.get("serving.max_top_k", 50))},
                    registered_model_name=model_name)
                mlflow.log_params({"default_strategy": champion, "als_params": json.dumps(best_als),
                                   "hybrid_weights": json.dumps(best_w), "training_period": f"< {sp['data_end'].date()}",
                                   "dataset_version": dsv})
                mlflow.log_metric("training_seconds", final_secs)
                mlflow.log_dict(sel.to_dict(orient="records"), "selection/candidates.json")
                mlflow.set_tags({"champion": champion, "pipeline_run_id": ctx.run_id})
                final_run_id = fr.info.run_id
        version = str(info.registered_model_version)
        client = mlflow.tracking.MlflowClient()
        require_approval = bool(cfg.get("mlflow.require_manual_approval", False))
        alias = "challenger" if require_approval else cfg.get("mlflow.champion_alias", "champion")
        client.set_registered_model_alias(model_name, alias, version)
        client.set_model_version_tag(model_name, version, "default_strategy", champion)
        client.set_model_version_tag(model_name, version, "dataset_version", dsv)
        client.set_model_version_tag(model_name, version, "validation_" + primary,
                                     f"{float(sel[sel['model_name'] == champion]['val_primary'].iloc[0]):.5f}")
        mlflow.log_param("registered_version", version)

    # -------------------------------------------------------------------- persist results to tables
    now = utcnow()
    ev = pd.DataFrame(eval_rows)
    ev["training_run_id"] = ctx.run_id
    ev["mlflow_run_id"] = ev["model_name"].map(run_ids)
    ev["dataset_version"] = dsv
    ev["evaluated_at"] = now
    store.write(ev, "ml", "model_evaluation", mode="append")
    tr = pd.DataFrame(tuning_rows).assign(training_run_id=ctx.run_id, evaluated_at=now)
    store.write(tr, "ml", "tuning_results", mode="append")
    sel = sel.assign(training_run_id=ctx.run_id, champion=lambda d: d["model_name"] == champion,
                     selection_metric=primary, selection_reason=reason, registered_model=model_name,
                     registered_version=version, alias=alias, selected_at=now)
    store.write(sel, "ml", "model_selection", mode="append")
    store.write(pd.DataFrame([dict(registered_model=model_name, version=version, alias=alias,
                                   default_strategy=champion, mlflow_run_id=final_run_id,
                                   training_run_id=ctx.run_id, dataset_version=dsv, data_end=sp["data_end"],
                                   registered_at=now, als_params=json.dumps(best_als),
                                   hybrid_weights=json.dumps(best_w))]), "ml", "model_registry_log", mode="append")
    # Gold training / evaluation datasets (as used for the test window)
    tdt = training_data(sd, sp["test_start"], cfg)
    store.write(tdt.interactions.assign(split="train", cutoff=sp["test_start"]), "gold", "training_dataset")
    store.write(gt_test["warm"].assign(segment="warm", window_start=sp["test_start"], window_end=sp["data_end"]),
                "gold", "evaluation_dataset")
    store.write(gt_test["stats"].assign(training_run_id=ctx.run_id), "ml", "evaluation_window_stats", mode="append")
    ctx.log.info("Champion: %s (registered %s v%s, alias=%s). %s", champion, model_name, version, alias, reason)
    return dict(champion=champion, version=version, model_name=model_name, alias=alias, reason=reason,
                selection=sel)
