"""Business activation — SIMULATION ONLY.

Turns recommendation signals into marketing audiences, personalised message previews
and a Reverse-ETL payload preview. Nothing is sent anywhere: ``live`` mode is
deliberately not implemented and raises, so the POC cannot contact customers or
production marketing systems even if misconfigured.
"""
from __future__ import annotations

import json

import pandas as pd

from ..common.runtime import RunContext, utcnow


class ActivationModeError(PermissionError):
    pass


def assert_simulation(mode: str) -> None:
    if mode != "simulation":
        raise ActivationModeError(
            f"Activation mode '{mode}' is not permitted in this POC. Only 'simulation' is implemented; "
            "connecting to real marketing systems requires explicit authorisation, consent checks and a "
            "separate, reviewed integration.")


def build_audience(recs: pd.DataFrame, history: pd.DataFrame, customers: pd.DataFrame, max_rank: int = 3,
                   min_score: float = 0.0, categories: list | None = None, require_eligible: bool = True,
                   sources: list | None = None) -> pd.DataFrame:
    a = recs[(recs["recommendation_rank"] <= max_rank) & (recs["recommendation_score"] >= min_score)]
    if categories:
        a = a[a["category"].isin(categories)]
    if sources:
        a = a[a["recommendation_source"].isin(sources)]
    if require_eligible:
        a = a[a["is_eligible"].astype(bool)]
    last = (history.sort_values("transaction_date", ascending=False).drop_duplicates("customer_id")
            [["customer_id", "product_name", "category", "transaction_date"]]
            .rename(columns={"product_name": "anchor_item", "category": "anchor_category",
                             "transaction_date": "anchor_date"}))
    cols = [c for c in ["customer_id", "region", "city", "loyalty_tier", "preferred_channel"] if c in customers.columns]
    a = a.merge(last, on="customer_id", how="left").merge(customers[cols], on="customer_id", how="left")
    a["anchor_item"] = a["anchor_item"].fillna("your recent purchase")
    a["anchor_category"] = a["anchor_category"].fillna("recent")
    return a.reset_index(drop=True)


def render_message(row: dict, template: str) -> str:
    vals = {"first_name": "there", **{k: ("" if pd.isna(v) else v) for k, v in row.items()}}
    try:
        return template.format(**vals)
    except KeyError as exc:
        return f"[template error: missing field {exc}]"


def reverse_etl_payload(audience: pd.DataFrame, channel: str, campaign_id: str) -> list[dict]:
    """Preview of what a CRM / engagement platform would receive (no network call)."""
    out = []
    for cid, g in audience.groupby("customer_id"):
        out.append({"campaign_id": campaign_id, "channel": channel, "customer_ref": cid,
                    "recommendations": [{"product_id": r.recommended_entity_id, "rank": int(r.recommendation_rank),
                                         "score": float(r.recommendation_score), "reason_code": r.reason_code}
                                        for r in g.itertuples()],
                    "model_version": str(g["model_version"].iloc[0]), "valid_until": str(g["valid_until"].iloc[0]),
                    "mode": "simulation"})
    return out


def run_activation_simulation(ctx: RunContext) -> dict:
    cfg, store = ctx.cfg, ctx.store
    assert_simulation(cfg.get("activation.mode", "simulation"))
    recs = store.read("serving", "recommendations")
    hist = store.read("gold", "customer_purchase_history")
    cust = store.read("silver", "customers")
    aud = build_audience(recs, hist, cust, max_rank=int(cfg.get("activation.default_min_rank", 3)))
    tpl = cfg.get("activation.message_templates.whatsapp")
    aud["channel"] = "whatsapp"
    aud["message_preview"] = [render_message(r, tpl) for r in aud.to_dict("records")]
    aud["activation_mode"] = "simulation"
    aud["campaign_id"] = f"SIM-{ctx.run_id}"
    store.write(aud, "serving", "activation_audience")
    payload = reverse_etl_payload(aud.head(500), "whatsapp", f"SIM-{ctx.run_id}")
    log = pd.DataFrame([dict(run_id=ctx.run_id, campaign_id=f"SIM-{ctx.run_id}", channel="whatsapp",
                             audience_customers=int(aud["customer_id"].nunique()), audience_rows=len(aud),
                             messages_sent=0, mode="simulation", payload_sample=json.dumps(payload[:2])[:4000],
                             created_at=utcnow())])
    store.write(log, "monitoring", "activation_log", mode="append")
    return dict(audience_customers=int(aud["customer_id"].nunique()), rows=len(aud))
