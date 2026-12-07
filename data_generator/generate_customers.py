"""Customer master generation (with hidden persona truth kept separately)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .catalog import AGE_GROUPS, AGE_WEIGHTS, PERSONAS, REGION_WEIGHTS, REGIONS, STYLES


def generate_customers(rng: np.random.Generator, n: int, start: pd.Timestamp, end: pd.Timestamp,
                       new_customer_share: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (customer_master, hidden_truth).

    hidden_truth contains persona, style preferences and behavioural parameters used
    by the transaction simulator. It is written to a separate truth table and is never
    ingested, so models cannot "cheat" by seeing the generating segment.
    """
    ids = np.array([f"C{i:06d}" for i in range(1, n + 1)])
    persona_names = list(PERSONAS)
    persona = rng.choice(persona_names, size=n, p=[PERSONAS[p]["share"] for p in persona_names])

    regions = rng.choice(list(REGION_WEIGHTS), size=n, p=list(REGION_WEIGHTS.values()))
    cities = np.array([rng.choice(REGIONS[r]) for r in regions])
    age = rng.choice(AGE_GROUPS, size=n, p=AGE_WEIGHTS)

    # Registration: most existing members registered 2019..start, a share during the window
    is_new = rng.random(n) < new_customer_share
    old_span = (start - pd.Timestamp("2019-01-01")).days
    win_span = (end - start).days
    reg_offsets = np.where(is_new, rng.integers(0, win_span, n), -rng.integers(1, old_span, n))
    registration = start + pd.to_timedelta(reg_offsets, unit="D")

    tier_probs = {
        "premium": [0.10, 0.25, 0.40, 0.25], "frequent": [0.10, 0.30, 0.40, 0.20],
        "fashion_enthusiast": [0.20, 0.35, 0.30, 0.15],
    }
    tiers = np.array([rng.choice(["Basic", "Silver", "Gold", "Platinum"],
                                 p=tier_probs.get(p, [0.50, 0.30, 0.15, 0.05])) for p in persona])

    online_p = np.array([PERSONAS[p]["online"] for p in persona])
    online_p = np.clip(online_p + np.where(np.isin(age, ["18-24", "25-34"]), 0.15, -0.05), 0.05, 0.95)
    pref = np.where(online_p > 0.6, "Online", np.where(online_p < 0.35, "Store", "Omnichannel"))

    # Style preferences: Dirichlet, nudged by age (younger -> casual/western)
    style = rng.dirichlet([1.0, 1.0, 1.0, 1.0], size=n)
    young = np.isin(age, ["18-24", "25-34"])
    style[young, 1] += 0.35
    style[young, 2] += 0.20
    style[~young, 0] += 0.25
    style[~young, 3] += 0.25
    style = style / style.sum(axis=1, keepdims=True)

    customers = pd.DataFrame({
        "customer_id": ids,
        "registration_date": registration.date,
        "age_group": age,
        "city": cities,
        "region": regions,
        "loyalty_tier": tiers,
        "preferred_channel": pref,
        "whatsapp_opt_in": rng.random(n) < 0.72,
    })
    truth = pd.DataFrame({
        "customer_id": ids, "persona": persona, "online_prob": online_p,
        **{f"style_{s}": style[:, i] for i, s in enumerate(STYLES)},
    })
    return customers, truth
