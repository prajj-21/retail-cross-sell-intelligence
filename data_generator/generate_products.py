"""Product master generation with long-tail popularity and cold-start products."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .catalog import ADJECTIVES, BRANDS, SUBCATEGORIES, TIER_PRICE_MULT

_SINGULAR = {"Shirts": "Shirt", "T-Shirts": "T-Shirt", "Tops": "Top", "Trousers": "Trousers", "Jeans": "Jeans",
             "Skirts": "Skirt", "Kurtas": "Kurta", "Sarees": "Saree", "Kurta Sets": "Kurta Set",
             "Sneakers": "Sneakers", "Formal Shoes": "Formal Shoes", "Sandals": "Sandals", "Socks": "Socks (3-pack)",
             "Innerwear": "Innerwear Set", "Handbags": "Handbag", "Backpacks": "Backpack", "Wallets": "Wallet",
             "Belts": "Belt", "Earrings": "Earrings", "Dupattas": "Dupatta", "Sunglasses": "Sunglasses",
             "Perfumes": "Eau de Parfum", "Makeup": "Lip & Cheek Kit", "Jackets": "Jacket", "Sweaters": "Sweater"}


def generate_products(rng: np.random.Generator, n: int, start: pd.Timestamp, end: pd.Timestamp,
                      new_product_share: float, inactive_share: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (product_master, hidden_product_params)."""
    weights = np.array([s[4] for s in SUBCATEGORIES])
    counts = np.maximum(2, np.floor(weights / weights.sum() * n)).astype(int)
    # Adjust to hit exactly n products
    while counts.sum() < n:
        counts[rng.integers(len(counts))] += 1
    while counts.sum() > n:
        i = int(np.argmax(counts))
        counts[i] -= 1

    rows, params = [], []
    pid = 1
    for (cat, sub, styles, (lo, hi), _), cnt in zip(SUBCATEGORIES, counts):
        brands = BRANDS[cat]
        for rank in range(cnt):
            brand, tier = brands[rng.integers(len(brands))]
            price = rng.uniform(lo, hi) * TIER_PRICE_MULT[tier]
            price = float(np.round(price / 50) * 50 - 1)            # retail price points: 1249, 1999...
            name = f"{brand} {ADJECTIVES[rng.integers(len(ADJECTIVES))]} {_SINGULAR[sub]}"
            # Long-tail popularity: Zipf-like within subcategory, randomised rank order
            pop = 1.0 / (rank + 1) ** 1.05
            rows.append(dict(product_id=f"P{pid:05d}", product_name=name, category=cat, subcategory=sub,
                             brand=brand, price=max(price, 99.0)))
            params.append(dict(product_id=f"P{pid:05d}", popularity=pop, brand_tier=tier))
            pid += 1

    products = pd.DataFrame(rows)
    hidden = pd.DataFrame(params)
    # Shuffle popularity within subcategory so product_id order carries no signal
    hidden["popularity"] = hidden.groupby(products["subcategory"])["popularity"].transform(
        lambda s: rng.permutation(s.values))

    # Price segment = tertile of price within subcategory (documented business rule)
    products["price_segment"] = products.groupby("subcategory")["price"].transform(
        lambda s: pd.qcut(s.rank(method="first"), 3, labels=["budget", "mid", "premium"]).astype(str))

    n_p = len(products)
    launch_offsets = -rng.integers(30, 900, n_p)                 # most launched before the window
    is_new = rng.random(n_p) < new_product_share
    window_days = (end - start).days
    launch_offsets[is_new] = rng.integers(window_days - 60, window_days - 5, is_new.sum())
    products["launch_date"] = (start + pd.to_timedelta(launch_offsets, unit="D")).date
    inactive = (~is_new) & (rng.random(n_p) < inactive_share)
    products["active_status"] = ~inactive
    # Discontinued products stop selling ~ half-way through the window
    # Integer day offsets relative to window start (avoids datetime-unit ambiguity)
    hidden["sell_until_day"] = np.where(inactive, window_days // 2, window_days + 1)
    hidden["sell_from_day"] = launch_offsets
    hidden["is_new_product"] = is_new
    return products, hidden
