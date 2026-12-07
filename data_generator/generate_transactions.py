"""Behavioural transaction simulator.

Transactions are NOT random. Each customer follows a hidden persona and style profile:

* order count, timing and seasonality depend on persona (frequent, seasonal, inactive...)
* each order has an *anchor* product chosen from the customer's style preferences,
  modulated by month-of-year seasonality
* complementary items are added to the same basket with probabilities from the hidden
  complement graph (shirt -> trousers/belt, sneakers -> socks, handbag -> wallet ...)
* complements NOT bought in the same basket become "pending needs" that may anchor a
  *later* order — this is the cross-sell-over-time signal the models must learn
* repeat purchases (replenishables like socks/perfume) are simulated separately so we
  can show the difference between cross-sell and repeat purchasing
* price-segment, brand loyalty, discount sensitivity and channel mix follow persona
* product availability respects launch dates (cold-start products) and discontinuation

Digital engagement events (views / wishlist / add-to-cart) are emitted alongside.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .catalog import (COMPLEMENTS, MONTHLY_VOLUME, PERSONAS, REPLENISHABLE, SALE_MONTHS, SEASONALITY, STYLES,
                      SUBCATEGORIES)

EST_LINES_PER_ORDER = 1.67   # calibration constant used to hit target_transaction_lines


class _World:
    """Pre-computed lookup arrays shared by all customers."""

    def __init__(self, products: pd.DataFrame, hidden_p: pd.DataFrame, start: pd.Timestamp, n_days: int):
        self.sub_names = [s[1] for s in SUBCATEGORIES]
        self.sub_cat = [s[0] for s in SUBCATEGORIES]
        self.sub_idx = {s: i for i, s in enumerate(self.sub_names)}
        n_sub = len(self.sub_names)
        hp = hidden_p.set_index("product_id").loc[products["product_id"]]
        self.pid = products["product_id"].to_numpy()
        self.p_sub = products["subcategory"].map(self.sub_idx).to_numpy()
        self.p_seg = products["price_segment"].map({"budget": 0, "mid": 1, "premium": 2}).to_numpy()
        self.p_brand = products["brand"].to_numpy()
        self.p_cat = products["category"].to_numpy()
        self.p_price = products["price"].to_numpy(dtype=float)
        self.p_pop = hp["popularity"].to_numpy(dtype=float)
        self.p_from = hp["sell_from_day"].to_numpy()
        self.p_until = hp["sell_until_day"].to_numpy()
        self.by_sub = [np.where(self.p_sub == i)[0] for i in range(n_sub)]

        style_mat = np.zeros((n_sub, len(STYLES)))
        for i, (_, _, styles, _, _) in enumerate(SUBCATEGORIES):
            if "all" in styles:
                style_mat[i, :] = 0.6
            for st in styles:
                if st != "all":
                    style_mat[i, STYLES.index(st)] = 1.0
        self.style_mat = style_mat
        self.assort_w = np.array([s[4] for s in SUBCATEGORIES])

        self.season = np.ones((13, n_sub))
        for sub, months in SEASONALITY.items():
            for m, v in months.items():
                self.season[m, self.sub_idx[sub]] = v

        self.comp = {self.sub_idx[a]: [(self.sub_idx[b], s) for b, s in lst] for a, lst in COMPLEMENTS.items()}
        self.replenishable = np.array([s in REPLENISHABLE for s in self.sub_names])

        self.start = start
        self.n_days = n_days
        day_dates = start + pd.to_timedelta(np.arange(n_days), unit="D")
        self.day_month = day_dates.month.to_numpy()
        self.day_vol = np.array([MONTHLY_VOLUME[m] for m in self.day_month])
        seasonal_boost = {10: 3.0, 11: 3.0, 1: 2.0, 7: 2.0, 12: 1.4}
        self.day_vol_seasonal = np.array([seasonal_boost.get(m, 0.35) for m in self.day_month])


def generate_transactions(rng: np.random.Generator, customers: pd.DataFrame, truth: pd.DataFrame,
                          products: pd.DataFrame, hidden_p: pd.DataFrame, stores: pd.DataFrame,
                          start: pd.Timestamp, end: pd.Timestamp, target_lines: int
                          ) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_days = (end - start).days + 1
    W = _World(products, hidden_p, start, n_days)
    truth = truth.set_index("customer_id").loc[customers["customer_id"]].reset_index()

    # ---- store assignment ------------------------------------------------------
    physical = stores[stores["store_type"] != "Online"]
    online_store = stores.loc[stores["store_type"] == "Online", "store_id"].iloc[0]
    by_city = physical.groupby("city")["store_id"].apply(list).to_dict()
    by_region = physical.groupby("region")["store_id"].apply(list).to_dict()
    all_physical = physical["store_id"].tolist()

    # ---- calibrate order volume to hit the target number of lines ---------------
    reg_day = (pd.to_datetime(customers["registration_date"]) - start).dt.days.clip(lower=0).to_numpy()
    span_frac = np.clip((n_days - reg_day) / n_days, 0, 1)
    base_mean = np.array([PERSONAS[p]["mean_orders"] for p in truth["persona"]])
    scale = target_lines / max(1.0, (base_mean * span_frac).sum() * EST_LINES_PER_ORDER)

    lines: list[tuple] = []
    events: list[tuple] = []
    order_seq = 0

    for ci, cust in customers.iterrows():
        t = truth.iloc[ci]
        persona = t["persona"]
        P = PERSONAS[persona]
        first_day = int(reg_day[ci])
        if first_day >= n_days:
            continue
        last_day = n_days - 1
        if persona == "inactive":
            last_day = min(last_day, first_day + 120)        # churned after a few months
        lam = P["mean_orders"] * scale * span_frac[ci]
        n_orders = rng.poisson(lam)

        style_vec = t[[f"style_{s}" for s in STYLES]].to_numpy(dtype=float)
        pref_sub = (W.style_mat @ style_vec) * W.assort_w
        if persona == "fashion_enthusiast":
            pref_sub = pref_sub ** 0.7                       # explores more subcategories
        pref_sub = pref_sub / pref_sub.sum()
        seg_pref = np.array(P["seg"])
        brand_boost = 1.0 + 3.0 * P["brand_loyal"]
        pref_brand: dict[str, str] = {}
        online_prob = float(t["online_prob"])
        digital_prob = min(0.95, online_prob * 0.9 + 0.05)

        home_candidates = by_city.get(cust["city"]) or by_region.get(cust["region"]) or all_physical
        home_store = home_candidates[rng.integers(len(home_candidates))]

        def sample_product(sub: int, day: int) -> int | None:
            cand = W.by_sub[sub]
            cand = cand[(W.p_from[cand] <= day) & (W.p_until[cand] > day)]
            if cand.size == 0:
                return None
            w = W.p_pop[cand] * seg_pref[W.p_seg[cand]]
            cat = W.sub_cat[sub]
            if cat not in pref_brand:   # brand preference forms on first category purchase
                pref_brand[cat] = W.p_brand[cand[rng.integers(cand.size)]]
            w = w * np.where(W.p_brand[cand] == pref_brand[cat], brand_boost, 1.0)
            if persona == "fashion_enthusiast":
                w = w * np.where(day - W.p_from[cand] < 45, 2.5, 1.0)   # early adopters of new launches
            return int(cand[rng.choice(cand.size, p=w / w.sum())])

        # Browse-only behaviour for registered customers without orders (cold start)
        if n_orders == 0:
            if rng.random() < online_prob:
                for _ in range(rng.integers(1, 5)):
                    d = int(rng.integers(first_day, n_days))
                    p = sample_product(int(rng.choice(len(pref_sub), p=pref_sub)), d)
                    if p is not None:
                        events.append((cust["customer_id"], W.pid[p], "view", d, rng.random(),
                                       "app" if rng.random() < 0.6 else "web"))
            continue

        day_w = (W.day_vol_seasonal if persona == "seasonal" else W.day_vol)[first_day:last_day + 1]
        order_days = np.sort(rng.choice(np.arange(first_day, last_day + 1), size=n_orders, p=day_w / day_w.sum()))

        pending: dict[int, float] = {}
        owned: list[int] = []
        for d in order_days:
            d = int(d)
            month = int(W.day_month[d])
            basket: list[int] = []
            # 1) Anchor: either a pending complementary need (cross-sell over time) or a fresh preference draw
            if pending and rng.random() < 0.40:
                subs = np.array(list(pending))
                w = np.array([pending[s] for s in subs]) * W.season[month, subs]
                anchor_sub = int(subs[rng.choice(subs.size, p=w / w.sum())])
                pending.pop(anchor_sub, None)
            else:
                w = pref_sub * W.season[month]
                anchor_sub = int(rng.choice(len(w), p=w / w.sum()))
            a = sample_product(anchor_sub, d)
            if a is None:
                continue
            basket.append(a)
            # 2) Same-basket complements
            for cs, strength in W.comp.get(anchor_sub, []):
                if rng.random() < strength * P["basket"]:
                    p = sample_product(cs, d)
                    if p is not None:
                        basket.append(p)
            # 3) Unrelated extra item
            if rng.random() < 0.12 * P["basket"]:
                w = pref_sub * W.season[month]
                p = sample_product(int(rng.choice(len(w), p=w / w.sum())), d)
                if p is not None:
                    basket.append(p)
            # 4) Repeat purchase of an owned product (replenishables more likely)
            p_repeat = 0.10 + (0.12 if persona == "frequent" else 0.0)
            if owned and rng.random() < p_repeat:
                owned_arr = np.array(owned)
                w = np.where(W.replenishable[W.p_sub[owned_arr]], 4.0, 1.0)
                cand = int(owned_arr[rng.choice(owned_arr.size, p=w / w.sum())])
                if W.p_until[cand] > d:
                    basket.append(cand)
            basket = list(dict.fromkeys(basket))     # de-duplicate, keep order

            # 5) Update pending complementary needs
            basket_subs = {int(W.p_sub[b]) for b in basket}
            for k in list(pending):
                pending[k] *= 0.85                     # needs fade over time
            for b in basket:
                for cs, strength in W.comp.get(int(W.p_sub[b]), []):
                    if cs not in basket_subs:
                        pending[cs] = max(pending.get(cs, 0.0), strength * 0.8)

            # 6) Channel, store, time, discounts
            is_online = rng.random() < online_prob
            store = online_store if is_online else (home_store if rng.random() < 0.85 else
                                                    all_physical[rng.integers(len(all_physical))])
            hour = int(rng.integers(0, 24)) if is_online else int(rng.integers(10, 22))
            ts = start + pd.Timedelta(days=d, hours=hour, minutes=int(rng.integers(0, 60)))
            order_seq += 1
            order_id = f"O{order_seq:07d}"
            disc_p = 0.12 + 0.45 * P["disc"] + (0.30 if month in SALE_MONTHS else 0.0)
            for b in basket:
                sub = W.sub_names[W.p_sub[b]]
                qty = int(rng.choice([1, 2, 3], p=[0.5, 0.35, 0.15])) if sub == "Socks" else \
                    int(rng.choice([1, 2], p=[0.92, 0.08]))
                unit = W.p_price[b]
                pct = float(rng.choice([0.1, 0.2, 0.3, 0.4], p=[0.35, 0.35, 0.2, 0.1])) if rng.random() < disc_p else 0.0
                gross = unit * qty
                discount = round(gross * pct, 2)
                lines.append((order_id, cust["customer_id"], W.pid[b], store, ts, qty, unit, discount,
                              round(gross - discount, 2), "Online" if is_online else "Store"))
                # Digital engagement preceding the purchase
                if rng.random() < digital_prob:
                    vd = max(first_day, d - int(rng.integers(0, 7)))
                    events.append((cust["customer_id"], W.pid[b], "view", vd, rng.random(),
                                   "app" if rng.random() < 0.6 else "web"))
                    if rng.random() < 0.3:
                        events.append((cust["customer_id"], W.pid[b], "wishlist", vd, rng.random(), "app"))
                    if is_online and rng.random() < 0.6:
                        events.append((cust["customer_id"], W.pid[b], "add_to_cart", d, 0.0, "app"))
            owned.extend(basket)
            # Consideration browsing of complementary needs (may convert in a later order)
            if pending and rng.random() < digital_prob * 0.5:
                top = sorted(pending, key=pending.get, reverse=True)[:2]
                for s in top:
                    vd = d + int(rng.integers(1, 21))
                    if vd < n_days:
                        p = sample_product(s, vd)
                        if p is not None:
                            events.append((cust["customer_id"], W.pid[p], "view", vd, rng.random(),
                                           "app" if rng.random() < 0.6 else "web"))

    tx = pd.DataFrame(lines, columns=["order_id", "customer_id", "product_id", "store_id", "transaction_date",
                                      "quantity", "unit_price", "discount", "net_amount", "sales_channel"])
    tx = tx.sort_values(["transaction_date", "order_id"]).reset_index(drop=True)
    tx.insert(0, "transaction_id", [f"T{i:08d}" for i in range(1, len(tx) + 1)])

    ev = pd.DataFrame(events, columns=["customer_id", "product_id", "event_type", "day", "frac", "engagement_channel"])
    ev["event_timestamp"] = start + pd.to_timedelta(ev["day"] + ev["frac"].clip(0, 0.999), unit="D")
    ev = ev.drop(columns=["day", "frac"]).sort_values("event_timestamp").reset_index(drop=True)
    ev = ev[["customer_id", "product_id", "event_type", "event_timestamp", "engagement_channel"]]
    return tx, ev
