"""Synthetic retail taxonomy, fictional brands and the *hidden* complement graph.

All brand names are invented for this POC. No real retailer's brands are used.

The complement graph (COMPLEMENTS) is the ground-truth "cross-sell physics" of the
synthetic world. It is NEVER given to the models; the models must rediscover these
relationships from transactions. This lets us check whether learned associations are
plausible (see docs/algorithm_explanation.md).
"""
from __future__ import annotations

# (category, subcategory, styles, (min_price, max_price), relative assortment weight)
SUBCATEGORIES: list[tuple[str, str, tuple[str, ...], tuple[int, int], float]] = [
    ("Topwear", "Shirts", ("formal", "casual"), (799, 2999), 1.4),
    ("Topwear", "T-Shirts", ("casual",), (399, 1299), 1.4),
    ("Topwear", "Tops", ("western",), (499, 1799), 1.2),
    ("Bottomwear", "Trousers", ("formal",), (999, 2999), 1.0),
    ("Bottomwear", "Jeans", ("casual", "western"), (1199, 3499), 1.1),
    ("Bottomwear", "Skirts", ("western",), (699, 1999), 0.6),
    ("Ethnic Wear", "Kurtas", ("ethnic",), (799, 3499), 1.3),
    ("Ethnic Wear", "Sarees", ("ethnic",), (1499, 7999), 0.8),
    ("Ethnic Wear", "Kurta Sets", ("ethnic",), (1499, 4999), 0.8),
    ("Footwear", "Sneakers", ("casual",), (1499, 4999), 1.0),
    ("Footwear", "Formal Shoes", ("formal",), (1999, 5999), 0.7),
    ("Footwear", "Sandals", ("ethnic", "casual"), (599, 1999), 0.8),
    ("Socks & Innerwear", "Socks", ("all",), (149, 499), 0.6),
    ("Socks & Innerwear", "Innerwear", ("all",), (299, 999), 0.6),
    ("Bags", "Handbags", ("western", "formal"), (1299, 5999), 0.8),
    ("Bags", "Backpacks", ("casual",), (999, 2999), 0.6),
    ("Small Leather Goods", "Wallets", ("formal", "all"), (499, 1999), 0.6),
    ("Small Leather Goods", "Belts", ("formal", "casual"), (499, 1499), 0.6),
    ("Jewellery & Accessories", "Earrings", ("ethnic", "western"), (199, 1499), 0.8),
    ("Jewellery & Accessories", "Dupattas", ("ethnic",), (399, 1499), 0.5),
    ("Jewellery & Accessories", "Sunglasses", ("casual", "western"), (699, 2499), 0.5),
    ("Beauty & Fragrance", "Perfumes", ("all",), (499, 2499), 0.6),
    ("Beauty & Fragrance", "Makeup", ("western", "all"), (299, 1299), 0.6),
    ("Winterwear", "Jackets", ("casual", "formal"), (1999, 5999), 0.6),
    ("Winterwear", "Sweaters", ("casual",), (999, 2999), 0.5),
]

STYLES = ("formal", "casual", "western", "ethnic")

# Hidden complement graph: anchor subcategory -> [(complementary subcategory, strength)]
# strength ~ probability the complement is added to the same basket (before persona scaling).
COMPLEMENTS: dict[str, list[tuple[str, float]]] = {
    "Shirts": [("Trousers", 0.45), ("Belts", 0.30), ("Formal Shoes", 0.15)],
    "T-Shirts": [("Jeans", 0.40), ("Sneakers", 0.20), ("Sunglasses", 0.12)],
    "Tops": [("Skirts", 0.30), ("Jeans", 0.25), ("Earrings", 0.20), ("Handbags", 0.12)],
    "Trousers": [("Shirts", 0.35), ("Belts", 0.30), ("Formal Shoes", 0.20)],
    "Jeans": [("T-Shirts", 0.35), ("Sneakers", 0.20), ("Belts", 0.18)],
    "Skirts": [("Tops", 0.40), ("Sandals", 0.18)],
    "Kurtas": [("Earrings", 0.32), ("Dupattas", 0.28), ("Sandals", 0.22)],
    "Sarees": [("Earrings", 0.40), ("Sandals", 0.18)],
    "Kurta Sets": [("Earrings", 0.32), ("Dupattas", 0.22), ("Sandals", 0.22)],
    "Sneakers": [("Socks", 0.50), ("T-Shirts", 0.12)],
    "Formal Shoes": [("Socks", 0.45), ("Belts", 0.20)],
    "Sandals": [("Kurtas", 0.08)],
    "Socks": [],
    "Innerwear": [("Socks", 0.20)],
    "Handbags": [("Wallets", 0.40), ("Perfumes", 0.12), ("Sunglasses", 0.12)],
    "Backpacks": [("Sneakers", 0.18), ("T-Shirts", 0.12)],
    "Wallets": [("Belts", 0.25)],
    "Belts": [("Wallets", 0.22)],
    "Earrings": [("Kurtas", 0.08)],
    "Dupattas": [("Kurtas", 0.15)],
    "Sunglasses": [],
    "Perfumes": [("Makeup", 0.18)],
    "Makeup": [("Perfumes", 0.12)],
    "Jackets": [("Sweaters", 0.15), ("Jeans", 0.18)],
    "Sweaters": [("Jeans", 0.15)],
}

# Subcategories that are naturally re-bought (repeat purchase, NOT cross-sell)
REPLENISHABLE = {"Socks", "Innerwear", "Perfumes", "Makeup", "T-Shirts"}

# Month-of-year demand multipliers per subcategory (1 = Jan ... 12 = Dec)
SEASONALITY: dict[str, dict[int, float]] = {
    "Jackets": {12: 3.0, 1: 3.0, 2: 1.5, 11: 1.8, 3: 0.5, 4: 0.2, 5: 0.15, 6: 0.15, 7: 0.2, 8: 0.2, 9: 0.3, 10: 0.7},
    "Sweaters": {12: 2.8, 1: 2.8, 2: 1.4, 11: 1.7, 3: 0.5, 4: 0.2, 5: 0.15, 6: 0.15, 7: 0.2, 8: 0.2, 9: 0.3, 10: 0.7},
    "Kurtas": {10: 2.2, 11: 2.4, 2: 1.3, 3: 1.2},
    "Sarees": {10: 2.6, 11: 2.8, 2: 1.4, 12: 1.3},
    "Kurta Sets": {10: 2.4, 11: 2.6, 2: 1.3},
    "Dupattas": {10: 1.8, 11: 2.0},
    "Earrings": {10: 1.6, 11: 1.8},
    "Sandals": {4: 1.5, 5: 1.6, 6: 1.4, 10: 1.2, 11: 1.2},
    "Sunglasses": {4: 1.6, 5: 1.8, 6: 1.3},
}

# Global monthly order-volume multipliers (end-of-season sales in Jan/Jul, festive Oct/Nov)
MONTHLY_VOLUME = {1: 1.2, 2: 0.95, 3: 0.95, 4: 0.9, 5: 0.9, 6: 0.95, 7: 1.2, 8: 0.95, 9: 1.0, 10: 1.35, 11: 1.4, 12: 1.1}
SALE_MONTHS = {1, 7}

BRANDS: dict[str, list[tuple[str, str]]] = {   # category -> [(brand, tier)]
    "Topwear": [("Northline", "budget"), ("Urbano Co", "mid"), ("Maison Vela", "premium")],
    "Bottomwear": [("Northline", "budget"), ("Denim Theory", "mid"), ("Maison Vela", "premium")],
    "Ethnic Wear": [("Saanjh", "budget"), ("Rangreza", "mid"), ("Aarohi Couture", "premium")],
    "Footwear": [("Stridewell", "budget"), ("Trailmark", "mid"), ("Calder & Finch", "premium")],
    "Socks & Innerwear": [("Comfy Basics", "budget"), ("Softlayer", "mid")],
    "Bags": [("Carryall", "budget"), ("Ostra", "mid"), ("Calder & Finch", "premium")],
    "Small Leather Goods": [("Carryall", "budget"), ("Ostra", "mid"), ("Calder & Finch", "premium")],
    "Jewellery & Accessories": [("Kora", "budget"), ("Saanjh", "mid"), ("Lumiere", "premium")],
    "Beauty & Fragrance": [("Glowup", "budget"), ("Lumen Beauty", "mid"), ("Vesta Parfums", "premium")],
    "Winterwear": [("Northline", "budget"), ("Urbano Co", "mid"), ("Maison Vela", "premium")],
}
TIER_PRICE_MULT = {"budget": 0.75, "mid": 1.0, "premium": 1.45}

ADJECTIVES = ["Classic", "Slim Fit", "Relaxed", "Everyday", "Signature", "Heritage", "Urban", "Essential",
              "Printed", "Solid", "Textured", "Festive", "Linen", "Cotton", "Premium", "Lightweight"]

REGIONS: dict[str, list[str]] = {
    "North": ["Delhi", "Chandigarh", "Jaipur", "Lucknow"],
    "West": ["Mumbai", "Pune", "Ahmedabad", "Surat"],
    "South": ["Bengaluru", "Chennai", "Hyderabad", "Kochi"],
    "East": ["Kolkata", "Bhubaneswar", "Guwahati", "Patna"],
}
REGION_WEIGHTS = {"North": 0.28, "West": 0.30, "South": 0.28, "East": 0.14}
AGE_GROUPS = ["18-24", "25-34", "35-44", "45-54", "55+"]
AGE_WEIGHTS = [0.18, 0.34, 0.25, 0.14, 0.09]

# Hidden personas (never exported to Bronze). mean_orders is per 12 months before scaling.
PERSONAS: dict[str, dict] = {
    "budget_conscious":   dict(share=0.25, mean_orders=4.0, seg=(0.65, 0.30, 0.05), disc=0.85, online=0.35, basket=0.85, brand_loyal=0.3),
    "premium":            dict(share=0.12, mean_orders=4.0, seg=(0.05, 0.35, 0.60), disc=0.15, online=0.40, basket=1.10, brand_loyal=0.6),
    "frequent":           dict(share=0.13, mean_orders=10.0, seg=(0.30, 0.50, 0.20), disc=0.45, online=0.45, basket=1.00, brand_loyal=0.4),
    "seasonal":           dict(share=0.15, mean_orders=4.0, seg=(0.35, 0.45, 0.20), disc=0.60, online=0.30, basket=1.00, brand_loyal=0.3),
    "fashion_enthusiast": dict(share=0.15, mean_orders=7.0, seg=(0.15, 0.45, 0.40), disc=0.35, online=0.65, basket=1.30, brand_loyal=0.5),
    "inactive":           dict(share=0.20, mean_orders=1.2, seg=(0.40, 0.45, 0.15), disc=0.50, online=0.30, basket=0.70, brand_loyal=0.2),
}
