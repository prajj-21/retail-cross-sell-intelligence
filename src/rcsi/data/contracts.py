"""Standardised internal data contracts.

Everything downstream of the source adapter (quality, silver, features, models,
engine, app) depends ONLY on these contracts — never on a particular source system.
Onboarding a new source = mapping its columns onto these names in YAML.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Column:
    name: str
    dtype: str            # string | date | timestamp | int | float | bool
    required: bool = True
    description: str = ""


@dataclass(frozen=True)
class EntityContract:
    entity: str
    grain: str
    primary_key: tuple[str, ...]
    columns: tuple[Column, ...]
    required_entity: bool = True

    @property
    def required_columns(self) -> list[str]:
        return [c.name for c in self.columns if c.required]

    @property
    def column_names(self) -> list[str]:
        return [c.name for c in self.columns]

    def dtype(self, col: str) -> str:
        return next(c.dtype for c in self.columns if c.name == col)


C = Column
CONTRACTS: dict[str, EntityContract] = {
    "customers": EntityContract(
        "customers", "one row per customer", ("customer_id",), (
            C("customer_id", "string", True, "Pseudonymous customer identifier"),
            C("registration_date", "date", True, "Loyalty / account registration date"),
            C("age_group", "string", False, "Banded age, e.g. 25-34"),
            C("city", "string", False, "Home city"),
            C("region", "string", False, "Sales region"),
            C("loyalty_tier", "string", False, "Loyalty tier"),
            C("preferred_channel", "string", False, "Declared preferred channel"),
            C("whatsapp_opt_in", "bool", False, "Marketing consent for WhatsApp nudges"),
        )),
    "products": EntityContract(
        "products", "one row per product (SKU/style)", ("product_id",), (
            C("product_id", "string"), C("product_name", "string"),
            C("category", "string"), C("subcategory", "string"),
            C("brand", "string", False), C("price", "float"),
            C("price_segment", "string", False, "budget / mid / premium (derived if absent)"),
            C("active_status", "bool", False, "Is the product currently sellable"),
            C("launch_date", "date", False, "First sellable date"),
        )),
    "transactions": EntityContract(
        "transactions", "one row per order line", ("transaction_id",), (
            C("transaction_id", "string"), C("order_id", "string"),
            C("customer_id", "string"), C("product_id", "string"),
            C("store_id", "string", False), C("transaction_date", "timestamp"),
            C("quantity", "int"), C("unit_price", "float"),
            C("discount", "float", False, "Discount amount for the line"),
            C("net_amount", "float"), C("sales_channel", "string", False),
        )),
    "stores": EntityContract(
        "stores", "one row per store", ("store_id",), (
            C("store_id", "string"), C("store_name", "string", False),
            C("city", "string", False), C("region", "string", False), C("store_type", "string", False),
        ), required_entity=False),
    "inventory": EntityContract(
        "inventory", "one row per product x store snapshot", ("product_id", "store_id"), (
            C("product_id", "string"), C("store_id", "string"),
            C("available_quantity", "int"), C("availability_status", "string", False),
            C("last_updated", "timestamp", False),
        ), required_entity=False),
    "returns": EntityContract(
        "returns", "one row per return event", ("return_id",), (
            C("return_id", "string"), C("transaction_id", "string"),
            C("product_id", "string", False), C("return_date", "date"),
            C("returned_quantity", "int"), C("return_reason", "string", False),
        ), required_entity=False),
    "engagement": EntityContract(
        "engagement", "one row per digital engagement event", (), (
            C("customer_id", "string"), C("product_id", "string"),
            C("event_type", "string"), C("event_timestamp", "timestamp"),
            C("engagement_channel", "string", False),
        ), required_entity=False),
}

ENTITIES = list(CONTRACTS)
