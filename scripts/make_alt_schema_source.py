"""Create an 'alternative source system' to prove source independence.

Generates synthetic data, then RENAMES every column to a different naming convention
(cust_no, sku, bill_dt, ...) and writes CSV files — as if exported from another retailer's
POS / CRM. configs/alt_schema_demo.yaml maps them back to the contract; the rest of the
pipeline is unchanged.

    python scripts/make_alt_schema_source.py --config alt_schema_demo
    python -m rcsi.pipeline --config alt_schema_demo --job all
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from data_generator import generate_all  # noqa: E402
from rcsi.common.config import load_config, repo_root  # noqa: E402


def main(config: str = "alt_schema_demo") -> dict:
    cfg = load_config(config)
    data = generate_all(cfg.section("synthetic"))
    mapping = cfg.section("source.column_mapping")
    out = {}
    for entity, path in cfg.section("source.tables").items():
        df = data[entity].rename(columns={contract: src for contract, src in mapping.get(entity, {}).items()})
        p = Path(path) if Path(path).is_absolute() else repo_root() / path
        p.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(p, index=False)
        out[entity] = (str(p), list(df.columns)[:6])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="alt_schema_demo")
    for k, v in main(ap.parse_args().config).items():
        print(f"{k:12s} -> {v[0]}  columns: {v[1]}...")
