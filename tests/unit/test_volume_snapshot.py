"""App snapshot path (no SQL warehouse): export to a folder, read back through a fake Files API."""
import io
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from rcsi.common.storage import LocalParquetStore, VolumeSnapshotStore, export_snapshot

SCHEMAS = {"silver": "rcsi_silver", "serving": "rcsi_serving"}


class FakeFiles:
    """Mimics databricks-sdk WorkspaceClient().files over a local directory."""
    def __init__(self, base: Path):
        self.base = base

    def _p(self, path):
        return self.base / path.lstrip("/")

    def download(self, path):
        p = self._p(path)
        if not p.exists():
            raise RuntimeError("NOT_FOUND: file does not exist")
        return SimpleNamespace(contents=io.BytesIO(p.read_bytes()))

    def list_directory_contents(self, path):
        p = self._p(path)
        if not p.exists():
            raise RuntimeError("NOT_FOUND")
        return [SimpleNamespace(name=x.name) for x in p.iterdir()]


def test_export_and_read_back_without_warehouse(tmp_path):
    src = LocalParquetStore(tmp_path / "lake", "db_certification", SCHEMAS)
    df = pd.DataFrame({"customer_id": ["C1", "C2"], "score": [1.0, 0.5]})
    df.attrs["metrics"] = object()            # Databricks-style non-JSON attrs must not break export
    src.write(df, "serving", "recommendations")
    src.write(df.head(1), "silver", "customers")
    vol = tmp_path / "Volumes" / "db_certification" / "rcsi_serving" / "app_snapshot"
    counts = export_snapshot(src, str(vol), ["silver", "serving"])
    assert counts == {"silver.customers": 1, "serving.recommendations": 2}

    store = VolumeSnapshotStore("/Volumes/db_certification/rcsi_serving/app_snapshot", "db_certification",
                                SCHEMAS, client=SimpleNamespace(files=FakeFiles(tmp_path)))
    assert store.list_tables("serving") == ["recommendations"]
    pd.testing.assert_frame_equal(store.read("serving", "recommendations"), df)
    assert store.read_or_empty("serving", "missing").empty
    assert store.exists("silver", "customers") and not store.exists("silver", "nope")
