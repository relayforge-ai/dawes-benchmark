"""Offline tests for stratified Parquet + Pareto publisher."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq

from src.iuk.publish_v17 import (
    LEADERBOARD_COLUMNS,
    PublishV17,
    synthetic_demo_rows,
)


def test_synthetic_export_parquet_and_pareto(tmp_path: Path) -> None:
    rows = synthetic_demo_rows()
    publisher = PublishV17(tmp_path / "out")
    result = publisher.publish(rows, run_id="offline-synth-1")

    parquet_path = Path(result["artifacts"]["leaderboard_parquet"])
    assert parquet_path.exists()
    table = pq.read_table(parquet_path)
    assert table.column_names == list(LEADERBOARD_COLUMNS)
    assert table.num_rows == 3

    results_json = Path(result["artifacts"]["results_json"])
    payload = json.loads(results_json.read_text())
    assert payload["schema"] == "iuk.leaderboard.v1.7"
    assert len(payload["rows"]) == 3

    for key in (
        "accuracy_vs_usd_per_1k_svg",
        "accuracy_vs_usd_per_1k_png",
        "accuracy_vs_vram_svg",
        "accuracy_vs_vram_png",
    ):
        path = Path(result["artifacts"][key])
        assert path.exists()
        assert path.stat().st_size > 0

    attestation = json.loads(Path(result["attestation"]).read_text())
    assert attestation["schema"] == "EvalAttestationV1"
    assert attestation["run_id"] == "offline-synth-1"
    assert "leaderboard_parquet" in attestation["content_sha256"]
