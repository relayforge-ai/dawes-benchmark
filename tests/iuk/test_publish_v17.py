"""Offline tests for stratified Parquet + Pareto publisher."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from src.iuk.publish_v17 import (
    LEADERBOARD_COLUMNS,
    PublishV17,
    pareto_frontier,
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


def test_pareto_plots_stratified_by_class_and_regime(tmp_path: Path) -> None:
    rows = synthetic_demo_rows()
    paths = PublishV17(tmp_path).write_pareto_plots(rows)
    for row in rows:
        regime = row["inference_regime"]
        for key in (f"accuracy_vs_usd_per_1k_{regime}_svg", f"accuracy_vs_vram_{regime}_png"):
            assert paths[key].stat().st_size > 0
    svg = paths["accuracy_vs_usd_per_1k_svg"].read_text()
    for row in rows:
        assert f"{row['footprint_class']} / {row['sovereignty_class']}" in svg
    assert "Pareto frontier" in svg


def test_pareto_frontier_excludes_dominated_points() -> None:
    points = [(0.0, 0.4), (1.0, 0.3), (2.0, 0.6), (3.0, 0.6), (5.0, 0.9)]
    assert pareto_frontier(points) == [0, 2, 4]


def test_invalid_inference_regime_rejected(tmp_path: Path) -> None:
    rows = synthetic_demo_rows()
    rows[0]["inference_regime"] = "vibes"
    with pytest.raises(ValueError, match="inference_regime"):
        PublishV17(tmp_path).write_parquet(rows)
