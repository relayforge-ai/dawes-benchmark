"""Stratified leaderboard Parquet + Pareto plot builder (IUK v1.7).

Exports Hugging Face–compatible Parquet, results.json, headless matplotlib
Pareto charts (Accuracy vs $/1k Q and Accuracy vs local VRAM), and an
EvalAttestationV1 manifest for ``carapace attest-eval``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from .runner_v17 import INFERENCE_REGIMES  # noqa: E402

FOOTPRINT_COLORS = {
    "edge_le_14b": "#2A7AC4",
    "workstation_15_70b": "#C45E2A",
    "frontier_api": "#0A0A0A",
}
SOVEREIGNTY_MARKERS = {
    "us_allied_open": "o",
    "non_allied_open": "^",
    "proprietary_api": "s",
}

FOOTPRINT_CLASSES = ("edge_le_14b", "workstation_15_70b", "frontier_api")
SOVEREIGNTY_CLASSES = ("us_allied_open", "non_allied_open", "proprietary_api")

LEADERBOARD_COLUMNS = (
    "model_id",
    "footprint_class",
    "sovereignty_class",
    "inference_regime",
    "overall_score",
    "isa_score",
    "ci_95_lower",
    "ci_95_upper",
    "truncation_rate",
    "judge_kappa",
    "usd_per_1k_q",
    "local_vram_gib",
)


@dataclass
class EvalAttestationV1:
    """Manifest consumed by ``carapace attest-eval``."""

    schema: str = "EvalAttestationV1"
    created_at_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    benchmark_id: str = "iuk-v1.7"
    run_id: str = ""
    producer: str = "dawes-benchmark/publish_v17"
    artifacts: dict[str, str] = field(default_factory=dict)
    content_sha256: dict[str, str] = field(default_factory=dict)
    notes: str = (
        "Offline-publishable stratified leaderboard; no sealed question payload."
    )
    monthly_budget_policy: Mapping[str, float] = field(
        default_factory=lambda: {
            "monthly_cap_usd": 45.0,
            "kill_pct": 0.90,
            "hard_abort_pct": 1.00,
        }
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_row(row: Mapping[str, Any]) -> dict[str, Any]:
    missing = [c for c in LEADERBOARD_COLUMNS if c not in row]
    if missing:
        raise ValueError(f"Leaderboard row missing columns: {missing}")

    if row["footprint_class"] not in FOOTPRINT_CLASSES:
        raise ValueError(f"Invalid footprint_class={row['footprint_class']!r}")
    if row["sovereignty_class"] not in SOVEREIGNTY_CLASSES:
        raise ValueError(
            f"Invalid sovereignty_class={row['sovereignty_class']!r}"
        )
    if row["inference_regime"] not in INFERENCE_REGIMES:
        raise ValueError(f"Invalid inference_regime={row['inference_regime']!r}")

    out = {c: row[c] for c in LEADERBOARD_COLUMNS}
    return out


def pareto_frontier(points: Sequence[tuple[float, float]]) -> list[int]:
    """Indices of points not dominated (lower x is better, higher y is better)."""
    order = sorted(range(len(points)), key=lambda i: (points[i][0], -points[i][1]))
    frontier: list[int] = []
    best_y = float("-inf")
    for i in order:
        if points[i][1] > best_y:
            frontier.append(i)
            best_y = points[i][1]
    return frontier


class PublishV17:
    """Build stratified Parquet/JSON leaderboard + Pareto plots."""

    def __init__(self, output_dir: str | Path) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def normalize_rows(
        self, rows: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        return [validate_row(r) for r in rows]

    def write_results_json(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        path: Optional[Path] = None,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> Path:
        path = path or (self.output_dir / "results.json")
        payload = {
            "schema": "iuk.leaderboard.v1.7",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "columns": list(LEADERBOARD_COLUMNS),
            "rows": self.normalize_rows(rows),
            "meta": dict(meta or {}),
        }
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        return path

    def write_parquet(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        path: Optional[Path] = None,
    ) -> Path:
        path = path or (self.output_dir / "leaderboard.parquet")
        normalized = self.normalize_rows(rows)
        table = pa.Table.from_pylist(normalized)
        # Ensure stable column order for HF consumers.
        table = table.select(list(LEADERBOARD_COLUMNS))
        pq.write_table(table, path)
        return path

    def write_pareto_plots(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        stem: str = "pareto",
    ) -> dict[str, Path]:
        """Render Accuracy vs $/1k Q and Accuracy vs VRAM as SVG+PNG.

        Color encodes footprint (weight) class, marker encodes sovereignty
        class, and the non-dominated frontier is drawn. One chart pair covers
        all rows, plus one pair per inference_regime present.
        """
        normalized = self.normalize_rows(rows)
        paths: dict[str, Path] = {}

        def _save(fig: Any, name: str) -> None:
            for ext in ("svg", "png"):
                out = self.output_dir / f"{stem}_{name}.{ext}"
                with plt.rc_context({"svg.fonttype": "none"}):
                    fig.savefig(out, bbox_inches="tight", dpi=120)
                paths[f"{name}_{ext}"] = out
            plt.close(fig)

        def _chart(subset: Sequence[Mapping[str, Any]], x_key: str, xlabel: str, title: str, name: str) -> None:
            points = [(float(r[x_key]), float(r["overall_score"])) for r in subset]
            fig, ax = plt.subplots(figsize=(7.5, 5.0))
            seen: set[tuple[str, str]] = set()
            for r, (x, y) in zip(subset, points):
                key = (r["footprint_class"], r["sovereignty_class"])
                ax.scatter(
                    [x], [y], s=56, zorder=3,
                    c=FOOTPRINT_COLORS[key[0]],
                    marker=SOVEREIGNTY_MARKERS[key[1]],
                    label=None if key in seen else f"{key[0]} / {key[1]}",
                )
                seen.add(key)
                ax.annotate(str(r["model_id"]), (x, y), textcoords="offset points", xytext=(6, 4), fontsize=8)
            front = [points[i] for i in pareto_frontier(points)]
            if len(front) > 1:
                ax.step([p[0] for p in front], [p[1] for p in front], where="post",
                        color="#888888", linestyle="--", zorder=2, label="Pareto frontier")
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Overall accuracy")
            ax.set_title(title)
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=7, title="footprint / sovereignty", title_fontsize=7)
            _save(fig, name)

        strata: list[tuple[str, Sequence[Mapping[str, Any]]]] = [("", normalized)]
        for regime in INFERENCE_REGIMES:
            subset = [r for r in normalized if r["inference_regime"] == regime]
            if subset:
                strata.append((regime, subset))

        for regime, subset in strata:
            suffix = f"_{regime}" if regime else ""
            scope = regime or "all regimes"
            _chart(subset, "usd_per_1k_q", "USD per 1,000 questions",
                   f"IUK v1.7 Pareto — Accuracy vs $/1,000 Questions ({scope})",
                   f"accuracy_vs_usd_per_1k{suffix}")
            _chart(subset, "local_vram_gib", "Local VRAM (GiB)",
                   f"IUK v1.7 Pareto — Accuracy vs Local VRAM (GiB) ({scope})",
                   f"accuracy_vs_vram{suffix}")

        return paths

    def write_attestation(
        self,
        *,
        run_id: str,
        artifact_paths: Mapping[str, Path],
        path: Optional[Path] = None,
    ) -> Path:
        path = path or (self.output_dir / "eval_attestation_v1.json")
        artifacts = {k: str(v.name) for k, v in artifact_paths.items()}
        digests = {k: _sha256_file(v) for k, v in artifact_paths.items()}
        attestation = EvalAttestationV1(
            run_id=run_id,
            artifacts=artifacts,
            content_sha256=digests,
        )
        path.write_text(json.dumps(attestation.to_dict(), indent=2) + "\n")
        return path

    def publish(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        run_id: str,
        meta: Optional[Mapping[str, Any]] = None,
    ) -> dict[str, Any]:
        """Write Parquet, JSON, Pareto plots, and attestation manifest."""
        results_path = self.write_results_json(rows, meta=meta)
        parquet_path = self.write_parquet(rows)
        plot_paths = self.write_pareto_plots(rows)
        artifact_paths = {
            "results_json": results_path,
            "leaderboard_parquet": parquet_path,
            **plot_paths,
        }
        attestation_path = self.write_attestation(
            run_id=run_id, artifact_paths=artifact_paths
        )
        return {
            "output_dir": str(self.output_dir),
            "artifacts": {k: str(v) for k, v in artifact_paths.items()},
            "attestation": str(attestation_path),
            "rows": self.normalize_rows(rows),
        }


def synthetic_demo_rows() -> list[dict[str, Any]]:
    """Fixture rows for offline publisher tests (no live scores)."""
    return [
        {
            "model_id": "edge-mini-7b",
            "footprint_class": "edge_le_14b",
            "sovereignty_class": "us_allied_open",
            "inference_regime": "zero_shot_weights",
            "overall_score": 0.42,
            "isa_score": 0.40,
            "ci_95_lower": 0.35,
            "ci_95_upper": 0.49,
            "truncation_rate": 0.01,
            "judge_kappa": 0.71,
            "usd_per_1k_q": 0.0,
            "local_vram_gib": 8.0,
        },
        {
            "model_id": "workstation-70b",
            "footprint_class": "workstation_15_70b",
            "sovereignty_class": "non_allied_open",
            "inference_regime": "base_plus_rag",
            "overall_score": 0.61,
            "isa_score": 0.58,
            "ci_95_lower": 0.55,
            "ci_95_upper": 0.67,
            "truncation_rate": 0.02,
            "judge_kappa": 0.66,
            "usd_per_1k_q": 0.0,
            "local_vram_gib": 48.0,
        },
        {
            "model_id": "frontier-api-x",
            "footprint_class": "frontier_api",
            "sovereignty_class": "proprietary_api",
            "inference_regime": "extended_reasoning",
            "overall_score": 0.74,
            "isa_score": 0.70,
            "ci_95_lower": 0.68,
            "ci_95_upper": 0.79,
            "truncation_rate": 0.05,
            "judge_kappa": 0.62,
            "usd_per_1k_q": 12.5,
            "local_vram_gib": 0.0,
        },
    ]
