"""bench.matrix_aggregator — collect CellResult JSONs into a summary.

Pure read-only module.  Given a directory of ``{cell_id}.json`` files
produced by :mod:`bench.cell_runner`, produce:

- :class:`SummaryStats` (overall TTFT/ITL/reconcile counts)
- per-topology breakdown: ``dict[Topology, list[CellResult]]``
- :class:`CampaignReport` (cells completed, cost, duration)
- ``summary.json`` written via :func:`write_summary`

Skips non-JSON + corrupt JSON files; raises ``ValueError`` if any
``*.json`` filename does not match the cell's ``cell_id`` field.
"""

from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime
from math import isfinite
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from bench.schema.cell_schema import (
    CellCostBasis,
    CellResult,
    SummaryStats,
    Topology,
)


class CampaignReport(BaseModel):
    """Top-level rollup: how many cells ran, how long, how much."""

    model_config = ConfigDict(extra="forbid")

    n_cells_completed: int = Field(ge=0)
    n_cells_failed: int = Field(ge=0)
    total_duration_s: float = Field(ge=0.0)
    cost_usd: float = Field(ge=0.0)
    pod_id: str
    started_at: datetime
    ended_at: datetime
    completed_cell_ids: list[str] | None = None
    failed_cell_ids: list[str] | None = None
    pass_id: str | None = None


def aggregate(cells_dir: Path, *, corrupt_files: list[str] | None = None) -> list[CellResult]:
    """Load all valid CellResult JSONs from ``cells_dir`` (sorted by cell_id).

    - Skips non-JSON files silently.
    - Skips corrupt JSON files silently (the per-cell JSON may be partial
      if a previous run crashed mid-write; those cells must be re-run).
    - Raises ``ValueError`` if any JSON's ``cell_id`` does not match its
      filename — this guards against silent rename mistakes that would
      produce a result table whose row labels don't match the file names.
    """
    cells_dir = Path(cells_dir)
    json_files = sorted(p for p in cells_dir.glob("*.json") if p.is_file())
    if not json_files:
        raise ValueError(f"no CellResult JSONs in {cells_dir}")

    results: list[CellResult] = []
    for path in json_files:
        if path.name in {"summary.json", "preflight.json"}:
            continue
        try:
            text = path.read_text()
            result = CellResult.model_validate_json(text)
        except (ValueError, OSError):
            if corrupt_files is not None:
                corrupt_files.append(path.name)
            continue
        if result.cell_id != path.stem:
            raise ValueError(f"cell_id mismatch: file={path.name} cell_id={result.cell_id!r}")
        results.append(result)

    if not results:
        raise ValueError(
            f"no valid CellResult JSONs in {cells_dir} "
            f"(found {len(json_files)} .json files, none parsed)"
        )

    results.sort(key=lambda r: r.cell_id)
    return results


def per_topology_breakdown(
    results: list[CellResult],
) -> dict[Topology, list[CellResult]]:
    """Group cells by topology.  Always returns an entry for every Topology."""
    grouped: dict[Topology, list[CellResult]] = defaultdict(list)
    for r in results:
        grouped[r.topology].append(r)
    return dict(grouped)


def write_summary(
    cells_dir: Path,
    campaign: CampaignReport,
    cost_per_hour_usd: float | None,
    *,
    cost_basis: CellCostBasis | None = None,
    expected_cell_ids: set[str] | None = None,
) -> Path:
    """Write one pass record and a study rollup over the full directory.

    Only cells carrying this pass’s matching allocation enter cost totals. A resource
    invoice requires billed intervals, separate from these per-cell durations.
    """
    cells_dir = Path(cells_dir)
    corrupt_files: list[str] = []
    results = aggregate(cells_dir, corrupt_files=corrupt_files)
    rate = None if cost_per_hour_usd is None else float(cost_per_hour_usd)
    if rate is not None and (not isfinite(rate) or rate < 0):
        raise ValueError("hourly rate must be finite and nonnegative")

    completed = set(campaign.completed_cell_ids or ())
    priced: dict[str, float] = {}
    if rate is not None and cost_basis is not None and campaign.pass_id is not None:
        for cell in results:
            allocation = cell.cost_allocation
            if (
                allocation is None
                or allocation.pass_id != campaign.pass_id
                or allocation.rate_usd != rate
                or allocation.basis != cost_basis
                or cell.cell_id not in completed
                or (expected_cell_ids is not None and cell.cell_id not in expected_cell_ids)
            ):
                continue
            multiplier = allocation.basis.device_multiplier(cell.topology)
            if multiplier is not None:
                priced[cell.cell_id] = cell.duration_s / 3600.0 * rate * multiplier

    def estimated_cost(cells: list[CellResult]) -> float | None:
        amounts = [priced[cell.cell_id] for cell in cells if cell.cell_id in priced]
        return sum(amounts) if amounts else None

    summary = SummaryStats.from_results(results)
    grouped = per_topology_breakdown(results)

    per_topology_payload: dict[str, dict[str, object]] = {}
    for topo, cells in sorted(grouped.items(), key=lambda kv: kv[0].value):
        n = len(cells)
        reconciled = [c for c in cells if c.reconcile_passes]
        n_reconciled = len(reconciled)
        # Honest aggregate: means over reconciled only. Stub cells
        # have mean_ttft_ms=0 because they never produced telemetry —
        # averaging those zeros with real measurements silently masks
        # the truth. See SummaryStats.from_results for the same logic.
        if n_reconciled:
            mean_ttft = sum(c.mean_ttft_ms for c in reconciled) / n_reconciled
            mean_itl = sum(c.mean_itl_ms for c in reconciled) / n_reconciled
            success_rate = sum(c.success_rate for c in reconciled) / n_reconciled
        else:
            mean_ttft = 0.0
            mean_itl = 0.0
            success_rate = 0.0
        per_topology_payload[topo.value] = {
            "n_cells": n,
            "n_reconciled": n_reconciled,
            "mean_ttft_ms": mean_ttft,
            "mean_itl_ms": mean_itl,
            "success_rate": success_rate,
            "n_unreconciled": n - n_reconciled,
            "n_thermal_warnings": sum(1 for c in cells if c.has_thermal_warning),
            "total_cost_usd": estimated_cost(cells),
            "n_costed_cells": sum(cell.cell_id in priced for cell in cells),
        }

    valid_cell_ids = {result.cell_id for result in results}
    corrupt_cell_ids = {Path(name).stem for name in corrupt_files}
    payload: dict[str, object] = {
        "campaign": campaign.model_dump(mode="json"),
        "campaign_scope": {
            "kind": "pass",
            "cell_ids": campaign.completed_cell_ids,
            "failed_cell_ids": campaign.failed_cell_ids,
            "reported_cost_status": "unverified_estimate",
        },
        "summary": summary.model_dump(mode="json"),
        "study_scope": {
            "kind": "full_cell_directory",
            "valid_cell_ids": sorted(valid_cell_ids),
            "corrupt_files": corrupt_files,
            "unreconciled_cell_ids": [
                result.cell_id for result in results if not result.reconcile_passes
            ],
            "selected_grid_expected_count": len(expected_cell_ids)
            if expected_cell_ids is not None
            else None,
            "selected_grid_missing_cell_ids": (
                sorted(expected_cell_ids - valid_cell_ids - corrupt_cell_ids)
                if expected_cell_ids is not None
                else None
            ),
        },
        "per_topology": per_topology_payload,
        "cost": {
            "per_hour_usd": rate,
            "basis": cost_basis.model_dump(mode="json") if cost_basis else None,
            "n_cells": len(results),
            "n_costed_cells": len(priced),
            "scope": "current_pass_with_matching_cell_allocation",
            "priced_cell_ids": sorted(priced),
            "total_usd": estimated_cost(results),
            "interval_type": "cell_execution",
            "billed_cost_usd": None,
        },
    }

    out_path = cells_dir / "summary.json"
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(out_path)
    return out_path


__all__ = [
    "CampaignReport",
    "CellCostBasis",
    "aggregate",
    "per_topology_breakdown",
    "write_summary",
]
