"""Tests for bench/matrix_aggregator.py — collects CellResult JSONs into summary.

Pure read-only. Given a directory of valid CellResult JSONs, produce:
- SummaryStats (overall)
- per-topology breakdown (topology → list[CellResult])
- CampaignResult (n_cells_completed/failed, total_duration_s, cost_usd)
- a list[CellResult] sorted by cell_id

Tests use on-disk fixture JSONs (no mocks).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import pytest

from bench.matrix_aggregator import (
    CampaignReport,
    CellCostBasis,
    aggregate,
    per_topology_breakdown,
    write_summary,
)
from bench.schema.cell_schema import (
    CellCostAllocation,
    CellResult,
    Mix,
    Model,
    SummaryStats,
    ThermalReading,
    Topology,
)


def _cell(
    cell_id: str,
    topology: Topology = Topology.COLOCATED,
    model: Model = Model.QWEN2_5_7B,
    rate_rps: int = 4,
    mix: Mix = Mix.CHAT,
    mean_ttft_ms: float = 80.0,
    mean_itl_ms: float = 6.0,
    success_rate: float = 1.0,
    reconcile_passes: bool = True,
    duration_s: float = 12.3,
) -> CellResult:
    return CellResult(
        cell_id=cell_id,
        topology=topology,
        model=model,
        rate_rps=rate_rps,
        mix=mix,
        n_warmup=5,
        n_measure=30,
        seed=12345,
        mean_ttft_ms=mean_ttft_ms,
        p95_ttft_ms=mean_ttft_ms * 1.5,
        mean_itl_ms=mean_itl_ms,
        success_rate=success_rate,
        cache_hit_rate=0.0,
        reconcile_passes=reconcile_passes,
        thermal=ThermalReading(gpu_temp_c=65, gpu_util_pct=80, gpu_mem_used_mb=50000),
        started_at=datetime(2026, 7, 13, 12, 0, 0),
        duration_s=duration_s,
        notes=[],
    )


def _write_cell(path: Path, result: CellResult) -> None:
    path.write_text(result.model_dump_json(indent=2))


def test_aggregate_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no CellResult JSONs"):
        aggregate(tmp_path)


def test_aggregate_skips_non_json_files(tmp_path: Path) -> None:
    cid = "a__b__rate-4__chat"
    _write_cell(tmp_path / f"{cid}.json", _cell(cid))
    (tmp_path / "README.md").write_text("# junk")
    # Partial / corrupt JSON: silently skipped (cell_id check never runs).
    (tmp_path / "partial.json").write_text("{not valid")
    results = aggregate(tmp_path)
    assert len(results) == 1  # only the one valid CellResult
    assert results[0].cell_id == cid


def test_aggregate_returns_sorted_results(tmp_path: Path) -> None:
    # Write out of order; aggregator must return by cell_id.
    _write_cell(tmp_path / "zeta.json", _cell("zeta"))
    _write_cell(tmp_path / "alpha.json", _cell("alpha"))
    _write_cell(tmp_path / "mid.json", _cell("mid"))
    results = aggregate(tmp_path)
    assert [r.cell_id for r in results] == ["alpha", "mid", "zeta"]


def test_aggregate_validates_cell_id_matches_filename(tmp_path: Path) -> None:
    """Filename must equal cell_id — guards against file rename mistakes."""
    _write_cell(tmp_path / "wrong_name.json", _cell("right_id"))
    with pytest.raises(ValueError, match="cell_id mismatch"):
        aggregate(tmp_path)


def test_aggregate_summary_stats(tmp_path: Path) -> None:
    _write_cell(tmp_path / "a.json", _cell("a", mean_ttft_ms=70.0))
    _write_cell(tmp_path / "b.json", _cell("b", mean_ttft_ms=80.0))
    _write_cell(
        tmp_path / "c.json",
        _cell("c", mean_ttft_ms=90.0, reconcile_passes=False),
    )
    results = aggregate(tmp_path)
    summary = SummaryStats.from_results(results)
    assert summary.n_cells == 3
    assert summary.n_unreconciled == 1
    assert summary.n_cells_reconciled == 2
    assert summary.all_reconciled is False
    # Honest mean is over RECONCILED cells only — stub cells have
    # mean_ttft_ms=0 because they never produced real telemetry.
    # (70 + 80) / 2 = 75.0. Averaging with the stub's 0 would give 80.0
    # and silently mask the truth. See fix in SummaryStats.from_results.
    assert summary.mean_ttft_ms == pytest.approx(75.0)


def test_aggregate_summary_excludes_stub_cells_from_means(tmp_path: Path) -> None:
    """Stub cells (reconcile_passes=False) must not dilute latency means.

    Regression test for the silent-averaging bug where stub cells'
    mean_ttft_ms=0 averaged together with real cells' measurements
    produced misleading summary.json numbers.
    """
    # 2 real cells with strong signal
    _write_cell(tmp_path / "real1.json", _cell("real1", mean_ttft_ms=200.0))
    _write_cell(tmp_path / "real2.json", _cell("real2", mean_ttft_ms=300.0))
    # 5 stub cells — would dominate the average if naive
    for i in range(5):
        _write_cell(
            tmp_path / f"stub{i}.json",
            _cell(f"stub{i}", mean_ttft_ms=0.0, reconcile_passes=False),
        )
    results = aggregate(tmp_path)
    summary = SummaryStats.from_results(results)
    # Honest mean is over reconciled only: (200 + 300) / 2 = 250.0
    assert summary.mean_ttft_ms == pytest.approx(250.0)
    assert summary.n_cells == 7
    assert summary.n_cells_reconciled == 2
    assert summary.n_unreconciled == 5


def test_aggregate_summary_with_only_stubs_returns_zero_means(tmp_path: Path) -> None:
    """When ALL cells are stubs (reconcile_passes=False), means are 0.0.

    No reconciled cells means no honest latency aggregate exists.
    Return 0.0 for both means (no real telemetry) rather than crashing
    on ZeroDivisionError.
    """
    for i in range(3):
        _write_cell(
            tmp_path / f"stub{i}.json",
            _cell(f"stub{i}", mean_ttft_ms=0.0, reconcile_passes=False),
        )
    results = aggregate(tmp_path)
    summary = SummaryStats.from_results(results)
    assert summary.n_cells == 3
    assert summary.n_cells_reconciled == 0
    assert summary.n_unreconciled == 3
    assert summary.all_reconciled is False
    assert summary.mean_ttft_ms == 0.0
    assert summary.mean_itl_ms == 0.0


def test_per_topology_breakdown_excludes_stub_cells_from_means(tmp_path: Path) -> None:
    """write_summary per-topology means must also filter to reconciled."""
    _write_cell(
        tmp_path / "a.json",
        _cell("a", topology=Topology.COLOCATED, mean_ttft_ms=100.0),
    )
    _write_cell(
        tmp_path / "b.json",
        _cell("b", topology=Topology.COLOCATED, mean_ttft_ms=200.0, reconcile_passes=False),
    )
    report = CampaignReport(
        n_cells_completed=1,
        n_cells_failed=1,
        total_duration_s=10.0,
        cost_usd=0.01,
        pod_id="local-test",
        started_at=datetime(2026, 7, 14, 12, 0, 0),
        ended_at=datetime(2026, 7, 14, 12, 0, 10),
    )
    path = write_summary(tmp_path, report, cost_per_hour_usd=2.99)
    data = json.loads(path.read_text())
    colocated = data["per_topology"][Topology.COLOCATED.value]
    # Only 1 reconciled cell with 100.0 — mean must reflect that, not
    # average of (100 + 0) / 2 = 50.0.
    assert colocated["n_cells"] == 2
    assert colocated["n_unreconciled"] == 1
    assert colocated["mean_ttft_ms"] == pytest.approx(100.0)


def test_per_topology_breakdown_groups_correctly(tmp_path: Path) -> None:
    _write_cell(tmp_path / "a.json", _cell("a", topology=Topology.COLOCATED))
    _write_cell(tmp_path / "b.json", _cell("b", topology=Topology.DISAGG))
    _write_cell(tmp_path / "c.json", _cell("c", topology=Topology.COLOCATED))
    results = aggregate(tmp_path)
    grouped = per_topology_breakdown(results)
    assert sorted(grouped.keys()) == [Topology.COLOCATED, Topology.DISAGG]
    assert len(grouped[Topology.COLOCATED]) == 2
    assert len(grouped[Topology.DISAGG]) == 1


def test_write_summary_writes_summary_json(tmp_path: Path) -> None:
    _write_cell(tmp_path / "a.json", _cell("a", duration_s=10.0))
    _write_cell(tmp_path / "b.json", _cell("b", duration_s=20.0))
    report = CampaignReport(
        n_cells_completed=2,
        n_cells_failed=0,
        total_duration_s=30.0,
        cost_usd=0.05,
        pod_id="local-test",
        started_at=datetime(2026, 7, 13, 12, 0, 0),
        ended_at=datetime(2026, 7, 13, 12, 0, 30),
    )
    path = write_summary(tmp_path, report, cost_per_hour_usd=1.79)
    assert path.exists()
    data = json.loads(path.read_text())
    assert data["campaign"]["n_cells_completed"] == 2
    assert data["summary"]["n_cells"] == 2
    assert data["cost"]["per_hour_usd"] == 1.79
    assert data["cost"]["n_cells"] == 2


def test_write_summary_includes_per_topology_table(tmp_path: Path) -> None:
    _write_cell(
        tmp_path / "a.json",
        _cell("a", topology=Topology.COLOCATED, mean_ttft_ms=70.0, mean_itl_ms=5.0),
    )
    _write_cell(
        tmp_path / "b.json",
        _cell("b", topology=Topology.DISAGG, mean_ttft_ms=80.0, mean_itl_ms=6.0),
    )
    report = CampaignReport(
        n_cells_completed=2,
        n_cells_failed=0,
        total_duration_s=100.0,
        cost_usd=0.05,
        pod_id="x",
        started_at=datetime(2026, 7, 13, 12, 0, 0),
        ended_at=datetime(2026, 7, 13, 12, 1, 40),
    )
    path = write_summary(tmp_path, report, cost_per_hour_usd=1.79)
    data = json.loads(path.read_text())
    by_topo = data["per_topology"]
    assert Topology.COLOCATED.value in by_topo
    assert Topology.DISAGG.value in by_topo
    assert by_topo[Topology.COLOCATED.value]["n_cells"] == 1
    assert by_topo[Topology.COLOCATED.value]["mean_ttft_ms"] == 70.0


def test_aggregate_handles_216_cell_count_simulated(tmp_path: Path) -> None:
    """Sanity check that the aggregator handles the full 216-cell sweep size."""
    for i in range(216):
        cid = f"topo__{i:03d}__rate-4__chat"
        _write_cell(tmp_path / f"{cid}.json", _cell(cid, duration_s=10.0 + i * 0.01))
    results = aggregate(tmp_path)
    assert len(results) == 216
    summary = SummaryStats.from_results(results)
    assert summary.n_cells == 216
    assert summary.all_reconciled is True


def test_cost_basis_keeps_cell_allocation_separate_from_invoice(tmp_path: Path) -> None:
    _write_cell(tmp_path / "a.json", _cell("a", topology=Topology.COLOCATED, duration_s=3600.0))
    _write_cell(tmp_path / "b.json", _cell("b", topology=Topology.DISAGG, duration_s=3600.0))
    (tmp_path / "corrupt.json").write_text("{")
    report = CampaignReport(
        n_cells_completed=1,
        n_cells_failed=0,
        total_duration_s=3600,
        cost_usd=2.99,
        pod_id="fixture",
        completed_cell_ids=["b"],
        pass_id="fixture-pass",
        started_at=datetime(2026, 7, 13, 12),
        ended_at=datetime(2026, 7, 13, 13),
    )
    expected = {"a", "b", "missing", "corrupt"}
    out = write_summary(tmp_path, report, 2.99, expected_cell_ids=expected)
    result = json.loads(out.read_text())
    assert result["campaign_scope"]["cell_ids"] == ["b"]
    assert result["study_scope"]["valid_cell_ids"] == ["a", "b"]
    assert result["study_scope"]["corrupt_files"] == ["corrupt.json"]
    assert result["study_scope"]["selected_grid_missing_cell_ids"] == ["missing"]
    assert result["cost"]["total_usd"] is None
    active = {Topology.COLOCATED: 1, Topology.DISAGG: 2}
    report.completed_cell_ids = ["a", "b", "prior", "out-of-grid", "other-rate"]
    for unit, rate, allocation in [
        ("resource_hour", 5.98, 11.96),
        ("active_device_hour", 2.99, 8.97),
    ]:
        basis = CellCostBasis(
            rate_unit=unit, allocated_devices=2, active_devices_by_topology=active
        )
        provenance = CellCostAllocation(pass_id="fixture-pass", rate_usd=rate, basis=basis)
        for cell_id, topology, cost in [
            ("a", Topology.COLOCATED, provenance),
            ("b", Topology.DISAGG, provenance),
            ("prior", Topology.DISAGG, provenance.model_copy(update={"pass_id": "other-pass"})),
            ("out-of-grid", Topology.DISAGG, provenance),
            ("other-rate", Topology.DISAGG, provenance.model_copy(update={"rate_usd": 50.0})),
        ]:
            cell = _cell(cell_id, topology=topology, duration_s=3600.0)
            cell.cost_allocation = cost
            _write_cell(tmp_path / f"{cell_id}.json", cell)
        result = json.loads(
            write_summary(
                tmp_path,
                report,
                rate,
                cost_basis=basis,
                expected_cell_ids=expected | {"prior", "other-rate"},
            ).read_text()
        )
        assert result["cost"]["total_usd"] == pytest.approx(allocation)
        assert result["cost"]["priced_cell_ids"] == ["a", "b"]
        assert result["cost"]["billed_cost_usd"] is None
    assert (
        json.loads(write_summary(tmp_path, report, None, cost_basis=basis).read_text())["cost"][
            "total_usd"
        ]
        is None
    )
