"""End-to-end smoke test: full pipeline (YAML -> MatrixSpec -> BenchMatrix
-> JSON -> summary) using MockVllmServer.

Proves the entire 216-cell pipeline is wired correctly before burning
GPU on the pilot.  No GPU, no real network — all in-process via httpx
ASGI transport.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from bench.cell_runner import NvidiaSmiThermalSource
from bench.matrix_aggregator import aggregate, write_summary
from bench.mock_vllm import MockVllmServer
from bench.runpod_matrix import BenchMatrix
from bench.schema.matrix_config import load_matrix_config
from loadgen.client import VllmHttpClient
from loadgen.replay import ReplayRunner
from scripts import run_matrix


def _build_mock_factory(mock: MockVllmServer) -> Callable[[], VllmHttpClient]:
    """ClientFactory that mints a VllmHttpClient targeting the mock app."""

    def factory() -> VllmHttpClient:
        return VllmHttpClient(
            base_url="http://mock-bench",
            model="mock-model",
            max_concurrent=8,
            transport=httpx.ASGITransport(app=mock.app),
        )

    return factory


def _build_replay_factory() -> Callable[[VllmHttpClient], ReplayRunner]:
    def factory(client: VllmHttpClient) -> ReplayRunner:
        return ReplayRunner(client)

    return factory


@pytest.fixture
def pilot_yaml(tmp_path: Path) -> Path:
    path = tmp_path / "matrix.yaml"
    path.write_text(
        """\
topologies: [colocated]
models: [qwen2.5-7b]
rates_rps: [2, 4]
mixes: [chat]
n_warmup: 1
n_measure: 3
cost_per_hour_usd: 1.79
output_dir: {out}
pod_id: smoke-test
""".format(out=str(tmp_path / "results"))
    )
    return path


def test_full_pipeline_produces_per_cell_jsons_and_summary(
    tmp_path: Path, pilot_yaml: Path
) -> None:
    cfg = load_matrix_config(pilot_yaml)
    cells_dir = cfg.output_dir
    mock = MockVllmServer()

    matrix = BenchMatrix(
        cells_dir=cells_dir,
        cost_per_hour_usd=cfg.cost_per_hour_usd,
        pod_id=cfg.pod_id,
        client_factory=_build_mock_factory(mock),
        replay_factory=_build_replay_factory(),
        thermal=NvidiaSmiThermalSource(),
        matrix_spec=cfg.to_matrix_spec(),
    )
    report = matrix.run_all()

    # 2 cells from the pilot yaml
    assert report.n_cells_completed == 2
    assert report.n_cells_failed == 0

    json_files = sorted(cells_dir.glob("*.json"))
    assert len(json_files) == 2

    # Validate every JSON round-trips through the aggregator
    results = aggregate(cells_dir)
    assert len(results) == 2
    cell_ids = {r.cell_id for r in results}
    assert cell_ids == {
        "colocated__qwen2.5-7b__rate-2__chat",
        "colocated__qwen2.5-7b__rate-4__chat",
    }

    # write_summary() consumes the same JSONs
    summary_path = write_summary(cells_dir, report, cfg.cost_per_hour_usd)
    assert summary_path.exists()
    summary = json.loads(summary_path.read_text())
    assert summary["campaign"]["pod_id"] == "smoke-test"
    assert summary["campaign"]["n_cells_completed"] == 2
    assert summary["summary"]["n_cells"] == 2
    assert "colocated" in summary["per_topology"]
    assert summary["cost"]["per_hour_usd"] == 1.79


def test_resume_skips_already_completed_cells(
    tmp_path: Path, pilot_yaml: Path
) -> None:
    cfg = load_matrix_config(pilot_yaml)
    cells_dir = cfg.output_dir
    mock = MockVllmServer()

    # First run — completes both cells
    matrix1 = BenchMatrix(
        cells_dir=cells_dir,
        cost_per_hour_usd=cfg.cost_per_hour_usd,
        pod_id=cfg.pod_id,
        client_factory=_build_mock_factory(mock),
        replay_factory=_build_replay_factory(),
        thermal=NvidiaSmiThermalSource(),
        matrix_spec=cfg.to_matrix_spec(),
    )
    matrix1.run_all()
    assert len(list(cells_dir.glob("*.json"))) == 2

    # Second run — should skip both (already done)
    matrix2 = BenchMatrix(
        cells_dir=cells_dir,
        cost_per_hour_usd=cfg.cost_per_hour_usd,
        pod_id=cfg.pod_id,
        client_factory=_build_mock_factory(mock),
        replay_factory=_build_replay_factory(),
        thermal=NvidiaSmiThermalSource(),
        matrix_spec=cfg.to_matrix_spec(),
    )
    report = matrix2.run_pending()
    assert report.n_cells_completed == 0
    assert report.n_cells_failed == 0
    assert len(list(cells_dir.glob("*.json"))) == 2  # unchanged


def test_cli_prices_only_cells_freshly_executed_with_configured_basis(
    pilot_yaml: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mock_factory = _build_mock_factory(MockVllmServer())
    monkeypatch.setattr(run_matrix, "_build_client_factory", lambda *_: mock_factory)
    monkeypatch.setenv("RUNPOD_VLLM_BASE_URL", "http://mock-bench")
    cfg = load_matrix_config(pilot_yaml)
    argv = ["--config", str(pilot_yaml), "--approve-cost"]
    assert run_matrix.main(argv) == 0
    legacy, to_rerun = sorted(cfg.output_dir.glob("colocated*.json"))
    assert "cost_allocation" not in json.loads(legacy.read_text())
    to_rerun.unlink()
    with pilot_yaml.open("a") as config:
        config.write(
            "cost_basis:\n  rate_unit: active_device_hour\n  allocated_devices: 2\n"
            "  active_devices_by_topology: {colocated: 1}\n"
        )
    assert run_matrix.main(argv) == 0
    summary = json.loads((cfg.output_dir / "summary.json").read_text())
    row = json.loads(to_rerun.read_text())
    assert summary["summary"]["n_cells"] == 2
    assert summary["cost"]["priced_cell_ids"] == [to_rerun.stem]
    assert summary["cost"]["total_usd"] == pytest.approx(row["duration_s"] * 1.79 / 3600)
    assert row["cost_allocation"]["pass_id"] == summary["campaign"]["pass_id"]
    assert summary["cost"]["billed_cost_usd"] is None
    assert "cost_allocation" not in json.loads(legacy.read_text())
