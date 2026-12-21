"""Offline structural integrity checks for committed EDA and error-analysis notebooks."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOKS = [
    REPO_ROOT / "notebooks" / "01_dataset_eda.ipynb",
    REPO_ROOT / "notebooks" / "02_model_error_analysis.ipynb",
]


@pytest.mark.parametrize("nb_path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_executed_cleanly_and_portable(nb_path: Path) -> None:
    """Ensure every committed notebook is valid v4 JSON, executed, error-free, and portable."""
    assert nb_path.exists(), f"Missing expected notebook: {nb_path}"
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    assert data.get("nbformat") == 4

    code_cells = [c for c in data.get("cells", []) if c.get("cell_type") == "code"]
    assert len(code_cells) >= 4

    total_plots = 0
    for idx, cell in enumerate(code_cells):
        # 1. Every code cell must be pre-executed so GitHub renders live results
        assert cell.get("execution_count") is not None, f"{nb_path.name} cell {idx} not executed"
        src = "".join(cell.get("source", []))
        # 2. Reject hardcoded machine-specific paths so anyone cloning can Run All
        assert "/Users/" not in src, f"Hardcoded local path in {nb_path.name} cell {idx}"
        assert "C:\\\\" not in src, f"Hardcoded Windows path in {nb_path.name} cell {idx}"

        for out in cell.get("outputs", []):
            # 3. Fail immediately on any saved Python traceback in cell outputs
            assert out.get("output_type") != "error", (
                f"Execution error in {nb_path.name} cell {idx}: "
                f"{out.get('ename')}: {out.get('evalue')}"
            )
            if "image/png" in out.get("data", {}):
                total_plots += 1
            for text_line in out.get("text", []):
                assert "/Users/" not in text_line, (
                    f"Hardcoded local path leaked in output of {nb_path.name} cell {idx}"
                )

    # 4. Verify rendered visual plots actually exist in the saved notebook
    assert total_plots >= 3, f"Expected rendered plots in {nb_path.name}, found {total_plots}"
