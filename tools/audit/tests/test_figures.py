"""Rendering is optional, and different experimental scenes must never share a plot."""
from importlib.util import find_spec
import os
import sys

import pytest

from tools.audit.figures import render
from tools.audit.theory import grid


@pytest.mark.skipif(find_spec("matplotlib") is None, reason="optional matplotlib")
def test_theory_only_and_separate_scenes(tmp_path):
    previous = os.environ.get("MPLCONFIGDIR")
    theory, _ = grid({"cuts": ["E1", "E2"], "clients": [4, 64]})
    render(tmp_path, theory, [], [])
    folder = tmp_path / "figures"
    assert {p.name for p in folder.glob("*.pdf")} == {"theory_E1.pdf", "theory_E2.pdf"}

    scene = dict(scope="method", method="fedit", dataset="office_home", clients=4,
                 training_dtype="fp16", condition="clean")
    budgets = [dict(scene, scene_id=s, budget_kib_per_sample=16, test_accuracy=0.75) for s in ("a", "b")]
    # An all-unreached scenario remains visible as an empty measurement.
    render(tmp_path, [], budgets, [dict(scene, scene_id="a", target=0.6, consecutive=3)])
    assert len(list(folder.glob("budgets_*.png"))) == 2
    assert len(list(folder.glob("targets_*.png"))) == 1
    for path in folder.glob("*.png"):
        assert path.read_bytes().startswith(b"\x89PNG")
        assert path.with_suffix(".pdf").read_bytes().startswith(b"%PDF")
    assert os.environ.get("MPLCONFIGDIR") == previous and not list(tmp_path.glob(".mpl-*"))


def test_missing_optional_dependency(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ImportError, match="without --figures"):
        render(tmp_path, grid({})[0], [], [])
