"""Optional, offline figures with one annotated cell per reported observation."""
from __future__ import annotations

from collections import defaultdict
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .schema import digest


_NAMES = {
    "fedavg": "FedAvg", "fedit": "FedIT", "ffa_lora": "FFA-LoRA",
    "splitfed": "SplitFed", "randtopk": "RandTopk", "splitlora": "SplitLoRA",
    "local_loss": "Local loss", "f": "Frozen features", "r": "Encoded images",
}


def _matrix(path, title, subtitle, note, columns, cells, *, accuracy=False):
    """Use a fixed accuracy scale and a log traffic scale, with the numbers printed on each cell."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
    from matplotlib.figure import Figure

    values = np.array(list(cells.values()), dtype=float)
    rows, cols = values.shape
    width, height = max(7.2, 2.05 + cols * 0.78), 1.76 + rows * 0.42
    fig = Figure(figsize=(width, height), facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([1.72 / width, 0.45 / height, 1 - 1.90 / width, 1 - 1.76 / height])
    ink = "#153344"
    fig.text(0.18 / width, 1 - 0.32 / height, title, color=ink, size=15, weight="bold")
    fig.text(0.18 / width, 1 - 0.62 / height, subtitle, size=9, color="#415b6a")
    fig.text(0.18 / width, 0.15 / height, note, size=8, color="#415b6a")

    palette = ["#e7f7ed", "#80d0ad", "#167764", "#093d42"] if accuracy else [
        "#ecf3fa", "#99c8e4", "#2776a8", "#122e5c"]
    colors = LinearSegmentedColormap.from_list("audit", palette)
    colors.set_bad("#eceff1")
    observed = values[np.isfinite(values)]
    if accuracy:
        norm = Normalize(0, 1)
    elif len(observed) and 0 < observed.min() < observed.max():
        norm = LogNorm(observed.min(), observed.max())
    else:
        norm = Normalize(0, max(1, observed.max() * 2) if len(observed) else 1)
    ax.pcolormesh(values, norm=norm, cmap=colors, edgecolors="white", linewidth=1.6)
    ax.invert_yaxis()
    ax.set_xticks(np.arange(cols) + 0.5, labels=columns)
    ax.set_yticks(np.arange(rows) + 0.5, labels=list(cells))
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=7, colors=ink, labelsize=9)
    ax.set_frame_on(False)
    for (y, x), value in np.ndenumerate(values):
        label, color = "—", "#687884"
        if np.isfinite(value):
            if accuracy:
                label = f"{100 * value:.1f}"
            else:
                label = f"{value:,.2f}" if 0.01 <= value < 1000 else f"{value:.3g}"
            color = "white" if norm(value) > 0.56 else ink
        ax.text(x + 0.5, y + 0.5, label, ha="center", va="center", size=9, color=color)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=180, bbox_inches="tight")
    fig.clear()


def _theory(folder, rows):
    for cut in sorted({r["cut"] for r in rows if r["unit"] == "round" and r["cut"]}):
        selected = [r for r in rows if r["unit"] == "round" and r["cut"] in (None, cut)]
        counts = sorted({r["clients"] for r in selected})
        cells = {}
        for row in selected:
            name = _NAMES[row["method"]]
            if row["ratio"] is not None:
                name += f' {100 * row["ratio"]:g}%'
            cells.setdefault(name, [None] * len(counts))[counts.index(row["clients"])] = row["kib_per_sample"]
        first = selected[0]
        _matrix(folder / f"theory_{cut}", "Predicted traffic per communication round",
                f'MobileNetV2   /   Cut {cut}   /   {first["n_train"]:,} training images   /   FP16   /   KiB per image',
                "Both directions, all clients. Darker cells indicate more traffic on a log scale. One-time uploads excluded.",
                [f"K = {k}" for k in counts], cells)


def _observed(folder, rows, *, accuracy):
    groups = defaultdict(list)
    for row in rows:
        if row["scope"] == "method":
            key = tuple(row[k] for k in ("scene_id", "dataset", "condition", "clients", "training_dtype"))
            groups[key].append(row)
    for key, records in groups.items():
        scene_id, dataset, condition, clients, dtype = key
        name = "Office-Home" if dataset == "office_home" else dataset.replace("_", " ").title()
        condition = condition.replace(":", " level ").capitalize()
        subtitle = f"{name}   /   {condition}   /   K = {clients}   /   {dtype.upper()}"
        if accuracy:
            kind, column, value = "budgets", "budget_kib_per_sample", "test_accuracy"
            title = "Test accuracy (%) by communication budget"
            subtitle += "   /   Budget in KiB per image"
            note = "Selected on validation accuracy. Every seed must fit the budget. A dash means no eligible checkpoint."
        else:
            kind, column, value = "targets", "target", "kib_per_sample"
            title = "Training traffic to reach validation accuracy"
            subtitle += "   /   KiB per image"
            count = records[0]["consecutive"]
            window = "one checkpoint" if count == 1 else f"{count} consecutive checkpoints"
            note = f"Mean validation accuracy must reach the target at {window}. A dash means no confirmed hit."
        levels = sorted({r[column] for r in records})
        columns = [f"{v:g}" if accuracy else f"{100 * v:g}%" for v in levels]
        methods = {r["method"] for r in records}
        cells = {name: [None] * len(levels) for m, name in _NAMES.items() if m in methods}
        for row in records:
            cells[_NAMES[row["method"]]][levels.index(row[column])] = row.get(value)
        tag = scene_id if scene_id.isalnum() and len(scene_id) == 16 else digest(key)[:16]
        _matrix(folder / f"{kind}_k{clients}_{tag}", title, subtitle, note, columns, cells,
                accuracy=accuracy)


def render(output: Path, theory: list[dict], budgets: list[dict], targets: list[dict]) -> None:
    """Render PNG and vector PDF using Agg, without importing pyplot or changing the global backend."""
    if not (theory or budgets or targets):
        return
    with TemporaryDirectory(dir=output, prefix=".mpl-") as cache:
        previous = os.environ.get("MPLCONFIGDIR")
        os.environ["MPLCONFIGDIR"] = cache
        try:
            import matplotlib

            folder = output / "figures"
            folder.mkdir(exist_ok=True)
            with matplotlib.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "text.usetex": False}):
                _theory(folder, theory)
                _observed(folder, budgets, accuracy=True)
                _observed(folder, targets, accuracy=False)
        except ImportError as exc:
            raise ImportError("Install matplotlib to render audit figures, or run without --figures.") from exc
        finally:
            if previous is None:
                os.environ.pop("MPLCONFIGDIR", None)
            else:
                os.environ["MPLCONFIGDIR"] = previous
