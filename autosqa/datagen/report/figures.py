"""Figures of the dataset report, drawn from the statistics dictionary (matplotlib, an optional extra).

Every figure is drawn from :func:`autosqa.datagen.report.stats.compute_stats`'s
output alone, so it can be redrawn from ``dataset_stats.json`` without the run::

    from autosqa.datagen.report.figures import write_figures
    write_figures(json.load(open("runs/x/reports/dataset_stats.json")), Path("figs"))

``pip install 'autosqa[report]'`` installs matplotlib. Without it
:func:`write_figures` raises :class:`FiguresUnavailable`; ``autosqa datagen
report`` then writes the tables and says that the figures were skipped.

=====================================  ================================================================
file                                   what it shows
=====================================  ================================================================
``01_composition.png``                 clips and hours per language; the cell mix per language
``02_<categorical>.png``               each categorical dimension (e.g. gender) per corpus and language
``03_duration.png``                    clip-duration histogram
``04_scalars.png``                     one histogram per scalar dimension, with its mean per cell
``05_<event>_labels.png``              each event dimension: most frequent labels; events per language
``06_<event>_snr.png``                 the SNR histogram of an event dimension that carries ``snr``
``07_cooccurrence.png``                clips holding events of two event dimensions, by group (heatmap)
``08_correlations.png``                correlation of the scalar dimensions (heatmap)
``09_<text>_words.png``                word count of the text dimension
``10_speakers.png``                    speakers per corpus and the Lorenz curves of clips over speakers
=====================================  ================================================================
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = ["FiguresUnavailable", "write_figures"]

DPI = 150


class FiguresUnavailable(RuntimeError):
    """matplotlib is not installed."""


def _pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise FiguresUnavailable("matplotlib is not installed (pip install 'autosqa[report]')") from exc
    return plt


def _hist(ax, hist: Mapping[str, list[float]] | None, title: str, xlabel: str) -> None:
    if not hist:
        ax.set_title(f"{title} (no data)")
        return
    edges, counts = hist["edges"], hist["counts"]
    ax.bar(edges[:-1], counts, width=[b - a for a, b in zip(edges[:-1], edges[1:], strict=True)], align="edge", edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("count")
    ax.grid(alpha=0.3, axis="y")


def write_figures(stats: Mapping[str, Any], out_dir: Path) -> list[Path]:
    """Write the figures listed in the module docstring into ``out_dir``; returns their paths."""
    plt = _pyplot()
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    def save(fig, name: str) -> None:
        path = out_dir / name
        fig.tight_layout()
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        written.append(path)

    by_lang = stats["by"]["language"]
    langs = list(by_lang)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].bar(langs, [by_lang[k]["clips"] for k in langs])
    axes[0].set_title("Clips per language")
    axes[1].bar(langs, [by_lang[k]["hours"] for k in langs])
    axes[1].set_title("Hours per language")
    cells = stats["cross"]["language_cell"]
    names = sorted({c for row in cells.values() for c in row})
    bottom = [0.0] * len(langs)
    for cell in names:
        shares = [cells[k].get(cell, 0) / max(1, sum(cells[k].values())) for k in langs]
        axes[2].bar(langs, shares, bottom=bottom, label=cell)
        bottom = [b + s for b, s in zip(bottom, shares, strict=True)]
    axes[2].set_title("Cell mix per language")
    axes[2].legend(fontsize=8)
    save(fig, "01_composition.png")

    for name, dim in stats["dimensions"].items():
        if dim["kind"] != "categorical":
            continue
        values = list(dim["counts"])
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        for ax, key in zip(axes, ("by_corpus", "by_language"), strict=True):
            groups = list(dim[key])
            bottom = [0.0] * len(groups)
            for value in values:
                shares = [dim[key][g].get(value, 0) / max(1, sum(dim[key][g].values())) for g in groups]
                ax.bar(groups, shares, bottom=bottom, label=value)
                bottom = [b + s for b, s in zip(bottom, shares, strict=True)]
            ax.axhline(0.5, color="k", linestyle="--", linewidth=0.8)
            ax.set_title(f"{name}: share per {key.split('_', 1)[1]}")
            ax.legend(fontsize=8)
        save(fig, f"02_{name}.png")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    _hist(ax, stats["totals"]["duration_histogram"], "Clip duration", "seconds")
    save(fig, "03_duration.png")

    scalars = [(n, d) for n, d in stats["dimensions"].items() if d["kind"] == "scalar"]
    if scalars:
        cols = min(4, len(scalars))
        rows = (len(scalars) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.6 * rows), squeeze=False)
        for ax, (name, dim) in zip(axes.flat, scalars, strict=False):
            means = ", ".join(f"{c}: {m:.2f}" for c, m in dim["mean_by_cell"].items())
            _hist(ax, dim["histogram"], f"{name}\n{means}", "value")
            ax.title.set_fontsize(8)
        for ax in list(axes.flat)[len(scalars) :]:
            ax.axis("off")
        save(fig, "04_scalars.png")

    for name, dim in stats["dimensions"].items():
        if dim["kind"] != "event":
            continue
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        labels = [label for label, _ in dim["labels_top"]][::-1]
        axes[0].barh(labels, [n for _, n in dim["labels_top"]][::-1])
        tail = dim["labels_tail"]
        axes[0].set_title(f"{name}: top labels ({tail['labels']} more labels hold {tail['events']} events)")
        axes[0].tick_params(axis="y", labelsize=7)
        groups = sorted({g for row in dim["by_language"].values() for g in row})
        langs = list(dim["by_language"])
        bottom = [0.0] * len(langs)
        for group in groups:
            shares = [dim["by_language"][k].get(group, 0) / max(1, sum(dim["by_language"][k].values())) for k in langs]
            axes[1].bar(langs, shares, bottom=bottom, label=group)
            bottom = [b + s for b, s in zip(bottom, shares, strict=True)]
        axes[1].set_title(f"{name}: {dim['group_field']} per language")
        axes[1].legend(fontsize=6, ncol=2)
        save(fig, f"05_{name}_labels.png")
        if dim.get("snr_histogram"):
            fig, ax = plt.subplots(figsize=(8, 4.5))
            _hist(ax, dim["snr_histogram"], f"{name}: SNR", "dB")
            save(fig, f"06_{name}_snr.png")

    for co in stats["event_cooccurrence"][:1]:
        rows_ = list(co["table"])
        cols_ = sorted({c for row in co["table"].values() for c in row})
        if rows_ and cols_:
            fig, ax = plt.subplots(figsize=(1.0 + 0.8 * len(cols_), 1.0 + 0.45 * len(rows_)))
            grid = [[co["table"][r].get(c, 0) for c in cols_] for r in rows_]
            im = ax.imshow(grid, aspect="auto", cmap="Blues")
            ax.set_xticks(range(len(cols_)), cols_, rotation=40, ha="right", fontsize=7)
            ax.set_yticks(range(len(rows_)), rows_, fontsize=7)
            ax.set_title(f"Clips with both: {co['rows']} ({co['row_field']}) x {co['cols']} ({co['col_field']})")
            fig.colorbar(im, ax=ax)
            save(fig, "07_cooccurrence.png")

    corr = stats["correlations"]
    if corr["matrix"]:
        names = corr["dimensions"]
        fig, ax = plt.subplots(figsize=(1.5 + 0.8 * len(names), 1.0 + 0.7 * len(names)))
        matrix = [[float("nan") if x is None else x for x in row] for row in corr["matrix"]]
        im = ax.imshow(matrix, vmin=-1, vmax=1, cmap="RdBu_r")
        ax.set_xticks(range(len(names)), names, rotation=40, ha="right")
        ax.set_yticks(range(len(names)), names)
        for i, row in enumerate(matrix):
            for j, x in enumerate(row):
                ax.text(j, i, f"{x:.2f}", ha="center", va="center", fontsize=7)
        fig.colorbar(im, ax=ax)
        ax.set_title("Pearson correlation of the scalar dimensions")
        save(fig, "08_correlations.png")

    for name, dim in stats["dimensions"].items():
        if dim["kind"] == "text":
            fig, ax = plt.subplots(figsize=(8, 4.5))
            _hist(ax, dim["words_histogram"], f"{name}: words", "words")
            save(fig, f"09_{name}_words.png")

    if stats["speakers"]:
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        corpora = list(stats["speakers"])
        axes[0].bar(corpora, [stats["speakers"][c]["speakers"] for c in corpora])
        axes[0].set_title("Speakers per corpus")
        axes[1].plot([0, 1], [0, 1], "k--", linewidth=1, label="equal")
        for corpus in corpora:
            s = stats["speakers"][corpus]
            xs, ys = zip(*s["lorenz"], strict=True)
            axes[1].plot(xs, ys, label=f"{corpus} (Gini {s['gini']:.2f})")
        axes[1].set_title("Clips over speakers (Lorenz curves)")
        axes[1].set_xlabel("share of speakers (fewest clips first)")
        axes[1].set_ylabel("share of clips")
        axes[1].legend(fontsize=8)
        save(fig, "10_speakers.png")
    return written
