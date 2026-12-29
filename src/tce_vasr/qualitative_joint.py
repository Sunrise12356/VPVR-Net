"""Joint segmentation plots for axial and coronal CT planes."""

from __future__ import annotations
import csv
import numpy as np
from .qualitative_comparison import COLORS, NAMES, digest
from .qualitative_multislice import overview_box
from .qualitative_review import binary_metrics, crop, init_plot

PLANES = {"axial": (2, (0, 1), "A", "P"), "coronal": (1, (0, 2), "S", "I")}
GROUPS = {
    "cnn": ("unet3d", "segresnet", "nnunetv2", "vasr_vsp"),
    "transformer_modern": ("unetr", "baseline", "mednext_s", "vasr_vsp"),
}


def plane_slice(array, axis, index):
    return np.take(array, index, axis=axis + array.ndim - 3).copy()


def detail_box(tumor, spacing):
    points = np.argwhere(tumor)
    if not len(points):
        raise ValueError("A GT-defined detail region requires a GT-positive tumor plane.")
    lo, hi = (points.min(0), points.max(0) + 1)
    spacing = np.asarray(spacing)
    side = max(80.0, float(max((hi - lo) * spacing)) + 30.0)
    size = np.ceil(side / spacing).astype(int)
    start = np.floor((lo + hi - size) / 2).astype(int)
    return (int(start[0]), int(start[0] + size[0]), int(start[1]), int(start[1] + size[1]))


def draw_joint(ax, record, mask, box):
    from matplotlib.colors import to_rgb

    image = crop(record["image"], box).T
    spacing = record["spacing"]
    extent = (
        -0.5 * spacing[0],
        (image.shape[1] - 0.5) * spacing[0],
        -0.5 * spacing[1],
        (image.shape[0] - 0.5) * spacing[1],
    )
    ax.imshow(
        image,
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="nearest",
        origin="lower",
        extent=extent,
        aspect="equal",
    )
    if mask is not None:
        for c, alpha, lw in ((0, 0.06, 0.45), (1, 0.4, 0.65), (2, 0.24, 0.75)):
            m = crop(mask[c], box).T
            rgba = np.zeros((*m.shape, 4))
            rgba[..., :3] = to_rgb(COLORS[c])
            rgba[..., 3] = alpha * m
            ax.imshow(rgba, origin="lower", interpolation="nearest", extent=extent, aspect="equal")
            if m.any() and (not m.all()):
                ax.contour(
                    m.astype(float),
                    levels=[0.5],
                    colors=[COLORS[c]],
                    linewidths=lw,
                    origin="lower",
                    extent=extent,
                )
    width, height = ((box[1] - box[0]) * spacing[0], (box[3] - box[2]) * spacing[1])
    length = 20.0 if width >= 160 else 10.0
    x, y = (width * 0.07, height * 0.07)
    ax.plot([x, x + length], [y, y], color="white", lw=1.3)
    ax.text(
        x,
        y + height * 0.035,
        f"{length:g} mm",
        color="white",
        fontsize=5.8,
        bbox={"facecolor": "black", "alpha": 0.55, "edgecolor": "none", "pad": 0.2},
    )
    for x, y, label in (
        (0.025, 0.5, "L"),
        (0.975, 0.5, "R"),
        (0.5, 0.975, record["up"]),
        (0.5, 0.025, record["down"]),
    ):
        ax.text(
            x,
            y,
            label,
            transform=ax.transAxes,
            color="white",
            fontsize=5.5,
            ha="center",
            va="center",
            bbox={"facecolor": "black", "alpha": 0.45, "edgecolor": "none", "pad": 0.1},
        )
    ax.set_xticks([])
    ax.set_yticks([])


def render(out, stem, records, methods, fov, zoom, score_space="volume", show_notes=True):
    if score_space not in ("volume", "plane"):
        raise ValueError("Expected volume or plane score space.")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    plt = init_plot()
    tile, gap, left = (29.0, 1.6, 7.0)
    cols = len(methods) + 2
    width = left + cols * tile + (cols - 1) * gap + 1.0
    height = 18.0 + 46.0 * len(records) + 12.0
    fig = plt.figure(figsize=(width / 25.4, height / 25.4), facecolor="white")
    titles = ["CT overview" if zoom else "CT", "Ground truth"] + [m["label"] for m in methods]
    for col, title in enumerate(titles):
        fig.text(
            (left + col * (tile + gap) + tile / 2) / width,
            1 - 5.5 / height,
            title,
            fontsize=7.2,
            ha="center",
            va="center",
            fontweight="bold" if title == "VPVR-Net" else "normal",
        )
    fig.legend(
        handles=[
            Line2D([0], [0], color=color, lw=1.5, label=name.title())
            for color, name in zip(COLORS, NAMES)
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1 - 9 / height),
        ncol=3,
        frameon=False,
        fontsize=6.3,
        handlelength=1.5,
        columnspacing=2.0,
    )
    for row, record in enumerate(records):
        top = 18.0 + row * 46.0
        axis = "z" if record["plane"] == "axial" else "y"
        fig.text(
            left / width,
            1 - top / height,
            f"{chr(65 + row)}   {record['case_id']} | {record['plane'].title()} | {axis}={record['index']}",
            fontsize=7.4,
            fontweight="bold",
            va="top",
        )
        full = overview_box(record["image"].shape, record["spacing"], fov)
        roi = record["roi"]
        masks = [None, record["truth"]] + [record["prediction"][m["variant"]] for m in methods]
        for col, mask in enumerate(masks):
            x = left + col * (tile + gap)
            ax = fig.add_axes(
                [x / width, 1 - (top + 4 + tile) / height, tile / width, tile / height]
            )
            box = roi if zoom and col else full
            draw_joint(ax, record, mask, box)
            if zoom and col == 0:
                ax.add_patch(
                    Rectangle(
                        (
                            (roi[0] - full[0] - 0.5) * record["spacing"][0],
                            (roi[2] - full[2] - 0.5) * record["spacing"][1],
                        ),
                        (roi[1] - roi[0]) * record["spacing"][0],
                        (roi[3] - roi[2]) * record["spacing"][1],
                        fill=False,
                        edgecolor="#E3AF33",
                        lw=0.65,
                    )
                )
            if col >= 2:
                variant = methods[col - 2]["variant"]
                scores = (
                    record["volume_dice"][variant]
                    if score_space == "volume"
                    else [
                        binary_metrics(record["prediction"][variant][c], record["truth"][c])["dice"]
                        for c in range(3)
                    ]
                )
                fig.text(
                    (x + tile / 2) / width,
                    1 - (top + 35) / height,
                    ("3D Dice" if score_space == "volume" else "Slice 2D Dice")
                    + " L / V / T\n"
                    + " / ".join((f"{s:.3f}" for s in scores)),
                    fontsize=6.0,
                    ha="center",
                    va="top",
                    linespacing=1.15,
                )
        missing = [NAMES[c] for c, n in enumerate(record["gt_counts"]) if n == 0]
        if missing:
            fig.text(
                (left + tile / 2) / width,
                1 - (top + 35) / height,
                "GT: no " + ", ".join(missing) + "\nin this plane",
                ha="center",
                va="top",
                fontsize=6.0,
                linespacing=1.15,
            )
    if show_notes:
        score_note = (
            "3D Dice: complete case, not slice or magnified region."
            if score_space == "volume"
            else "2D Dice: complete displayed plane, not the magnified region."
        )
        fig.text(
            left / width,
            8 / height,
            score_note + " Raw predictions; overlapping labels retained.",
            fontsize=6.1,
        )
        fig.text(
            left / width,
            4.5 / height,
            (
                "Matched CT planes and GT-defined regions across all methods."
                if zoom
                else "Full acquired plane within a common padded field of view. Repeated case IDs are not independent patients."
            ),
            fontsize=6.1,
        )
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = [(t, t.get_window_extent(renderer)) for t in fig.texts if t.get_text()]
    for i, (t, bounds) in enumerate(labels):
        if not fig.bbox.contains(bounds.x0, bounds.y0) or not fig.bbox.contains(
            bounds.x1, bounds.y1
        ):
            raise ValueError("Clipped label: " + t.get_text())
        if any((bounds.overlaps(other) for _, other in labels[i + 1 :])):
            raise ValueError("Overlapping labels: " + t.get_text())
    outputs = {}
    export_options = {}
    if not show_notes:
        from matplotlib.transforms import Bbox

        export_options["bbox_inches"] = Bbox.from_bounds(
            0, 10.0 / 25.4, width / 25.4, (height - 10.0) / 25.4
        )
    for ext in ("svg", "pdf", "png"):
        path = out / f"{stem}.{ext}"
        fig.savefig(path, dpi=600, facecolor="white", **export_options)
        outputs[path.name] = digest(path)
    plt.close(fig)
    return {
        "files": outputs,
        "size_mm": [width, height if show_notes else height - 10.0],
        "tile_mm": tile,
    }


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
