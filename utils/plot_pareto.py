import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D

# Exact logged results from docs/experiments.md (AI4Mars test_min3, 512x512, 45nm CMOS)
DATA = [
    # (label, family, energy_mj, miou, hazard_miss, pretrained)
    ("U-Net",             "CNN",  55.51, 76.50,  3.69, False),
    ("ResEncU-Net",       "CNN",  70.35, 78.62,  3.14, False),
    ("ConvNeXtV2-Atto*",  "CNN",  34.43, 82.55,  2.92, True),
    ("SegFormer-B0*",     "ViT",  35.77, 82.81,  2.46, True),
    ("T=1",               "SNN",  12.81, 63.13, 12.00, False),
    ("T=2",               "SNN",  25.99, 67.07, 13.39, False),
    ("T=4 (hybrid)",      "SNN",  53.02, 67.85,  7.45, False),
    ("T=4 Full-SOP",      "SNN",   8.84, 61.60, 13.04, False),
    ("T=8",               "SNN", 104.41, 61.50, 20.40, False),
    ("SpikingResEnc T=4", "SNN",  11.64, 70.49,  9.35, False),
]

SNN_SWEEP = ["T=1", "T=2", "T=4 (hybrid)", "T=8"]

COLORS  = {"CNN": "#2B5B84", "ViT": "#0F9D76", "SNN": "#C05621"}
MARKERS = {"CNN": "o",       "ViT": "o",       "SNN": "o"}


def compute_pareto(points, higher_y_is_better=True):
    """Return sorted non-dominated (energy, metric) points and set of indices."""
    ordered = sorted(
        enumerate(points),
        key=lambda t: (t[1][0], -t[1][1] if higher_y_is_better else t[1][1]),
    )
    front, front_idx = [], set()
    best_y = float("-inf") if higher_y_is_better else float("inf")
    for idx, (e, y) in ordered:
        if (y > best_y) if higher_y_is_better else (y < best_y):
            front.append((e, y))
            front_idx.add(idx)
            best_y = y
    return front, front_idx


plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.9,
    "xtick.color": "#4B5563",
    "ytick.color": "#4B5563",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})


def style_axes(ax):
    ax.set_xscale("log")
    ax.set_xlim(6.8, 138)
    ticks = [8, 12, 20, 35, 60, 100]
    ax.set_xticks(ticks)
    ax.get_xaxis().set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v)}"))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.tick_params(axis="both", which="major", labelsize=8.5, length=0, pad=6)
    ax.tick_params(axis="x", which="minor", length=0)
    ax.grid(axis="y", color="#E5E7EB", linewidth=0.75, zorder=0)
    ax.grid(axis="x", color="#F3F4F6", linewidth=0.65, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def draw_panel(ax, y_idx, higher_y_is_better, title, ylabel, ylim, annots):
    by_label = {d[0]: d for d in DATA}

    # Faint Spiking U-Net T-sweep guide line
    sweep_pts = [(by_label[k][2], by_label[k][y_idx]) for k in SNN_SWEEP]
    ax.plot(
        [p[0] for p in sweep_pts], [p[1] for p in sweep_pts],
        color=COLORS["SNN"], alpha=0.25, linewidth=1.15, zorder=1,
    )

    # Clean dotted Pareto frontier
    front, front_idx = compute_pareto([(d[2], d[y_idx]) for d in DATA], higher_y_is_better)
    ax.plot(
        [p[0] for p in front], [p[1] for p in front],
        color="#4B5563", linestyle=(0, (2.2, 2.2)), linewidth=1.2, zorder=2,
    )

    # Plot markers at exact coordinates (crisp white edge; smaller sizes avoid crowding)
    for idx, (label, fam, e, miou, hm, _pretrained) in enumerate(DATA):
        y = miou if y_idx == 3 else hm
        is_dom = idx in front_idx
        if label == "ConvNeXtV2-Atto*":
            ax.scatter(
                e, y, s=78, facecolors="white", edgecolors=COLORS[fam],
                marker="o", linewidths=1.8, zorder=4,
            )
        elif label == "SegFormer-B0*":
            ax.scatter(
                e, y, s=38, color=COLORS[fam], edgecolors="white",
                marker="o", linewidths=0.7, zorder=5,
            )
        else:
            ax.scatter(
                e, y,
                s=52 if is_dom else 42,
                color=COLORS[fam],
                marker="o",
                alpha=0.98 if is_dom else 0.72,
                edgecolors="white", linewidths=0.85,
                zorder=4 if is_dom else 3,
            )

        dx, dy, ha, va = annots[label]
        disp_label = "SpikingResEnc\nT=4" if label == "SpikingResEnc T=4" else label
        ax.annotate(
            disp_label,
            xy=(e, y), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va=va, fontsize=7.9,
            fontweight="bold" if is_dom else "normal",
            color=COLORS[fam] if is_dom else "#6B7280",
            zorder=6,
        )

    style_axes(ax)
    ax.set_ylim(*ylim)
    ax.set_title(title, fontsize=10.6, fontweight="bold", color="#111827", pad=12, loc="left")
    ax.set_xlabel("Estimated Energy per Frame (mJ, log scale)", fontsize=8.9, color="#374151", labelpad=8)
    ax.set_ylabel(ylabel, fontsize=8.9, color="#374151", labelpad=6)
    return front_idx


def main():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 5.0), dpi=300)
    fig.subplots_adjust(left=0.065, right=0.98, top=0.90, bottom=0.23, wspace=0.24)

    # (dx, dy, ha, va) — no leader lines
    annots_a = {
        "U-Net":             (  0, -10, "center", "top"),
        "ResEncU-Net":       (  0,   9, "center", "bottom"),
        "ConvNeXtV2-Atto*":  (-10,   2, "right",  "center"),
        "SegFormer-B0*":     (  8,   8, "left",   "bottom"),
        "T=1":               (  8,  -2, "left",   "center"),
        "T=2":               (  0,   9, "center", "bottom"),
        "T=4 (hybrid)":      (  0, -10, "center", "top"),
        "T=4 Full-SOP":      (  7,  -8, "left",   "top"),
        "T=8":               (  0,   9, "center", "bottom"),
        "SpikingResEnc T=4": ( -6,  10, "center", "bottom"),
    }

    annots_b = {
        "U-Net":             (  0,   9, "center", "bottom"),
        "ResEncU-Net":       (  4,   9, "left",   "bottom"),
        "ConvNeXtV2-Atto*":  ( -9,  -3, "right",  "top"),
        "SegFormer-B0*":     (  8,  -6, "left",   "top"),
        "T=1":               (  8,  -5, "left",   "center"),
        "T=2":               (  0,   9, "center", "bottom"),
        "T=4 (hybrid)":      ( -9,  -1, "right",  "center"),
        "T=4 Full-SOP":      (  2,  10, "left",   "bottom"),
        "T=8":               ( -8,   0, "right",  "center"),
        "SpikingResEnc T=4": ( -6, -15, "center", "top"),
    }

    idx_a = draw_panel(ax1, 3, True,  "A. Accuracy vs. Energy",         "Test mIoU (%)  ↑",             (57, 88),  annots_a)
    idx_b = draw_panel(ax2, 4, False, "B. Hazard-Miss Rate vs. Energy", "Test Hazard-Miss Rate (%)  ↓", (0, 23.0), annots_b)

    # Borderless inline legend with generous vertical breathing room below x-axes
    handles = [
        Line2D([0], [0], marker="o", color="w", label="SNN (from scratch)", markerfacecolor=COLORS["SNN"], markersize=7.0),
        Line2D([0], [0], marker="o", color="w", label="CNN", markerfacecolor=COLORS["CNN"], markersize=7.0),
        Line2D([0], [0], marker="o", color="w", label="ViT", markerfacecolor=COLORS["ViT"], markersize=7.0),
        Line2D([0], [0], color="#4B5563", linestyle=(0, (2.2, 2.2)), linewidth=1.25, label="Pareto frontier"),
        Line2D([0], [0], color=COLORS["SNN"], alpha=0.35, linewidth=1.3, label="Spiking U-Net T-sweep"),
    ]
    fig.legend(
        handles=handles, loc="center", ncol=5, frameon=False,
        fontsize=8.3, handletextpad=0.5, columnspacing=1.6,
        bbox_to_anchor=(0.52, 0.085),
    )
    fig.text(
        0.52, 0.025,
        "* ImageNet-1K pretrained (ConvNeXtV2-Atto drawn as hollow circle so both markers stay visible at ~35 mJ). "
        "Bold labels mark Pareto-optimal models.",
        ha="center", fontsize=7.5, color="#6B7280", style="italic",
    )

    os.makedirs("data/preview", exist_ok=True)
    out_path = "data/preview/pareto_frontier.png"
    fig.savefig(out_path, dpi=300)
    if os.path.isdir("paper/figures"):
        fig.savefig("paper/figures/pareto_frontier.png", dpi=300)
    plt.close(fig)
    print(f"Saved {out_path}")
    print("Pareto A:", [DATA[i][0] for i in sorted(idx_a)])
    print("Pareto B:", [DATA[i][0] for i in sorted(idx_b)])


if __name__ == "__main__":
    main()
