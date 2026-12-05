import os
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# Exact logged results from docs/experiments.md (AI4Mars test_min3, 512x512, 45nm CMOS)
DATA = [
    # (label, family, energy_mj, miou, hazard_miss)
    ("U-Net",        "CNN",  55.51, 76.50,  3.69),
    ("SegFormer-B0", "ViT",  35.77, 82.81,  2.46),
    ("T=1",          "SNN",  12.81, 63.13, 12.00),
    ("T=2",          "SNN",  25.99, 67.07, 13.39),
    ("T=4",          "SNN",  53.02, 67.85,  7.45),
    ("T=8",          "SNN", 104.41, 61.50, 20.40),
]

COLORS  = {"CNN": "#1E3A5F", "ViT": "#10B981", "SNN": "#B84A27"}
MARKERS = {"CNN": "s",       "ViT": "D",       "SNN": "o"}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.edgecolor": "#4A5568",
    "axes.linewidth": 0.9,
    "xtick.color": "#4A5568",
    "ytick.color": "#4A5568",
    "figure.facecolor": "white",
})


def setup_log_x(ax):
    ax.set_xscale("log")
    ax.set_xlim(8.5, 145)
    ticks = [10, 20, 35, 60, 100]
    ax.set_xticks(ticks)
    ax.get_xaxis().set_major_formatter(ticker.FuncFormatter(lambda v, _: f"{int(v)} mJ"))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.grid(True, which="major", linestyle="--", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def main():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.5), dpi=300, gridspec_kw={"wspace": 0.24})

    # Subtle <30 mJ low-power SNN regime shading on both panels
    for ax in (ax1, ax2):
        ax.axvspan(8.5, 30.0, color="#FFF5F0", alpha=0.65, zorder=0)
        ax.axvline(30.0, color="#B84A27", linestyle=":", linewidth=0.9, alpha=0.45, zorder=1)

    # ---------------------------------------------------------
    # Panel A: Test mIoU (%) vs. Est. Energy (mJ) — Higher is Better
    # ---------------------------------------------------------
    frontier_a = [(12.81, 63.13), (25.99, 67.07), (35.77, 82.81)]
    ax1.plot(
        [p[0] for p in frontier_a], [p[1] for p in frontier_a],
        linestyle="--", linewidth=1.8, color="#3B82F6", zorder=2, label="Pareto Frontier"
    )

    offsets_a = {
        "U-Net":        (  0,  11, "center"),
        "SegFormer-B0": (  9,   0, "left"),
        "T=1":          (  8,  -4, "left"),
        "T=2":          (  0,  11, "center"),
        "T=4":          (  0, -13, "center"),
        "T=8":          (  0, -14, "center"),
    }

    seen_fam = set()
    for label, fam, e, miou, _ in DATA:
        is_dom = label in ("U-Net", "T=4", "T=8")
        ax1.scatter(
            e, miou,
            s=115 if not is_dom else 90,
            color=COLORS[fam], marker=MARKERS[fam],
            alpha=0.55 if is_dom else 0.95,
            edgecolors="white", linewidths=1.2, zorder=4,
            label=fam if fam not in seen_fam else None,
        )
        seen_fam.add(fam)
        dx, dy, ha = offsets_a[label]
        ax1.annotate(
            label,
            xy=(e, miou), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va="center", fontsize=8.8,
            fontweight="bold" if not is_dom else "normal",
            color="#1A202C" if not is_dom else "#64748B",
        )

    setup_log_x(ax1)
    ax1.set_ylim(57, 88)
    ax1.text(16.8, 58.6, "Low-Power SNN Regime (<30 mJ)", ha="center", va="bottom",
             fontsize=7.3, color="#B84A27", style="italic", alpha=0.85)
    ax1.text(9.5, 86.2, "↖ Better (higher mIoU, lower mJ)", ha="left", va="top",
             fontsize=7.8, fontweight="bold", color="#1E3A5F",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", lw=0.7))
    ax1.set_title("A. Segmentation Accuracy vs. Energy", fontsize=11, fontweight="bold", color="#1E3A5F", pad=10)
    ax1.set_xlabel("Estimated Energy per Frame (mJ, log scale)", fontsize=9.5)
    ax1.set_ylabel("Test mIoU (%)  ↑", fontsize=9.5)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, 0.89), fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)

    # ---------------------------------------------------------
    # Panel B: Hazard-Miss Rate (%) vs. Est. Energy (mJ) — Lower is Better
    # ---------------------------------------------------------
    frontier_b = [(12.81, 12.00), (35.77, 2.46)]
    ax2.plot(
        [p[0] for p in frontier_b], [p[1] for p in frontier_b],
        linestyle="--", linewidth=1.8, color="#3B82F6", zorder=2, label="Safety Pareto Frontier"
    )

    offsets_b = {
        "U-Net":        (  0,  11, "center"),
        "SegFormer-B0": (  6, -12, "left"),
        "T=1":          (  0, -13, "center"),
        "T=2":          (  0,  12, "center"),
        "T=4":          (  0,  12, "center"),
        "T=8":          ( -9,   0, "right"),
    }

    for label, fam, e, _, hm in DATA:
        is_dom = label in ("U-Net", "T=2", "T=4", "T=8")
        ax2.scatter(
            e, hm,
            s=115 if not is_dom else 90,
            color=COLORS[fam], marker=MARKERS[fam],
            alpha=0.55 if is_dom else 0.95,
            edgecolors="white", linewidths=1.2, zorder=4,
        )
        dx, dy, ha = offsets_b[label]
        ax2.annotate(
            label,
            xy=(e, hm), xytext=(dx, dy), textcoords="offset points",
            ha=ha, va="center", fontsize=8.8,
            fontweight="bold" if not is_dom else "normal",
            color="#1A202C" if not is_dom else "#64748B",
        )

    setup_log_x(ax2)
    ax2.set_ylim(0, 24.0)
    ax2.text(16.8, 22.8, "Low-Power SNN Regime (<30 mJ)", ha="center", va="top",
             fontsize=7.3, color="#B84A27", style="italic", alpha=0.85)
    ax2.text(9.5, 1.4, "↙ Better (safer, lower mJ)", ha="left", va="bottom",
             fontsize=7.8, fontweight="bold", color="#1E3A5F",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#CBD5E1", lw=0.7))
    ax2.set_title("B. Rover Hazard-Miss Rate vs. Energy", fontsize=11, fontweight="bold", color="#1E3A5F", pad=10)
    ax2.set_xlabel("Estimated Energy per Frame (mJ, log scale)", fontsize=9.5)
    ax2.set_ylabel("Test Hazard-Miss Rate (%)  ↓", fontsize=9.5)
    ax2.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.95)

    os.makedirs("data/preview", exist_ok=True)
    out_path = "data/preview/pareto_frontier.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    if os.path.isdir("paper/figures"):
        fig.savefig("paper/figures/pareto_frontier.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
