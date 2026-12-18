"""Plot the saved COMP364 experiment results without rerunning JAX.

OpenAI Codex wrote the plotting and CSV-reading code at the student's request.
The paired layout follows Figure 1 of Barron et al. (2026), using this
project's float32 results. https://arxiv.org/abs/2610.31642v3
"""

import csv
from pathlib import Path

import matplotlib as mpl
import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIGURES_DIR = ROOT / "figures"


def prepare_output_dirs():
    """Allow the experiments to run even if generated outputs were removed."""
    DATA_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)


STANDARD = "#C44B06"
CORRECTED = "#1559B2"
INK = "#182738"
LOST = "#E3E9EF"
STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#606C77",
    "axes.linewidth": 0.7,
    "axes.labelcolor": INK,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": "#DDE3EA",
    "grid.linewidth": 0.55,
    "legend.frameon": False,
    "legend.handlelength": 2.6,
    "legend.borderaxespad": 0.15,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.6,
}


def draw_losses(ax, x, standard, corrected):
    """Keep the solid line visible through gaps in the dashed line."""
    fixed, = ax.plot(x, corrected, color=CORRECTED, lw=2.4, label="Corrected")
    baseline, = ax.plot(x, np.where(standard > 0, standard, np.nan),
                        color=STANDARD, lw=1.9, ls=(0, (4, 2.4)), label="Standard")
    ax.minorticks_off()
    return baseline, fixed


def collapse_panel(ax, margins, standard, corrected, first_zero):
    ax.set(yscale="log", xlim=(0, 45), ylim=(1e-21, 2),
           xticks=[0, 10, 20, 30, 40, 45], yticks=10.0**np.arange(-20, 1, 4),
           xlabel=r"Logit margin $m$", ylabel=r"Target gradient $|g_0|$")
    lines = draw_losses(ax, margins, standard, corrected)
    if first_zero is not None:
        ax.axvline(first_zero, color=STANDARD, ls=":", lw=1.1, zorder=1)
        ax.annotate(f"First zero at $m={first_zero:.2f}$",
                    xy=(first_zero, 1.2e-7), xytext=(21.0, 2e-4),
                    arrowprops=dict(arrowstyle="->", color=STANDARD, lw=1),
                    color=STANDARD, fontsize=10)
    return lines


def cancellation_panel(ax, gaps, standard, corrected, reference):
    positive = gaps > 0
    x = gaps[positive]
    ax.set(xscale="log", yscale="log", xlim=(1e-12, 1e-1), ylim=(4e-14, 4e-2),
           xticks=10.0**np.arange(-12, 0, 2), yticks=10.0**np.arange(-13, 0, 2),
           xlabel=r"Logit distance $\|z_S-z_T\|_2$", ylabel=r"Gradient norm $\|g\|_2$")
    lines = draw_losses(ax, x, standard[positive], corrected[positive])
    ref, = ax.plot(x, reference[positive], ls="none", marker="o", ms=4.5,
                   markeredgewidth=1, markevery=(5, 12), color=INK,
                   markerfacecolor="white", label="Float64 reference (b)")
    floor = standard[~positive][0]
    if floor > 0:
        mantissa, exponent = f"{floor:.2e}".split("e")
        ax.text(2e-12, floor * 2.7, rf"Floor $\approx {mantissa}\times10^{{{int(exponent)}}}$",
                color=STANDARD, fontsize=10)
    return *lines, ref


@mpl.rc_context(STYLE)
def plot_gradients(margins, standard, corrected, first_zero):
    fig = Figure(figsize=(5.5, 3.3), layout="constrained")
    ax = fig.subplots()
    handles = collapse_panel(ax, margins, standard, corrected, first_zero)
    ax.set_title("Softmax collapse in float32")
    ax.legend(handles=handles, loc="lower left")
    return fig


@mpl.rc_context(STYLE)
def plot_gradient_norms(gaps, standard, corrected, reference):
    fig = Figure(figsize=(5.5, 3.3), layout="constrained")
    ax = fig.subplots()
    handles = cancellation_panel(ax, gaps, standard, corrected, reference)
    ref = handles[-1]
    ref.set_label("Float64 reference")
    ax.set_title("Softmax cancellation in float32")
    ax.legend(handles=handles, loc="lower right")
    return fig


@mpl.rc_context(STYLE)
def plot_reproduction():
    a = np.genfromtxt(DATA_DIR / "figure1a.csv", delimiter=",", names=True)
    b = np.genfromtxt(DATA_DIR / "figure1b.csv", delimiter=",", names=True)
    fig = Figure(figsize=(7.7, 2.95), layout="constrained")
    left, right = fig.subplots(1, 2)
    zeros = a["margin"][a["standard_target_gradient"] == 0]
    collapse_panel(left, a["margin"], a["standard_target_gradient_magnitude"],
                   a["corrected_target_gradient_magnitude"], zeros[0] if zeros.size else None)
    handles = cancellation_panel(right, b["logit_distance"], b["standard_gradient_norm"],
                                 b["corrected_gradient_norm"], b["float64_reference_gradient_norm"])
    left.set_title("(a)  Softmax collapse")
    right.set_title("(b)  Softmax cancellation")
    fig.legend(handles=handles, loc="outside upper center", ncols=3)
    return fig


def samples(records, offset, strategy, loss):
    return sorted((row for row in records if int(row["offset"]) == offset
                   and row["cast_strategy"] == strategy and row["loss"] == loss),
                  key=lambda row: int(row["gap_exponent"]))


def gap_ticks(ax, exponents):
    ax.set_xticks(exponents, [rf"$2^{{-{k}}}$" for k in exponents])
    ax.set_xlim(3.5, 24.5)


@mpl.rc_context(STYLE)
def plot_retention(records):
    fig = Figure(figsize=(7.7, 2.08), layout="constrained")
    ax = fig.subplots()
    ax.grid(False)
    ax.spines[:].set_visible(False)
    rows = [(0, "direct"), (256, "direct"), (65536, "direct"), (65536, "centered")]
    labels = [r"Direct, $c=0$", r"Direct, $c=256$", r"Direct, $c=65{,}536$",
              "Centered, all offsets"]
    for y, (offset, strategy) in enumerate(rows):
        data = samples(records, offset, strategy, "standard")
        kept = [float(row["retained_fraction"]) == 1 for row in data]
        ax.bar([int(row["gap_exponent"]) for row in data], 0.84, bottom=y-0.42,
               width=0.95, color=[CORRECTED if ok else LOST for ok in kept])
        ax.text(1.015, y, f"{sum(kept)} / {len(kept)}", va="center",
                transform=ax.get_yaxis_transform(), fontweight="bold")
    ax.set_yticks(range(4), labels)
    ax.set_ylim(3.5, -0.5)
    ax.tick_params(length=0, pad=5)
    gap_ticks(ax, [4, 7, 10, 13, 15, 18, 21, 23, 24])
    ax.set_xlabel(r"Intended change $\delta$ in the second logit")
    fig.legend(handles=[Patch(color=CORRECTED, label="Retained exactly"),
                        Patch(color=LOST, label="Rounded to zero")],
               loc="outside upper center", ncols=2)
    return fig


@mpl.rc_context(STYLE)
def plot_gradient_errors(records):
    fig = Figure(figsize=(7.7, 2.82), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, strategy, title in zip(axes, ("direct", "centered"),
                                   ("(a)  Direct conversion", "(b)  Centered before conversion")):
        standard, fixed = [samples(records, 65536, strategy, loss)
                           for loss in ("standard", "corrected")]
        x = np.array([int(r["gap_exponent"]) for r in fixed])
        errors = [np.array([float(r["relative_total_error"]) for r in run])
                  for run in (standard, fixed)]
        lost = [int(r["gap_exponent"]) for r in fixed if float(r["retained_gap"]) == 0]
        if lost:
            ax.axvspan(min(lost)-0.5, max(lost)+0.5, color=LOST, alpha=0.8, lw=0, zorder=0)
        ax.set(yscale="log", ylim=(8e-9, 7), yticks=10.0**np.arange(-8, 1, 2))
        gap_ticks(ax, [4, 7, 11, 15, 19, 24])
        ax.set_title(title)
        lines = draw_losses(ax, x, *errors)
        for line, marker in zip(lines, ("s", "o")):
            line.set(marker=marker, ms=3.3, markevery=range(1 if marker == "s" else 0, len(x), 2))
        if strategy == "centered":
            for line, dy in zip(lines, (-18, 14)):
                value = line.get_ydata()[np.flatnonzero(x == 23)[0]]
                ax.plot(23, value, marker=line.get_marker(), color=line.get_color(),
                        ms=5.5, mec="white", mew=0.8)
                label = f"{value:.2f}" if value >= 1 else rf"${value * 1e8:.2f}\times10^{{-8}}$"
                ax.annotate(label, (23, value), xytext=(-10, dy), textcoords="offset points",
                            ha="right", color=line.get_color(), fontsize=10,
                            arrowprops=dict(arrowstyle="-", color=line.get_color(), lw=0.8))
    axes[0].set_ylabel("Relative total error")
    fig.supxlabel(r"Intended change $\delta$ in the second logit", fontsize=11)
    fig.legend(handles=[*lines, Patch(color=LOST, label="Input difference lost")],
               loc="outside upper center", ncols=3)
    return fig


def _centering_data(records, exponents):
    """Validate the fixed experiment grid before sharing rows across conditions."""
    def values(offset, strategy, loss, field):
        run = samples(records, offset, strategy, loss)
        if [int(r["gap_exponent"]) for r in run] != list(exponents):
            raise ValueError(f"Unexpected exponents for {offset}, {strategy}, {loss}")
        return np.array([float(r[field]) for r in run])

    def mask(offset, strategy):
        fraction = values(offset, strategy, "standard", "retained_fraction")
        other = values(offset, strategy, "corrected", "retained_fraction")
        if not np.array_equal(fraction, other) or not np.isin(fraction, [0, 1]).all():
            raise ValueError("Expected exact retention or loss independent of the loss function")
        return fraction.astype(bool)

    offsets = (0, 256, 65536)
    direct = [mask(c, "direct") for c in offsets]
    center = mask(65536, "centered")
    if not all(np.array_equal(center, mask(c, "centered")) for c in offsets):
        raise ValueError("Different centered masks cannot share a single row")
    errors = {
        (loss, strategy): values(65536, strategy, loss, "relative_total_error")
        for loss in ("standard", "corrected") for strategy in ("direct", "centered")
    }
    return direct, center, errors


def _retention_panel(fig, top, x, direct, center):
    kept = "#186F78"
    lost = "#DCE4EB"
    fig.text(.018, .954, '(a)  Input retention after float32 conversion', size=12, weight='bold', va='center')
    fig.legend(handles=[Patch(fc=kept,label='Retained exactly'),Patch(fc=lost,label='Rounded to zero')],
               loc='center right', bbox_to_anchor=(.989,.954), handlelength=1.3,
               ncols=2, fontsize=10.2, columnspacing=1.4, borderpad=0)
    labels = [r'Direct, $c=0$', r'Direct, $c=256$', r'Direct, $c=65{,}536$', 'Centered, all $c$']
    for i, (name, retained) in enumerate(zip(labels, direct+[center])):
        top.bar(x, .857, width=.948, bottom=i-.4285, color=np.where(retained,kept,lost))
        top.text(3.22, i, name, ha='right', va='center', size=10.3)
        top.text(24.76, i, f'{retained.sum()} / 21', ha='left', va='center', size=10.4, weight='bold')
    top.set_ylim(3.5, -.5)
    top.set_axis_off()


def _error_panel(fig, ax, x, start, end, curves):
    gray = "#536675"
    lost = "#DCE4EB"
    fig.text(.018, .665, r'(b)  Relative gradient error at $c=65{,}536$', va='center', weight='bold', size=12)
    ax.set(xlim=(3.5,24.5), yscale='log', ylim=(6.2e-9,36), yticks=10.**np.arange(-8,1,2))
    ax.set_ylabel('Relative total error', labelpad=5)
    ax.set_xlabel(r'Intended change $\delta$ in the second logit', labelpad=4)
    ticks = [4, 7, 8, 10, 12, 15, 16, 18, 20, 23, 24]
    ax.set_xticks(ticks, [rf'$2^{{-{k}}}$' for k in ticks])
    ax.set_xticks(x, minor=True)
    ax.tick_params(axis='x', labelsize=9.8, length=2.5, pad=4)
    ax.tick_params(axis='x', which='minor', length=2, color='#8A99AB')
    ax.axvspan(start, end, facecolor='#F1F5F8', lw=0, zorder=0)
    ax.axvspan(end, 24.5, facecolor=lost, lw=0, zorder=0)
    ax.grid(axis='y', color='#CED9E2', lw=.5)
    for side in [start,end]:
        ax.axvline(side, color='#768895', lw=.9, ls=(0,(2,2)), zorder=1)
    ax.text((start+end)/2, 9, 'Only centering retains $\\delta$', va='center', ha='center', color=gray, size=10)
    ax.text(5.5, 9, 'Both retain $\\delta$', va='center', ha='center', color=gray, size=10)
    ax.text(24, 9, 'Lost', va='center', ha='center', color=gray, size=9.5)
    for loss, color, marker in [('standard', STANDARD, 's'), ('corrected', CORRECTED, 'o')]:
        for strategy in ['centered','direct']:
            err = curves[loss, strategy]
            if strategy == 'centered':
                ax.plot(x, err, color=color, lw=1.75, zorder=3, marker=marker, ms=3.6, mew=.45, mec='white')
            else:
                # Alternate the direct markers and dash phases where both traces overlap.
                idx = 0 if loss == 'standard' else 1
                ax.plot(x, err, color=color, lw=1.6, ls=(idx*3,(2.5,3.5)), zorder=4)
                ax.plot(x, err, color=color, ls='none', zorder=5,
                        marker=marker, ms=4.8, mfc='white', mew=1.1, markevery=(idx,2))
        val = curves[loss, 'centered'][x == 23].item()
        label = f'{val:.2f}' if val > 1 else r'$%.2f\times10^{-8}$' % (val*1e8)
        ax.plot(23, val, marker=marker, ms=5.5, color=color, mec='white', mew=.6, zorder=6)
        ax.annotate(label, (23,val), xytext=(21.9,10 if val>1 else 2.3e-6), color=color,
                    fontsize=10.8, ha='right', va='center', zorder=6,
                    arrowprops=dict(arrowstyle='-',lw=.85,color=color,shrinkB=3))
    handles = []
    for loss, color, m in [('Standard',STANDARD,'s'), ('Corrected',CORRECTED,'o')]:
        for direct_line in [True,False]:
            handles.append(Line2D([], [], marker=m, ls='--' if direct_line else '-', color=color,
                            mfc='white' if direct_line else color, ms=4.6, lw=1.6,
                            label=loss+(', direct' if direct_line else ', centered')))
    fig.legend(handles=handles, ncols=4, loc='center', bbox_to_anchor=(.5,.038),
               fontsize=10.3, handlelength=2.35, columnspacing=1.65, borderpad=0)


@mpl.rc_context({**STYLE, "axes.grid": False})
def plot_centering(records):
    """Align retention cells and gradient samples by their gap exponent."""
    x = np.arange(4, 25)
    direct, center, curves = _centering_data(records, x)
    # Place the boundaries halfway between adjacent samples.
    start = x[~direct[-1]][0] - 0.5
    end = x[~center][0] - 0.5
    fig = Figure(figsize=(8, 4.98))
    left, right = 0.164, 0.924
    top = fig.add_axes([left, 0.726, right - left, 0.186])
    ax = fig.add_axes([left, 0.202, right - left, 0.413], sharex=top)
    _retention_panel(fig, top, x, direct, center)
    _error_panel(fig, ax, x, start, end, curves)
    return fig


if __name__ == "__main__":
    with (DATA_DIR / "centering_experiment.csv").open(encoding="utf-8", newline="") as source:
        records = list(csv.DictReader(source))
    FIGURES_DIR.mkdir(exist_ok=True)
    plot_reproduction().savefig(FIGURES_DIR / "softmax_reproduction.png", dpi=320)
    with mpl.rc_context({"svg.hashsalt": "comp364", "svg.fonttype": "path"}):
        figure = plot_centering(records)
        figure.savefig(FIGURES_DIR / "figure2_combined.png", dpi=340)
        figure.savefig(FIGURES_DIR / "figure2_combined.svg", metadata={"Date": None})
