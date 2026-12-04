"""Reproduce Figure 1(a) in float32 and save the gradient data.

OpenAI Codex wrote the margin sweep, CSV export, and plotting code using the
project's two-class loss functions and the plot definition from Barron et al.
https://arxiv.org/abs/2610.31642v3
"""

import csv
from pathlib import Path

import jax
import jax.numpy as jnp
from matplotlib.figure import Figure

from figure1a_m18 import corrected_loss, standard_loss


def target_gradients(loss, logits):
    """Differentiate each example's loss and return its target-class derivative."""
    gradients = jax.vmap(jax.grad(loss))(logits)
    return gradients[:, 0]


def write_gradient_csv(path, margins, standard, corrected):
    """Save the signed gradients and the magnitudes used in the plot."""
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(
            [
                "margin",
                "standard_target_gradient",
                "corrected_target_gradient",
                "standard_target_gradient_magnitude",
                "corrected_target_gradient_magnitude",
            ]
        )
        for margin, standard_gradient, corrected_gradient in zip(
            margins.tolist(), standard.tolist(), corrected.tolist(), strict=True
        ):
            writer.writerow(
                (
                    margin,
                    standard_gradient,
                    corrected_gradient,
                    abs(standard_gradient),
                    abs(corrected_gradient),
                )
            )


def plot_gradients(margins, standard, corrected, first_zero):
    """Plot the full sweep and magnify the region around float32 collapse."""
    figure = Figure(figsize=(8.2, 5.0), layout="constrained")
    axes = figure.subplots()
    detail = axes.inset_axes([0.075, 0.12, 0.275, 0.38])

    standard_curve = jnp.where(standard > 0, standard, jnp.nan)
    standard_color = "#B74C00"
    corrected_color = "#17689C"

    for panel, marker_spacing in ((axes, 45), (detail, 7)):
        panel.semilogy(
            margins,
            standard_curve,
            label="Standard cross-entropy",
            color=standard_color,
            linestyle="--",
            linewidth=1.7,
            marker="o",
            markersize=4,
            markerfacecolor="white",
            markevery=marker_spacing,
            zorder=4,
        )
        panel.semilogy(
            margins,
            corrected,
            label="Corrected cross-entropy",
            color=corrected_color,
            linewidth=2.3,
            zorder=3,
        )
        if first_zero is not None:
            panel.axvline(first_zero, color="#72777D", linestyle=":", linewidth=1.2)
        panel.set_axisbelow(True)
        panel.grid(axis="y", color="#DDE3E8", linewidth=0.7)

    axes.set(
        xlabel="Logit margin $m$",
        ylabel="Target gradient magnitude $|g_t|$",
        xlim=(0, 45),
    )
    axes.set_title("Softmax collapse in float32", loc="left", fontweight="bold")
    axes.spines[["top", "right"]].set_visible(False)
    axes.legend(loc="upper right", frameon=False)

    detail.set(
        xlim=(13.0, 17.7),
        ylim=(2e-8, 4e-6),
        xticks=[13, 14, 15, 16, 17],
        yticks=[1e-7, 1e-6],
    )
    detail.set_title("Near the precision cliff", fontsize=9)
    detail.minorticks_off()
    detail.tick_params(labelsize=8)

    if first_zero is not None:
        axes.text(
            first_zero + 0.65,
            0.77,
            f"First sampled zero\n$m = {first_zero:.2f}$",
            transform=axes.get_xaxis_transform(),
            color="#4A5158",
            fontsize=9,
            va="center",
        )

    return figure


def main():
    margins = jnp.linspace(0.0, 45.0, 901, dtype=jnp.float32)
    logits = jnp.stack((margins, jnp.zeros_like(margins)), axis=1)
    standard = target_gradients(standard_loss, logits)
    corrected = target_gradients(corrected_loss, logits)

    csv_path = Path(__file__).with_suffix(".csv")
    write_gradient_csv(csv_path, margins, standard, corrected)
    print(f"Saved {csv_path}")

    zero_margins = margins[standard == 0]
    first_zero = float(zero_margins[0]) if zero_margins.size else None
    if first_zero is not None:
        print(f"First standard zero at m = {first_zero:.2f}")

    figure = plot_gradients(margins, jnp.abs(standard), jnp.abs(corrected), first_zero)
    plot_path = Path(__file__).with_suffix(".png")
    figure.savefig(plot_path, dpi=220)
    print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()
