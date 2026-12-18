"""Reproduce Figure 1(a) in float32 and save the gradient data.

OpenAI Codex wrote the margin sweep, CSV export, and plotting code using the
project's two-class loss functions and the plot definition from Barron et al.
https://arxiv.org/abs/2610.31642v3
"""

import csv

import jax
import jax.numpy as jnp

from figure1a_m18 import corrected_loss, standard_loss
from report_figures import DATA_DIR, FIGURES_DIR, plot_gradients, prepare_output_dirs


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


def main():
    margins = jnp.linspace(0.0, 45.0, 901, dtype=jnp.float32)
    logits = jnp.stack((margins, jnp.zeros_like(margins)), axis=1)
    standard = target_gradients(standard_loss, logits)
    corrected = target_gradients(corrected_loss, logits)

    prepare_output_dirs()
    csv_path = DATA_DIR / "figure1a.csv"
    write_gradient_csv(csv_path, margins, standard, corrected)
    print(f"Saved {csv_path}")

    zero_margins = margins[standard == 0]
    first_zero = float(zero_margins[0]) if zero_margins.size else None
    if first_zero is not None:
        print(f"First standard zero at m = {first_zero:.2f}")

    figure = plot_gradients(margins, jnp.abs(standard), jnp.abs(corrected), first_zero)
    plot_path = FIGURES_DIR / "figure1a.png"
    figure.savefig(plot_path, dpi=320)
    print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()
