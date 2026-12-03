"""Reproduce Figure 1(a) in float32 for a two-class problem.

OpenAI Codex wrote the margin sweep and plotting code using the project's
two-class loss functions and the plot definition from Barron et al.
https://arxiv.org/abs/2610.31642v3
"""

from pathlib import Path

import jax
import jax.numpy as jnp
from matplotlib.figure import Figure

from figure1a_m18 import corrected_loss, standard_loss


def target_gradient_magnitudes(loss, logits):
    """Differentiate the loss for each example and take the target magnitude."""
    gradients = jax.vmap(jax.grad(loss))(logits)
    return jnp.abs(gradients[:, 0])


def main():
    margins = jnp.linspace(0.0, 45.0, 901, dtype=jnp.float32)
    logits = jnp.stack((margins, jnp.zeros_like(margins)), axis=1)
    standard = target_gradient_magnitudes(standard_loss, logits)
    corrected = target_gradient_magnitudes(corrected_loss, logits)

    figure = Figure(figsize=(7.4, 4.5), layout="constrained")
    axes = figure.subplots()
    axes.semilogy(
        margins,
        jnp.where(standard > 0, standard, jnp.nan),
        label="Standard cross-entropy",
        color="#a84b10",
        linestyle="--",
        linewidth=2,
        zorder=3,
    )
    axes.semilogy(
        margins,
        corrected,
        label="Corrected cross-entropy",
        color="#17618c",
        linewidth=2,
    )

    zero_margins = margins[standard == 0]
    if zero_margins.size:
        first_zero = float(zero_margins[0])
        axes.axvline(first_zero, color="#a84b10", linestyle=":", linewidth=1.2)
        axes.text(
            first_zero + 0.7,
            0.18,
            f"First standard zero\nm = {first_zero:.2f}",
            transform=axes.get_xaxis_transform(),
            color="#803909",
            va="bottom",
        )
        print(f"First standard zero at m = {first_zero:.2f}")

    axes.set(
        title="Softmax Collapse in float32",
        xlabel="Logit margin $m$",
        ylabel="Target gradient magnitude $|g_t|$",
        xlim=(0, 45),
    )
    axes.grid(axis="y", which="major", color="#dddddd", linewidth=0.7)
    axes.legend(loc="upper right", frameon=False)

    output = Path(__file__).with_suffix(".png")
    figure.savefig(output, dpi=180)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
