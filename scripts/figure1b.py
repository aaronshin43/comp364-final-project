"""Reproduce Figure 1(b) for three-class soft targets in float32.

OpenAI Codex wrote the experiment, CSV export, and plot, adapting the
soft-target loss and gradient from Sections 2 and 3 of Barron et al.
https://arxiv.org/abs/2610.31642v3
"""

import jax
import jax.numpy as jnp
import numpy as np

from report_figures import DATA_DIR, FIGURES_DIR, plot_gradient_norms, prepare_output_dirs


def standard_loss(student_logits, teacher_logits):
    """Compute soft-target cross-entropy with the standard JAX functions."""
    targets = jax.nn.softmax(teacher_logits)
    return -jnp.sum(targets * jax.nn.log_softmax(student_logits))


def corrected_log_softmax(logits):
    """Compute the log normalizer without rounding a small sum into 1."""
    max_index = jnp.argmax(logits)
    shifted = logits - logits[max_index]
    other_exponentials = jnp.exp(shifted).at[max_index].set(0)
    return shifted - jnp.log1p(jnp.sum(other_exponentials))


def corrected_loss(student_logits, teacher_logits):
    """Return cross-entropy with the paper's corrected student gradient."""
    student_log_probs = corrected_log_softmax(student_logits)
    student_probs = jnp.exp(student_log_probs)
    teacher_probs = jnp.exp(corrected_log_softmax(teacher_logits))

    # Equation (9) computes the probability difference from the logit difference.
    difference = student_logits - teacher_logits
    centered = difference - jnp.sum(teacher_probs * difference)
    log_ratio = centered - jnp.log1p(jnp.sum(teacher_probs * jnp.expm1(centered)))
    probability_difference = jnp.where(
        jnp.abs(log_ratio) < 1,
        teacher_probs * jnp.expm1(log_ratio),
        student_probs - teacher_probs,
    )
    gradient = probability_difference - student_probs * jnp.sum(probability_difference)

    # The extra term has value zero but supplies the corrected student gradient.
    stop_gradient = jax.lax.stop_gradient
    loss_value = -jnp.sum(teacher_probs * student_log_probs)
    gradient_term = jnp.sum(
        stop_gradient(gradient) * (student_logits - stop_gradient(student_logits))
    )
    return stop_gradient(loss_value) + gradient_term


def float64_reference(teacher_logits, perturbations, perturbed_index=-1):
    """Compute the reference gradient for a perturbation to one logit."""
    with jax.enable_x64():
        teacher_probs = jax.nn.softmax(teacher_logits.astype(jnp.float64))
        # For a change d to logit j, the relative normalizer change is p_j * expm1(d).
        extra_mass = teacher_probs[perturbed_index] * jnp.expm1(perturbations.astype(jnp.float64))
        scale = extra_mass / (1 + extra_mass)
        direction = jnp.zeros_like(teacher_probs).at[perturbed_index].set(1) - teacher_probs
        return np.asarray(scale[:, None] * direction)


def main():
    teacher = jnp.array([2.0, 1.0, 0.0], dtype=jnp.float32)
    # Place the perturbation on the zero logit so it survives input rounding.
    perturbations = jnp.concatenate(
        (jnp.zeros(1, dtype=jnp.float32), jnp.logspace(-12, -1, 133, dtype=jnp.float32))
    )
    students = jnp.broadcast_to(teacher, (perturbations.size, teacher.size))
    students = students.at[:, -1].add(perturbations)

    standard_grad = jax.jit(jax.vmap(jax.grad(standard_loss), in_axes=(0, None)))
    corrected_grad = jax.jit(jax.vmap(jax.grad(corrected_loss), in_axes=(0, None)))
    standard = np.asarray(standard_grad(students, teacher), dtype=np.float64)
    corrected = np.asarray(corrected_grad(students, teacher), dtype=np.float64)
    input_differences = np.asarray(students, dtype=np.float64) - np.asarray(teacher)
    reference = float64_reference(teacher, input_differences[:, -1])

    gaps = np.linalg.norm(input_differences, axis=1)
    standard_norms = np.linalg.norm(standard, axis=1)
    corrected_norms = np.linalg.norm(corrected, axis=1)
    reference_norms = np.linalg.norm(reference, axis=1)
    standard_errors = np.linalg.norm(standard - reference, axis=1)
    corrected_errors = np.linalg.norm(corrected - reference, axis=1)

    prepare_output_dirs()
    csv_path = DATA_DIR / "figure1b.csv"
    np.savetxt(
        csv_path,
        np.column_stack(
            (gaps, standard_norms, corrected_norms, reference_norms, standard_errors, corrected_errors)
        ),
        delimiter=",",
        header=(
            "logit_distance,standard_gradient_norm,corrected_gradient_norm,"
            "float64_reference_gradient_norm,standard_gradient_error,corrected_gradient_error"
        ),
        comments="",
    )
    figure = plot_gradient_norms(gaps, standard_norms, corrected_norms, reference_norms)
    plot_path = FIGURES_DIR / "figure1b.png"
    figure.savefig(plot_path, dpi=320)
    print(f"Exact match: standard norm = {standard_norms[0]:.4e}, "
          f"corrected norm = {corrected_norms[0]:.4e}")
    print(f"Saved {csv_path}")
    print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()
