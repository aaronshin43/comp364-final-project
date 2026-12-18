"""Measure how centering before a float32 cast affects soft-target gradients.

OpenAI Codex wrote the experiment, CSV export, and plot from the student's
FP1 plan. The loss functions come from the Figure 1(b) reproduction, based on
Barron et al., https://arxiv.org/abs/2610.31642v3.
"""

import csv

import jax
import jax.numpy as jnp
import numpy as np

from figure1b import corrected_loss, float64_reference, standard_loss
from report_figures import (
    DATA_DIR,
    FIGURES_DIR,
    plot_gradient_errors,
    plot_retention,
    prepare_output_dirs,
)


OFFSETS = (0, 2**8, 2**16)
GAP_EXPONENTS = np.arange(4, 25)
PERTURBED_INDEX = 1


def run_experiment():
    teacher = np.array([2.0, 1.0, 0.0], dtype=np.float64)
    gaps = np.exp2(-GAP_EXPONENTS.astype(np.float64))
    students = np.broadcast_to(teacher, (gaps.size, teacher.size)).copy()
    students[:, PERTURBED_INDEX] += gaps

    original_reference = float64_reference(teacher, gaps, PERTURBED_INDEX)
    reference_norm = np.linalg.norm(original_reference, axis=1)
    gradient_functions = {
        "standard": jax.jit(jax.vmap(jax.grad(standard_loss), in_axes=(0, None))),
        "corrected": jax.jit(jax.vmap(jax.grad(corrected_loss), in_axes=(0, None))),
    }
    records = []

    for offset in OFFSETS:
        shifted_teacher = teacher + offset
        shifted_students = students + offset
        for strategy, removed_offset in (("direct", 0), ("centered", offset)):
            teacher32 = (shifted_teacher - removed_offset).astype(np.float32)
            students32 = (shifted_students - removed_offset).astype(np.float32)
            retained_gaps = (
                students32[:, PERTURBED_INDEX].astype(np.float64)
                - float(teacher32[PERTURBED_INDEX])
            )
            teacher_input = jnp.asarray(teacher32)
            student_input = jnp.asarray(students32)
            rounded_reference = float64_reference(
                teacher_input, retained_gaps, PERTURBED_INDEX
            )

            # Use the same denominator for all errors, including a rounded gap of zero.
            input_error = np.linalg.norm(rounded_reference - original_reference, axis=1)
            for loss_name, gradient_function in gradient_functions.items():
                gradient = np.asarray(
                    gradient_function(student_input, teacher_input), dtype=np.float64
                )
                loss_error = np.linalg.norm(gradient - rounded_reference, axis=1)
                total_error = np.linalg.norm(gradient - original_reference, axis=1)
                for i, exponent in enumerate(GAP_EXPONENTS):
                    records.append(
                        {
                            "offset": offset,
                            "cast_strategy": strategy,
                            "loss": loss_name,
                            "gap_exponent": int(exponent),
                            "intended_gap": gaps[i],
                            "retained_gap": retained_gaps[i],
                            "retained_fraction": retained_gaps[i] / gaps[i],
                            "original_gradient_norm": reference_norm[i],
                            "relative_input_error": input_error[i] / reference_norm[i],
                            "relative_loss_error": loss_error[i] / reference_norm[i],
                            "relative_total_error": total_error[i] / reference_norm[i],
                        }
                    )
    return records


def main():
    records = run_experiment()
    prepare_output_dirs()
    csv_path = DATA_DIR / "centering_experiment.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    print(f"Saved {len(records)} rows to {csv_path}")
    for name, plot in (("retention", plot_retention), ("gradient_error", plot_gradient_errors)):
        plot_path = FIGURES_DIR / f"centering_experiment_{name}.png"
        plot(records).savefig(plot_path, dpi=320)
        print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()
