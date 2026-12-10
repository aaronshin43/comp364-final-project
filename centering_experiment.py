"""Measure how centering before a float32 cast affects soft-target gradients.

OpenAI Codex wrote the experiment, CSV export, and plot from the student's
FP1 plan. The loss functions come from the Figure 1(b) reproduction, based on
Barron et al., https://arxiv.org/abs/2610.31642v3.
"""

import csv
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from figure1b import corrected_loss, float64_reference, standard_loss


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


def select_records(records, offset, strategy, loss):
    return [
        row
        for row in records
        if row["offset"] == offset
        and row["cast_strategy"] == strategy
        and row["loss"] == loss
    ]


def label_gap_axis(axes):
    axes.set_xlabel("Intended change in the second logit, δ")
    tick_exponents = (4, 7, 10, 13, 15, 18, 21, 23, 24)
    axes.set_xticks(tick_exponents, [rf"$2^{{-{exponent}}}$" for exponent in tick_exponents])
    axes.set_xlim(3.5, 24.5)


def plot_retention(records):
    figure = Figure(figsize=(8.8, 3.1), layout="constrained")
    axes = figure.subplots()

    direct_runs = [select_records(records, offset, "direct", "standard") for offset in OFFSETS]
    centered_run = select_records(records, OFFSETS[-1], "centered", "standard")
    retained = [
        [row["retained_fraction"] for row in run] for run in (*direct_runs, centered_run)
    ]
    retention_colors = ("#E8EDF2", "#17689C")
    axes.imshow(
        retained,
        cmap=ListedColormap(retention_colors),
        vmin=0,
        vmax=1,
        aspect="auto",
        extent=(3.5, 24.5, 3.5, -0.5),
        interpolation="nearest",
    )
    axes.set_yticks(
        range(4),
        [r"Direct, $c=0$", r"Direct, $c=2^8$", r"Direct, $c=2^{16}$", "Centered, all offsets"],
    )
    axes.hlines([0.5, 1.5, 2.5], 3.5, 24.5, color="white", linewidth=1.4)
    axes.set_title("Logit difference after the float32 cast", loc="left", fontweight="bold")
    axes.tick_params(axis="y", length=0)
    label_gap_axis(axes)
    figure.legend(
        handles=[
            Patch(facecolor=retention_colors[1], label="Retained"),
            Patch(facecolor=retention_colors[0], label="Rounded to zero"),
        ],
        loc="outside lower center",
        frameon=False,
        ncols=2,
    )
    return figure


def plot_gradient_errors(records):
    figure = Figure(figsize=(8.8, 5.0), layout="constrained")
    axes = figure.subplots()

    for strategy, linestyle, marker in (("centered", "-", "o"), ("direct", "--", "s")):
        for loss, color in (("standard", "#B74C00"), ("corrected", "#17689C")):
            samples = select_records(records, OFFSETS[-1], strategy, loss)
            axes.semilogy(
                GAP_EXPONENTS,
                [row["relative_total_error"] for row in samples],
                label=f"{loss.capitalize()}, {strategy}",
                color=color,
                linestyle=linestyle,
                marker=marker,
                markerfacecolor="white" if strategy == "direct" else color,
                markersize=4,
                markevery=(1, 3) if strategy == "direct" else (0, 3),
                linewidth=1.7,
            )

    axes.set_title(r"Gradient error at $c=2^{16}$", loc="left", fontweight="bold")
    axes.set_ylabel("Relative gradient error")
    label_gap_axis(axes)
    axes.set_axisbelow(True)
    axes.grid(axis="y", which="major", color="#DDE3E8", linewidth=0.7)
    axes.spines[["top", "right"]].set_visible(False)
    figure.legend(loc="outside lower center", frameon=False, ncols=2)
    return figure


def main():
    records = run_experiment()
    base = Path(__file__)
    csv_path = base.with_suffix(".csv")
    with csv_path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    print(f"Saved {len(records)} rows to {csv_path}")
    for name, plot in (("retention", plot_retention), ("gradient_error", plot_gradient_errors)):
        plot_path = base.with_name(f"{base.stem}_{name}.png")
        plot(records).savefig(plot_path, dpi=220)
        print(f"Saved {plot_path}")


if __name__ == "__main__":
    main()
