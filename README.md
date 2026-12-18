# Numerical Stability of Softmax and Cross-Entropy

[Poster (PDF)](output/pdf/poster.pdf) · [Interactive poster](#viewing-the-poster) · [Report (PDF)](output/pdf/report.pdf) · [Report (Markdown)](output/report.md) · [Reproduce the figures](#reproducing-the-report-figures)

The [experiment scripts](scripts/) generate [CSV data](data/) and [figures](figures/). The [experiment notes](notes/) explain the methods and link each result to its code and data.

## Viewing the poster

View the [poster PDF](output/pdf/poster.pdf) on GitHub to see the default experiment settings.

For the interactive version, open [`poster.html`](output/poster.html) on GitHub, click **Download raw file**, then open the downloaded file in your browser. The data and fonts are included, so it works offline.

Choose an offset with the **c** buttons, then click the graph or use **←** and **→** to compare input rounding and gradient calculation errors at different logit gaps. Press **F** for full screen and **R** to reset.

## FP1

This project will reproduce the two numerical failures in Figure 1 of Barron, Gnanapragasam, and Tschannen's [*A Fix for Softmax and Cross-Entropy*](https://arxiv.org/abs/2610.31642v3). Figure 1(a) shows Softmax Collapse, where the standard cross-entropy gradient for the correct class rounds to zero as its logit becomes dominant. Figure 1(b) shows Softmax Cancellation, where the standard gradient loses accuracy as student logits approach teacher logits.

My first coding milestone is to implement standard and corrected hard-target cross-entropy in JAX and generate a float32 version of Figure 1(a). I will sweep the logit margin on synthetic inputs, plot the magnitude of the correct-class gradient, and check whether the other gradients remain nonzero after that gradient rounds to zero. For Figure 1(b), I will implement the corrected soft-target gradient and compare it with the standard gradient and a float64 reference as I shrink a perturbation to one student logit.

For the extension, I will use teacher logits `[2, 1, 0]` as the source of the target probabilities and student logits `[2, 1 + δ, 0]` as the prediction. A shared offset leaves both softmax distributions unchanged in exact arithmetic. For example, adding 65,536 to every logit can cause a difference of $2^{-10}$ to disappear when the logits are rounded to float32. I will test whether centering preserves the difference.

I will vary the offset and the size of the difference, then run both the standard and corrected losses on centered and uncentered inputs. The difference remaining after conversion measures the effect of centering. Comparing the gradients against float64 references computed from the original and rounded logits shows how much error comes from input rounding and how much comes from the loss calculation.

## FP2

### Coding milestone achieved

I completed the coding milestone in FP1 by implementing standard and corrected hard-target cross-entropy in JAX and reproducing Figure 1(a) in float32. I also implemented the soft-target comparison for Figure 1(b) and ran the centering extension. All three experiments generate figures and CSV files from the saved scripts.

### Experiments and preliminary results

- **Figure 1(a).** I swept 901 logit margins from 0 to 45. The standard target gradient first rounded to zero at the sampled margin $m=16.65$. The corrected gradient remained nonzero throughout the sweep. [Experiment notes](notes/figure1a.md)
- **Figure 1(b).** I reduced the difference between teacher and student logits. In the CPU run, the standard gradient norm plateaued near $2.97\times10^{-9}$, while the corrected gradient followed the float64 reference and returned exactly zero when the logits matched. [Experiment notes](notes/figure1b.md)
- **Centering extension.** I tested 252 combinations of offset, perturbation, cast strategy, and loss. At an offset of 65,536, subtracting the offset before conversion increased the number of retained logit differences from 4 to 20 out of 21. For the centered difference $\delta=2^{-23}$, the relative gradient error was 158% with the standard loss and $4.50\times10^{-8}$ with the corrected loss. [Experiment notes](notes/centering_experiment.md)

### Additional planned experiments

The FP1 experiment plan is complete. Before finalizing the report, I will rerun the centering cases at $\delta=2^{-23}$ and $2^{-24}$ and check the stored float32 logits and gradients against the float64 reference.

### Report and presentation timeline

1. In the first work session after FP2, finish the boundary check and draft the Methods and Results sections using the experiment notes and figures.
2. In the next work session, complete the written report, including the conclusions, bibliography, and team contributions, and cross-check the reported values against the CSV files.
3. Before the final exam slot, finish the presentation or poster and rehearse how to explain the two numerical failures and the centering result.

## Reproducing the report figures

Run the following commands from the repository root in a Python 3.12 environment. The reported results used Python 3.12.10 and JAX on CPU.

```sh
python -m pip install jax==0.12.1 numpy==2.5.5 matplotlib==3.11.2
python scripts/figure1a_m18.py
python scripts/figure1a.py
python scripts/figure1b.py
python scripts/centering_experiment.py
python scripts/report_figures.py
```

The first script prints both gradient components at a margin of 18. The next three regenerate the CSV files in `data/` and individual plots in `figures/`. To redraw both figures in [the report](output/report.md) from the saved CSV files, run only `python scripts/report_figures.py`. [Figure 1](figures/softmax_reproduction.png) combines the two reproductions. [Figure 2](figures/figure2_combined.png) aligns input retention and gradient error on a shared horizontal axis and is also available as an [SVG](figures/figure2_combined.svg).
