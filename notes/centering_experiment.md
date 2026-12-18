# Centering before float32 conversion experiment notes

This extension tests how subtracting a common logit offset before converting to float32 affects the input differences and gradients in the Figure 1(b) setup. A common shift leaves softmax probabilities unchanged in exact arithmetic. A large shift increases float32 spacing, so converting the shifted values can round a small difference to zero.

## Experimental setup

- Start in float64 with teacher logits [2, 1, 0] and student logits [2, 1 + δ, 0]. Test $\delta=2^{-k}$ for integer $k$ from 4 through 24.
- Add the same offset $c\in\{0,256,65536\}$ to every logit in both vectors. For the direct cast, convert the shifted vectors to float32. For the centered cast, subtract the known offset $c$ in float64 immediately before conversion.
- Evaluate both soft-target losses from the [Figure 1(b) reproduction](figure1b.md) on each input pair. The sweep contains 252 combinations of offset, perturbation, cast strategy, and loss.
- Record the actual difference in the second logit after conversion. Compare the computed gradient with two float64 references using the same single-logit formula.
- Use Python 3.12.10, JAX 0.12.1 on CPU, and Matplotlib 3.11.2.

## Gradient error measurements

Let $g_{\mathrm{original}}$ be the reference from the original float64 logits, $g_{\mathrm{rounded}}$ be the reference evaluated in float64 on the actual rounded logits, and $g_{\mathrm{computed}}$ be the gradient from the float32 loss. All three CSV error columns use $\lVert g_{\mathrm{original}}\rVert_2$ as the denominator.

$$
\begin{aligned}
E_{\mathrm{input}} &=
\frac{\lVert g_{\mathrm{rounded}}-g_{\mathrm{original}}\rVert_2}{\lVert g_{\mathrm{original}}\rVert_2},\\
E_{\mathrm{loss}} &=
\frac{\lVert g_{\mathrm{computed}}-g_{\mathrm{rounded}}\rVert_2}{\lVert g_{\mathrm{original}}\rVert_2},\\
E_{\mathrm{total}} &=
\frac{\lVert g_{\mathrm{computed}}-g_{\mathrm{original}}\rVert_2}{\lVert g_{\mathrm{original}}\rVert_2}.
\end{aligned}
$$

## Observed results

| Common offset | Direct cast, count and smallest retained $\delta$ | Centered cast, count and smallest retained $\delta$ |
| --- | ---: | ---: |
| $0$ | 20/21, $2^{-23}$ | 20/21, $2^{-23}$ |
| $256$ | 12/21, $2^{-15}$ | 20/21, $2^{-23}$ |
| $65536$ | 4/21, $2^{-7}$ | 20/21, $2^{-23}$ |

After centering, the second teacher logit was 1 for each offset. The smallest tested difference, $2^{-24}$, is half the float32 spacing above 1, so the round-to-nearest, ties-to-even rule rounded the student value back to 1.

At $c=65536$ and $\delta=2^{-23}$, the direct cast erased the input difference. Centering retained the full difference. With this retained input, the relative total gradient error was $1.58$ (158%) for the standard loss and $4.50\times10^{-8}$ for the corrected loss. Across all cases with intact inputs, the corrected loss's maximum relative error was $1.24\times10^{-7}$. When the cast made teacher and student identical, the corrected gradient was zero and its relative total error was 1.

[Figure 2](../figures/figure2_combined.png) aligns both panels by the intended change in the second logit. Panel (a) shows all offset conditions, with the identical centered rows represented by one row. Panel (b) shows the four loss and cast combinations at $c=65536$. The CSV records all 252 combinations.

[Experiment code](../scripts/centering_experiment.py) · [Results CSV](../data/centering_experiment.csv) · [Retention figure](../figures/centering_experiment_retention.png) · [Gradient error figure](../figures/centering_experiment_gradient_error.png)
