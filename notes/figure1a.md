# Figure 1(a) experiment notes

This is the float32 reproduction of Softmax Collapse using synthetic inputs for two classes. It follows Figure 1(a) and the hard-target cross-entropy derivation in Sections 1–2 of Barron, Gnanapragasam, and Tschannen. [A Fix for Softmax and Cross-Entropy, arXiv v3](https://arxiv.org/html/2610.31642v3#S1)

## Experimental setup

- Use logits `[m, 0]` and set the target to class `0`. With one non-target class, the paper's margin is $z_0-z_1=m$.
- Sample 901 margins from 0 through 45 at intervals of 0.05. Store the logits as float32 and reuse the same inputs for both losses.
- Differentiate each loss with respect to both logits using `jax.grad`. Use `jax.vmap` to apply that calculation to each input in the sweep. Plot the magnitude of the target gradient, $|g_0|$, against $m$ on a base-10 logarithmic y-axis.
- Record signed target gradients and magnitudes in the CSV. Keep exact zeros in the data and mark the first sampled zero with a vertical line on the graph, where the logarithmic y-axis can only display positive values.
- Execution environment used for these results was Python 3.12.10, JAX 0.12.1 (CPU), and Matplotlib 3.11.2.

## Standard and corrected calculations

The standard implementation uses `-jax.nn.log_softmax(logits)[0]`. The corrected implementation uses `jax.nn.softplus(logits[1] - logits[0])`, the two-class form of the paper's corrected hard-target loss. Here $\ln$ is the natural logarithm. [Paper equations (3), (6), and (7)](https://arxiv.org/html/2610.31642v3#S2)

$$
L = -\ln\!\left(\frac{e^{z_0}}{e^{z_0}+e^{z_1}}\right)
  = \ln(1+e^{z_1-z_0})
  = \operatorname{softplus}(-m).
$$

Both losses and their derivatives agree in exact arithmetic. The two ways of evaluating the target derivative are

$$
g_{0,\mathrm{standard}}=\frac{1}{1+e^{-m}}-1,
\qquad
g_{0,\mathrm{corrected}}=-\frac{e^{-m}}{1+e^{-m}}.
$$

In float32, the spacing immediately above 1 is $2^{-23}$. When $e^{-m}$ falls below half that spacing, adding it to 1 rounds the denominator to 1. In the standard calculation, the target derivative then evaluates to $1-1=0$. The corrected derivative keeps $e^{-m}$ in the numerator, where the small value remains representable. The rounding argument predicts a boundary near $24\ln 2 \approx 16.64$. [Paper §2](https://arxiv.org/html/2610.31642v3#S2)

## Observed results

| Implementation at $m=18$ | Target gradient | Non-target gradient | Sum |
| --- | ---: | ---: | ---: |
| Standard | 0 | $+1.523\times10^{-8}$ | $+1.523\times10^{-8}$ |
| Corrected | $-1.523\times10^{-8}$ | $+1.523\times10^{-8}$ | 0 |

The standard target gradient first reached zero at the sampled margin $m=16.65$. The corrected gradient remained nonzero at every sampled margin and had magnitude $2.8625\times10^{-20}$ at $m=45$. At $m=18$, the corrected gradient sum is zero, as expected because adding the same constant to both logits leaves the loss unchanged.

[Two-class example](../scripts/figure1a_m18.py) · [Sweep and plotting code](../scripts/figure1a.py) · [Gradient CSV](../data/figure1a.csv) · [Generated figure](../figures/figure1a.png)
