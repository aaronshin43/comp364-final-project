# Figure 1(b) experiment notes

This experiment reproduces Softmax Cancellation in float32 using synthetic teacher and student logits for three classes. It follows Figure 1(b) and the soft-target cross-entropy derivation in Section 3 of Barron, Gnanapragasam, and Tschannen. [A Fix for Softmax and Cross-Entropy, arXiv v3](https://arxiv.org/html/2610.31642v3#S3)

## Experimental setup

- Fix the teacher logits at [2, 1, 0] and use student logits [2, 1, δ]. The teacher's softmax probabilities are the soft targets.
- Use 133 positive perturbations, logarithmically spaced from $10^{-12}$ to $10^{-1}$, and a separate exact match at $\delta=0$. Putting the perturbation on the zero logit preserves the tested differences in float32.
- Use JAX automatic differentiation with respect to the student logits. Apply the same batching and JIT compilation to both implementations.
- Plot the student gradient norm $\lVert g\rVert_2=\sqrt{g_0^2+g_1^2+g_2^2}$ against the actual logit distance $\lVert z_S-z_T\rVert_2$ on log–log axes. The CSV includes the exact-match row and the L2 errors against the float64 reference.
- Use Python 3.12.10, JAX 0.12.1 on CPU, and Matplotlib 3.11.2.

## Standard and corrected calculations

Let $p=\operatorname{softmax}(z_T)$ and $q=\operatorname{softmax}(z_S)$. The soft-target loss is $-\sum_i p_i\ln q_i$, with exact student gradient $g=q-p$. The standard code obtains the teacher probabilities with JAX softmax and differentiates the student's JAX log-softmax. When the distributions approach each other, the small probability difference becomes comparable to rounding error in those paths.

The corrected calculation starts with $\Delta=z_S-z_T$. Equation (9) centers $\Delta$ under $p$ and computes the log probability ratio $s_i=\ln(q_i/p_i)$ using log1p. It evaluates the small difference as $p_i\operatorname{expm1}(s_i)$, where expm1 accurately evaluates $e^{s_i}-1$ near zero. The implementation supplies this corrected gradient, with the paper's zero-sum adjustment, via JAX stop_gradient. The float64 reference uses the exact formula for changing one logit, also evaluated with expm1. [Paper equation (9)](https://arxiv.org/html/2610.31642v3#S3)

## Observed results

| Logit distance | Standard gradient norm | Corrected gradient norm | Float64 reference norm |
| --- | ---: | ---: | ---: |
| $0$ | $2.97\times10^{-9}$ | $0$ | $0$ |
| $\approx 10^{-12}$ | $2.97\times10^{-9}$ | $1.0385\times10^{-13}$ | $1.0385\times10^{-13}$ |

The standard norm plateaued near $2.97\times10^{-9}$ for the smallest tested distances in this CPU/JIT run. The corrected gradient continued to shrink with the input distance. Across the positive distances, its maximum relative L2 error against the float64 gradient vector was $1.89\times10^{-7}$. The measured standard residual is specific to the execution configuration.

[Experiment code](../figure1b.py) · [Gradient CSV](../figure1b.csv) · [Generated figure](../figure1b.png)
