# Floating-Point Stability of Softmax Cross-Entropy

Aaron Shin  
COMP364 Final Project | Dickinson College

**Abstract.** Softmax and cross-entropy are fundamental operations in neural network classification, yet floating-point rounding can introduce errors in the gradients computed during backpropagation. This project reproduces two numerical problems identified by Barron et al. (2026), Softmax Collapse and Softmax Cancellation, and evaluates their proposed corrections using float32 arithmetic. The corrections preserved small gradients for distinct inputs and eliminated the residual gradient when teacher and student logits matched exactly. An additional experiment investigates how converting logits to lower precision can erase small input differences before the loss is evaluated. At the largest tested offset, centering the logits before conversion increased the number of preserved differences from 4 to 20 out of 21. These findings demonstrate that accurate gradient computation depends on both the numerical stability of the loss function and the precision of its inputs.

## 1 Introduction

While we were studying softmax and cross-entropy in COMP364, Barron et al. (2026) reported two rounding problems in widely used implementations of these operations. One of their findings puzzled me. How could a student model match its teacher exactly and still receive a gradient telling it to change?

A classifier assigns each class a score called a *logit*. Softmax turns those scores into probabilities. A *hard target* assigns probability 1 to the correct class. In knowledge distillation, a student learns from a teacher's predicted probability distribution, a *soft target*. In both settings, the cross-entropy gradient tells us how the loss changes as each logit changes.

I reproduced the two effects shown in [Figure 1](https://arxiv.org/html/2610.31642v3#S1.F1) of Barron et al. (2026). *Softmax Collapse* occurs when a model is so confident in the correct class that the small gradient for that class rounds to zero. *Softmax Cancellation* occurs when rounding obscures the small differences between the student's and teacher's probabilities. It can leave a nonzero gradient even when their logits match exactly.

My extension examines an earlier step. Both corrections depend on differences between logits. What happens if converting the logits to float32 erases those differences before the loss function receives them? I tested whether subtracting a shared offset before conversion could preserve the differences and how that affected the accuracy of each gradient.

## 2 Experimental Setup

I used synthetic logits to vary one quantity at a time without training a network. In all three experiments, the standard and corrected implementations computed the loss and its gradient in float32. For the soft-target experiments, I computed reference gradients in float64 using an [analytical formula](https://github.com/aaronshin43/comp364-final-project/blob/b1176b472d9c8ba09d75e58a281b0d8a0b4263c2/figure1b.py#L56-L64) for a change to a single logit, as described in the [experiment notes](https://github.com/aaronshin43/comp364-final-project/blob/main/notes/figure1b.md). I also constructed the extension inputs in float64 to control when rounding to float32 occurred.

**Measuring accuracy.** I measured a gradient's size by its Euclidean norm, $\|g\|_2=\sqrt{\sum_i g_i^2}$. To measure error, I first subtracted the reference vector from the computed vector and then took the norm of that difference. Dividing by the reference norm gives the relative error. For the exact match in Section 3.2, the reference gradient was zero, so I reported the computed gradient norm directly.

**Implementation.** I ran the experiments on a CPU with Python 3.12.10, JAX 0.12.1, and NumPy 2.5.5. I used JAX's automatic differentiation to obtain gradients with respect to the logits. For the soft-target comparisons, I used the same batching and just-in-time (JIT) compilation settings for both methods.

## 3 Reproduction of the Original Study

### 3.1 Softmax Collapse

**Experimental design.** For the two-class input $(z_0,z_1)=(m,0)$, the first class was the target. The margin $m=z_0-z_1$ ranged from 0 to 45 in steps of 0.05, giving 901 samples. As the margin grows, the predicted probability of the target class approaches 1.

**Gradient computation.** The standard loss used JAX log-softmax. The corrected loss used the equivalent two-class form from Barron et al. (2026, [Eq. 6](https://arxiv.org/html/2610.31642v3#S2.E6)).

$$
L=-\ln\left(\frac{e^{z_0}}{e^{z_0}+e^{z_1}}\right)=\ln(1+e^{-m})=\operatorname{softplus}(-m).
$$

The two expressions for the target derivative agree in exact arithmetic (Barron et al., 2026, [Eq. 7](https://arxiv.org/html/2610.31642v3#S2.E7)).

$$
g_{0,\mathrm{standard}}=\frac{1}{1+e^{-m}}-1,\qquad g_{0,\mathrm{corrected}}=-\frac{e^{-m}}{1+e^{-m}}.
$$

If $1+e^{-m}$ rounds to 1, the standard expression gives zero. The corrected expression still has $e^{-m}$ in the numerator. I recorded the first zero and checked both gradient components at $m=18$.

**Results.** The spacing immediately above 1 in float32 is $2^{-23}$ (Oracle, n.d.). When $e^{-m}$ falls below half that spacing, adding it to 1 rounds the sum back to 1. The predicted boundary is

$$
e^{-m}=2^{-24}\quad\Longrightarrow\quad m=24\ln 2\approx16.6355.
$$

The standard target gradient was nonzero at $m=16.60$ and first reached zero at $m=16.65$, the first sample above the predicted boundary ([Figure 1a](#fig-1)). This agrees with the paper's estimate of 16.6. The corrected gradient stayed nonzero throughout the sweep, reaching a magnitude of $2.86\times10^{-20}$ at $m=45$.

At $m=18$, the two gradient vectors show which component disappeared.

$$
g_{\mathrm{standard}}\approx(0,1.52\times10^{-8}),\qquad g_{\mathrm{corrected}}\approx(-1.52\times10^{-8},1.52\times10^{-8}).
$$

Adding the same amount to both logits leaves the loss unchanged, so the two derivatives should sum to zero. Only the corrected vector passes this check. The surviving second component shows that float32 could represent a derivative of this size.

<a name="fig-1"></a>

![Two panels showing where the standard target gradient vanishes and where the standard student gradient stops shrinking.](../figures/softmax_reproduction.png)

*Figure 1. Reproduction of the two float32 failure modes in Barron et al. (2026). (a) The dotted line marks the first sampled zero. (b) The corrected gradient follows the float64 reference as the logit distance decreases. Zero values are omitted from the logarithmic axes.*

### 3.2 Softmax Cancellation

**Experimental design.** I fixed the teacher logits at $z_T=(2,1,0)$ and used student logits $z_S=(2,1,\delta)$. I tested an exact match ($\delta=0$) and 133 positive values of $\delta$ spaced logarithmically from $10^{-12}$ to $10^{-1}$. I varied the third logit because its initial value of zero allowed even the smallest change to survive conversion to float32.

**Gradient computation.** Let $p_i$ and $q_i$ denote the teacher's and student's probabilities for class $i$, respectively. The soft-target cross-entropy loss and its gradient with respect to the student's logits are

$$
L=-\sum_i p_i\ln q_i,\qquad g_i=q_i-p_i.
$$

The standard implementation uses JAX softmax to compute the teacher probabilities and differentiates the loss through JAX log-softmax on the student logits. When the two distributions are nearly identical, rounding can obscure their small differences.

To avoid subtracting nearly equal probabilities, I used [Equation (9)](https://arxiv.org/html/2610.31642v3#S3.E9) from Barron et al. (2026, p. 4) to compute $q_i-p_i$ from the logit differences. I centered these differences by subtracting their average, weighted by the teacher probabilities.

$$
\Delta_i=z_{S,i}-z_{T,i},\qquad d_i=\Delta_i-\sum_j p_j\Delta_j.
$$

Centering removes a shift shared by all classes, leaving only the changes that affect their relative probabilities. Since changing one logit affects every class through the shared softmax denominator, the correction accounts for this denominator in the log probability ratio $s_i=\ln(q_i/p_i)$.

$$
s_i=d_i-\operatorname{log1p}\left(\sum_j p_j\operatorname{expm1}(d_j)\right).
$$

The sum inside `log1p` measures how much the new denominator changes relative to the old one after centering. The functions `log1p(x)` and `expm1(x)` evaluate $\ln(1+x)$ and $e^x-1$ accurately for small $x$. For example, adding $10^{-10}$ to 1 in float32 gives 1, so taking the logarithm afterward gives zero. Calling `log1p` on $10^{-10}$ gives approximately $10^{-10}$.

Since $e^{s_i}=q_i/p_i$, multiplying the small relative change by $p_i$ gives the probability difference.

$$
g_i=p_i(e^{s_i}-1)=p_i\operatorname{expm1}(s_i).
$$

The implementation also adjusts for rounding errors so the gradient components sum to zero up to floating-point precision. It uses `jax.lax.stop_gradient` to supply this gradient during backpropagation while preserving the forward loss value (JAX Authors, n.d.).

**Results.** At $\delta=0$, the teacher and student logits were identical, so the expected gradient was zero. The corrected implementation returned exactly zero, while the standard implementation produced a gradient norm of $2.97\times10^{-9}$. [Figure 1b](#fig-1) omits this case because its logarithmic axis cannot show a logit distance of zero.

The teacher's forward softmax and the student's backward log-softmax can evaluate the same probabilities through different sequences of operations (Barron et al., 2026, [Section 3](https://arxiv.org/html/2610.31642v3#S3)). The resulting rounding differences can leave a residual gradient even when the logits match.

[Figure 1b](#fig-1) shows that the standard norm leveled off near this residual in my CPU and JIT configuration. At a logit distance of about $10^{-12}$, the corrected and reference norms were both $1.04\times10^{-13}$ to three significant figures. The standard norm was about 29,000 times as large. Across the 133 positive distances, the corrected gradient vector's maximum relative error was $1.89\times10^{-7}$.

## 4 Extension — Centering Before Float32 Conversion

### 4.1 Method

**Experimental design.** In Section 3.2, every perturbation survived conversion to float32. To test when conversion would erase a perturbation, I applied $\delta$ to the second logit and added a common offset $c$ to both vectors.

$$
z_T=(2+c,1+c,c),\qquad z_S=(2+c,1+c+\delta,c).
$$

A common offset leaves the exact softmax probabilities unchanged. I tested three offsets (0, 256, and 65,536), each with 21 perturbations $\delta=2^{-k}$ for integers $k$ from 4 to 24. At each larger offset, the spacing between neighboring float32 values increased.

**Conversion strategies.** I constructed the shifted inputs in float64. For *direct conversion*, I cast them immediately to float32. For *centering*, I subtracted the known offset in float64 before casting the logits to float32. This differs from [Equation (9)](https://arxiv.org/html/2610.31642v3#S3.E9), which centers the logit differences after the loss function receives its inputs.

I measured how much of each perturbation survived conversion and evaluated both loss implementations under each strategy, for a total of 252 combinations.

**Error measurement.** To separate errors from input conversion and gradient computation, I calculated two reference gradients in float64, one for the original inputs and one for the rounded inputs. I normalized all three error measures by the norm of the original reference gradient.

*Input error* measures the distance between the two references. *Calculation error* measures the distance from the computed gradient to the rounded-input reference. *Total error* measures the distance from the computed gradient to the original-input reference.

### 4.2 Results and Analysis

For offsets of 0, 256, and 65,536, the smallest changes preserved by direct conversion were $2^{-23}$, $2^{-15}$, and $2^{-7}$, respectively ([Figure 2a](#fig-2)). At the largest offset, centering increased the number of retained changes from 4 to 20 out of 21. The last change, $2^{-24}$, put the centered student value halfway between 1 and the next float32 number. Rounding to the nearest value with ties to even returned 1 (Oracle, n.d.).

[Figure 2b](#fig-2) shows the total relative error for both loss implementations at $c=65{,}536$. For each loss, the curves for direct conversion and centering coincide through $\delta=2^{-7}$. At $2^{-8}$, direct conversion first erased the difference and both dashed curves jumped to a relative error near 1. Across all offsets and strategies, the corrected method's largest relative error when the difference survived exactly was $1.24\times10^{-7}$.

At $\delta=2^{-23}$, centering preserved the entire perturbation, yet the two solid curves are far apart. [Table 1](#tab-1) breaks down the total errors plotted at this point to show where the two methods differ.

<a name="fig-2"></a>

![Input retention and gradient error on a shared axis. At offset 65,536, direct conversion loses the change at 2⁻⁸, while centering preserves changes through 2⁻²³.](../figures/figure2_combined.png)

*Figure 2. Effect of centering before float32 conversion. Each column represents the same change in both panels, decreasing from left to right. (a) The centered results were identical at all three offsets. (b) At $c=65{,}536$, dashed lines show direct conversion and solid lines show centering. The shaded regions mark where one or both strategies lost the change. The labels give the two centered errors at $\delta=2^{-23}$.*

<a name="tab-1"></a>

*Table 1. Input rounding, gradient calculation, and total relative errors at $c=65{,}536$ for the smallest change preserved by centering ($\delta=2^{-23}$). All three errors use the original reference norm.*

| Conversion | Loss | Input error | Calculation error | Total error |
| --- | --- | ---: | ---: | ---: |
| Direct | Standard | 1 | 0.101 | 0.996 |
| Direct | Corrected | 1 | 0 | 1 |
| Centered | Standard | 0 | 1.58 | 1.58 |
| Centered | Corrected | 0 | $4.50\times10^{-8}$ | $4.50\times10^{-8}$ |

The middle two rows of [Table 1](#tab-1) isolate the two sources of error. With direct conversion, the corrected method returned zero. This was the correct gradient for the rounded inputs, but the entire original gradient was lost. With centering, the standard method received the full perturbation and still suffered from Softmax Cancellation.

In this example, centering alone increased the standard method's total relative error from 0.996 to 1.58 (158%). The smaller error in the first row reflects partial cancellation between the input and calculation error vectors. Combining centering with the corrected method reduced the total relative error to $4.50\times10^{-8}$.

## 5 Conclusions

The two reproductions showed opposite symptoms of rounding. At high confidence, the standard calculation lost a real derivative. At an exact teacher–student match, it produced a gradient where none should exist. In distillation, that residual could move a student away from a teacher it already matches, an effect Barron et al. (2026, [Figure 7](https://arxiv.org/html/2610.31642v3#S7.F7)) investigated during training.

The extension showed why a zero gradient can have two meanings. When the original logits matched, zero was the desired result. When conversion made different logits identical, the same zero hid a real difference. Checking the gradient against both the original and rounded inputs distinguished these cases.

These experiments used synthetic logits on one CPU and measured gradients directly. They do not establish how often either problem affects training accuracy. Centering also assumed access to higher-precision logits and a known offset. A useful next test would subtract the largest logit before conversion, which would avoid needing to know the offset.

Reliable gradients required preserving the small differences between logits during conversion and accurately computing how those differences changed the class probabilities.

## 6 Bibliography

Barron, J. T., Gnanapragasam, D., & Tschannen, M. (2026). *A fix for softmax and cross-entropy*. arXiv preprint. [arXiv:2610.31642v3](https://arxiv.org/abs/2610.31642v3)

JAX Authors. (n.d.). *jax.lax.stop_gradient*. [JAX documentation](https://docs.jax.dev/en/latest/_autosummary/jax.lax.stop_gradient.html)

Oracle. (n.d.). *IEEE arithmetic*. Numerical Computation Guide, Chapter 2. [Oracle documentation](https://docs.oracle.com/cd/E19957-01/806-3568/ncg_math.html)

## 7 Contributions of Team Members

I completed this project individually with assistance from OpenAI Codex. The table summarizes how I spent my 11 hours and how Codex assisted with each task.

| Task | Student contribution (Aaron Shin) | AI assistance (OpenAI Codex) | Hours |
| --- | --- | --- | ---: |
| Planning and paper study | Chose the paper after studying softmax and cross-entropy in class. Examined both failure modes and their corrections. | Explained the derivations and suggested centering before float32 conversion as an extension. | 2 |
| Softmax Collapse [Figure 1(a)](#fig-1) | Reviewed the two-class example, separated the differentiation steps, and chose which gradients to compare. | Implemented the losses and margin sweep, exported the data, and plotted the gradients. | 1.5 |
| Softmax Cancellation [Figure 1(b)](#fig-1) | Examined how the gradient norm changed as the student logits approached the teacher logits, including at an exact match. | Implemented the soft-target losses and float64 reference, ran the sweep, and plotted the results. | 1.5 |
| Centering experiment | Chose the extension and examined how conversion order affected gap retention and gradient accuracy. | Implemented and ran all 252 cases and checked the input, calculation, and total errors. | 1 |
| Documentation, figures, and report | Reviewed the mathematical explanations and results. Compared figure layouts and chose to align the two panels of Figure 2 by logit gap. | Drafted the README, experiment notes, and report. Revised the figures and text based on feedback and formatted the PDF. | 3 |
| Research poster | Chose Softmax Cancellation as background, made the centering experiment the focus, and refined the layout and error table. | Drafted the poster text, built the interactive HTML charts and table, and tested them against the CSV data. | 2 |
| **Total** | | | **11** |
