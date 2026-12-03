# Numerical Stability of Softmax and Cross-Entropy

## FP1

This project will reproduce the two numerical failures in Figure 1 of Barron, Gnanapragasam, and Tschannen's [*A Fix for Softmax and Cross-Entropy*](https://arxiv.org/abs/2610.31642v3). Figure 1(a) shows Softmax Collapse, where the standard cross-entropy gradient for the correct class rounds to zero as its logit becomes dominant. Figure 1(b) shows Softmax Cancellation, where the standard gradient loses accuracy as student logits approach teacher logits.

My first coding milestone is to implement standard and corrected hard-target cross-entropy in JAX and generate a float32 version of Figure 1(a). I will sweep the logit margin on synthetic inputs, plot the magnitude of the correct-class gradient, and check whether the other gradients remain nonzero after that gradient rounds to zero. For Figure 1(b), I will implement the corrected soft-target gradient and compare it with the standard gradient and a float64 reference as I shrink a perturbation to one student logit.

For the extension, I will use teacher logits `[2, 1, 0]` as the source of the target probabilities and student logits `[2, 1 + δ, 0]` as the prediction. A shared offset leaves both softmax distributions unchanged in exact arithmetic. For example, adding 65,536 to every logit can cause a difference of $2^{-10}$ to disappear when the logits are rounded to float32. I will test whether centering preserves the difference.

I will vary the offset and the size of the difference, then run both the standard and corrected losses on centered and uncentered inputs. The difference remaining after conversion measures the effect of centering. Comparing the gradients against float64 references computed from the original and rounded logits shows how much error comes from input rounding and how much comes from the loss calculation.
