"""Compare float32 cross-entropy gradients at m=18 for two classes.

OpenAI Codex wrote this example following equations (6) and (7) of Barron et al.
https://arxiv.org/abs/2610.31642v3
"""

import jax
import jax.numpy as jnp


def standard_loss(logits):
    """Return the usual cross-entropy when class 0 is the target."""
    return -jax.nn.log_softmax(logits)[0]


def corrected_loss(logits):
    """Compute the same loss from the logit difference."""
    return jax.nn.softplus(logits[1] - logits[0])


def main():
    logits = jnp.array([18.0, 0.0], dtype=jnp.float32)
    print("float32 logits = [18, 0], target class = 0, margin = 18")

    for label, loss in (("Standard", standard_loss), ("Corrected", corrected_loss)):
        # gradient = jax.grad(loss)(logits)
        gradient_function = jax.grad(loss) # create derivative
        gradient = gradient_function(logits) # calculate gradient
        print(
            f"{label:9} target={gradient[0]:+.9e}  "
            f"other={gradient[1]:+.9e}  sum={gradient.sum():+.9e}"
        )


if __name__ == "__main__":
    main()
