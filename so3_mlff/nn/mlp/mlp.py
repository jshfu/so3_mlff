"""Dense layers used by SO3Former filters and self-interaction."""

from collections.abc import Callable, Sequence

import flax.linen as nn
from flax.linen.linear import default_kernel_init


class MLP(nn.Module):
    features: Sequence[int]
    activation_fn: Callable = lambda value: value
    use_bias: bool = True
    activation_on_last: bool = False
    kernel_init: Callable = default_kernel_init

    @nn.compact
    def __call__(self, inputs, update_stats=False):
        del update_stats
        value = inputs
        for index, width in enumerate(self.features):
            value = nn.Dense(
                width,
                use_bias=self.use_bias,
                kernel_init=self.kernel_init,
                name=f"layers_{index}",
            )(value)
            if self.activation_fn is not None and (
                self.activation_on_last or index < len(self.features) - 1
            ):
                value = self.activation_fn(value)
        return value
