"""Custom Keras layers that must be importable on BOTH machines (the Linux agents
load SDF-MTL models trained on Windows), plus `auto_config`, which lets every
custom layer be saved and reloaded in Keras 2 (TF 2.10 on Windows GPU) and Keras 3."""
import functools
import inspect

import tensorflow as tf


def auto_config(cls):
    """Record a layer's constructor arguments and expose them through get_config,
    so full-model saving works for layers with their own __init__ arguments."""
    orig = cls.__init__
    sig = inspect.signature(orig)
    plain = [p.name for p in sig.parameters.values()
             if p.name != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)]

    @functools.wraps(orig)
    def __init__(self, *args, **kwargs):
        bound = sig.bind(self, *args, **kwargs)
        bound.apply_defaults()
        self._init_args = {k: bound.arguments[k] for k in plain}
        orig(self, *args, **kwargs)

    def get_config(self):
        cfg = tf.keras.layers.Layer.get_config(self)
        cfg.update(getattr(self, "_init_args", {}))
        return cfg

    cls.__init__ = __init__
    cls.get_config = get_config
    return tf.keras.utils.register_keras_serializable(package="edge_slice")(cls)


@auto_config
class Monotone(tf.keras.layers.Layer):
    """Non-crossing quantiles: first output is the lowest quantile, the rest add softplus steps."""

    def call(self, r):
        base = r[:, :1]
        return tf.concat([base, base + tf.cumsum(tf.nn.softplus(r[:, 1:]), axis=1)], axis=1)
