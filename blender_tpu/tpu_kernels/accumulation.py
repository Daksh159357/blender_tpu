"""Kahan-compensated FP32 sums: error stays bounded as sample counts grow."""
import jax.numpy as jnp


def init(shape):
    return jnp.zeros(shape, jnp.float32), jnp.zeros(shape, jnp.float32)


def add(state, x):
    total, comp = state
    y = x - comp
    t = total + y
    return t, (t - total) - y
