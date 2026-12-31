"""An observation's numbers as pairs of whole numbers, and the one division that makes them floats.

Every element of an observation and of the critic's state is a numerator and a denominator, each
a 32-bit int; a clamp or a scale is applied to the integers. A learner reads the floats, each the
numerator over the denominator, both made floats and divided once (floats). The pairs are compared
with the game's exactly, and the floats are then the game's to the bit.

A pair is (num, den), two int arrays of one shape, or shapes that broadcast to one.
"""
import jax.numpy as jnp

from . import step

I32 = jnp.int32


def put(n, d):
    """n over d, d > 0."""
    n, d = jnp.asarray(n, I32), jnp.asarray(d, I32)
    shape = jnp.broadcast_shapes(n.shape, d.shape)
    return jnp.broadcast_to(n, shape), jnp.broadcast_to(d, shape)


def whole(n):
    """n, whole."""
    return put(n, 1)


def flag(b):
    """1 where b holds, else 0."""
    return put(jnp.asarray(b).astype(I32), 1)


def zero(shape=()):
    """0."""
    return put(jnp.zeros(shape, I32), 1)


def share(v, most):
    """v of its most, 0 where there is no most (health of its most)."""
    has = most > 0
    return put(jnp.where(has, v, 0), jnp.where(has, most, 1))


def capped(v, k):
    """v over k, at most 1."""
    return put(jnp.minimum(v, k), k)


def clamped(v, k):
    """v over k, held to [0, 1]."""
    return put(jnp.clip(v, 0, k), k)


def gated(shown, elements):
    """The elements where shown holds, else 0 over 1: a reveal group withheld."""
    return [put(jnp.where(shown, n, 0), jnp.where(shown, d, 1)) for n, d in elements]


def pixel(k, fixed):
    """A position's pixel from its fixed-point value: the step's rule (step.pixel), k a static part."""
    return step.pixel(k, fixed)


def beside(elements):
    """Pairs of one shape [..., n] as one of [..., n * their count]: each one's first number in the
    list's order, then each one's second."""
    num, den = stack(elements)
    flat = num.shape[:-2] + (num.shape[-2] * num.shape[-1],)
    return num.reshape(flat), den.reshape(flat)


def lay(elements, shape):
    """A list of pairs in order as two arrays [*shape, numbers]. A pair of `shape`, or one that
    broadcasts to it, is one number; a pair with an axis more is that many, a field of many values
    written whole: the compiled program then holds one part for it and not one for each number."""
    parts, ones = [], []
    for n, d in list(elements) + [(None, None)]:
        if n is not None and n.ndim <= len(shape):
            ones.append((n, d))
            continue
        if ones:
            parts.append(stack(ones, shape))
            ones = []
        if n is not None:
            whole = tuple(shape) + n.shape[-1:]
            parts.append((jnp.broadcast_to(n, whole), jnp.broadcast_to(d, whole)))
    return jnp.concatenate([n for n, _ in parts], axis=-1), jnp.concatenate([d for _, d in parts], axis=-1)


def stack(elements, shape=()):
    """A list of pairs as two arrays, the elements on the last axis, each of `shape` at least."""
    shape = jnp.broadcast_shapes(shape, *(n.shape for n, _ in elements))
    num = jnp.stack([jnp.broadcast_to(n, shape) for n, _ in elements], axis=-1)
    den = jnp.stack([jnp.broadcast_to(d, shape) for _, d in elements], axis=-1)
    return num, den
