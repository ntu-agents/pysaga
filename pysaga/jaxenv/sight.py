"""Line of sight: whether every cell a straight march from one pixel to another passes can be seen through.

The march samples k = 1 .. steps, where steps is the longer axis's length, sample k at
a + d * k / steps cut toward zero: the line is clear where every sample's cell is viewable, and
beyond the map's edge nothing is. It is computed by runs: each axis's samples only move one
way, so the cells come in runs, one sample answers for its run, and the next run begins at the
first sample at which either axis crosses its cell's far line. An axis's crossings are a closed
form in their number, so the runs are looked at all at once, or in chunks of crossings whose only
carry is the answer: no run waits for the one before.
"""
import jax.numpy as jnp
from jax import lax

from . import jmath, maps


def viewable(w, d, x, y):
    """Whether the pixel's cell can be seen through; nothing beyond the map's edge can.
    w the world's static part, d its data (core.Export.split). A pixel left of or above the map is
    in a block left of or above it, so the block's test is the pixel's."""
    return maps.seen(w, d, maps.block(w, x), maps.block(w, y))


#: The most crossings of an axis the walk looks at together. Looked at all at once, a pair holds
#: about five bytes an entry on the GPU (62 KB a world of 100 pairs on a map of 61 by 51 cells,
#: two axes of 61 entries a pair), taken as six; a pair may hold 2,048 bytes, so an axis's 170
#: crossings at once: every map of the corpus (its longest side 127 cells) in one chunk. A chunk
#: of fewer gives the time back on the GPU (32 and 16 ran as slowly as the walk a run at a time),
#: so only a map wider than this is cut.
SPAN_AT_ONCE = 170


def _start(shift, a, s, u, steps):
    """One axis's sample 1 (a pixel along the longer axis, none along the other) and the distance
    t0 from the start to the far line of that sample's cell, 1 .. block + 1."""
    first = a + s * (u == steps)
    c = jmath.sra(first, shift)
    far = jmath.sub(jmath.shl(c + 1, shift), a)
    near = jmath.sub(a, jmath.shl(c, shift)) + 1
    return first, jnp.where(s > 0, far, near)


def _crossings(i, block, steps, per, a, s, u, t0, cap, oa, os, ou):
    """The i-th crossings of one axis, for every pair at once: whether each is a sample of the
    line, the crossing axis's pixel there and the other axis's.

    The i-th crossing is the first sample at which the axis reaches t_i = t0 + i * block from
    its start, ceil(t_i * steps / u), a closed form in i. The axis moves at most a pixel a
    sample, so there it stands exactly t_i along its sign; the other axis stands where its own
    march puts it at that sample. An axis that does not move has none, and past the cap of an
    axis's cells a line has left the map already (line_of_sight).
    """
    t = t0[..., None] + i * block                    # within the map's side and a block or two
    n = t * steps[..., None] + u[..., None] - 1      # products of distances within SIDE_MOST
    k = jmath.div(n, jnp.maximum(u, 1)[..., None])
    on = (u[..., None] > 0) & (i < cap) & (k <= steps[..., None])
    k = jnp.where(on, k, 1)
    own = a[..., None] + s[..., None] * t
    other = oa[..., None] + os[..., None] * jmath.div(ou[..., None] * k, per[..., None])
    return on, own, other


def line_of_sight(w, d, ax, ay, bx, by, chunk=None):
    """Whether the march from (ax, ay) to (bx, by) passes only viewable cells, for arrays of pairs.

    The march visits its cells in runs, and each run begins at sample 1 or at a sample at which
    an axis crosses a cell's line; the line is clear where every run's first sample stands in a
    viewable cell. Each axis's crossings are a closed form in their number (_crossings), so
    every run is looked at independently of the one before: no sequence, no carry but the answer.
    An axis crosses at most its count of the map's cells before the line has passed the map's
    edge, where nothing is viewable, so x is given cols crossings and y rows.

    chunk: how many crossings of each axis are looked at together, a static number; the rest
    follow in a scan whose only carry is the answer so far. None takes the rule's: all at once
    up to SPAN_AT_ONCE. A caller names none; a test names one to hold the scan.

    The products are of distances on the map, whose side the export holds within what an int's
    products allow (core.SIDE_MOST).
    """
    shift, (cols, rows) = w.shift, maps.most(w)
    ax, ay, bx, by = (jnp.asarray(v, jnp.int32) for v in (ax, ay, bx, by))
    dx, dy = jmath.sub(bx, ax), jmath.sub(by, ay)
    ux, uy = jnp.abs(dx), jnp.abs(dy)
    steps = jnp.maximum(ux, uy)
    sx, sy = jnp.sign(dx), jnp.sign(dy)
    per = jnp.maximum(steps, 1)
    block = jmath.shl(1, shift)

    fx, tx = _start(shift, ax, sx, ux, steps)
    fy, ty = _start(shift, ay, sy, uy, steps)
    clear = (steps == 0) | viewable(w, d, fx, fy)

    span = max(cols, rows)
    size = min(span, SPAN_AT_ONCE if chunk is None else int(chunk))
    parts = len(range(0, span, size))

    def part(clear, c):
        i = c * size + jnp.arange(size, dtype=jnp.int32)
        onx, px, qy = _crossings(i, block, steps, per, ax, sx, ux, tx, cols, ay, sy, uy)
        ony, py, qx = _crossings(i, block, steps, per, ay, sy, uy, ty, rows, ax, sx, ux)
        ok = jnp.all(~onx | viewable(w, d, px, qy), axis=-1) & jnp.all(~ony | viewable(w, d, qx, py), axis=-1)
        return clear & ok, None

    clear, _ = lax.scan(part, clear, jnp.arange(parts, dtype=jnp.int32))
    return clear
