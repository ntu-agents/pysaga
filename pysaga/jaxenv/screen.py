"""What a player's screen shows of a round: the picture round its character, and the mini map
(PlayerScreen). The game's one owner of both rules, which its client draws by, ported for the
observability's channels (encode.reveal_at): a channel of the screen admits what the picture holds,
one of the mini map what it marks. Whole numbers, no state; the step reads nothing here.

w, a world's static part (core.Static), called with a name gives the build's constant; width and height are
the map's pixels.
"""
import jax.numpy as jnp

from . import jmath
from .core import Refused

#: What a round holds that a screen may show (PlayerScreen.Kind).
CHARACTER, FLAG, CAST = "character", "flag", "cast"


def start(at, view, side):
    """Where the picture starts along one axis, in map pixels (PlayerScreen.start): centred on the
    point it follows and kept inside the map where the map is the larger; where the picture is the
    larger, the map in its middle."""
    inside = jnp.maximum(0, jnp.minimum(jmath.sub(at, jmath.div(view, 2)), side - view))
    return jnp.where(view >= side, jmath.div(side - view, 2), inside)


def shows(w, width, height, at_x, at_y, x, y):
    """Whether the picture that follows (at_x, at_y) on a map of width by height pixels holds the
    pixel (x, y) (PlayerScreen.shows)."""
    def holds(at, view, side, p):
        first = start(at, view, side)
        return (p >= first) & (p < first + view)
    return holds(at_x, w("PlayerScreen.WIDTH"), width, x) & holds(at_y, w("PlayerScreen.HEIGHT"), height, y)


def shown(alive, visible):
    """Whether a screen shows a character at all: alive and not hidden (PlayerScreen.shown)."""
    return alive & visible


def on_map(kind, alive, visible):
    """Whether the mini map marks a thing of this kind, wherever it is (PlayerScreen.onMap): every
    flag, every character shown, no cast."""
    if kind == CHARACTER:
        return shown(alive, visible)
    if kind in (FLAG, CAST):
        return jnp.bool_(kind == FLAG)
    raise Refused("a mini map says nothing of a %s" % kind)
