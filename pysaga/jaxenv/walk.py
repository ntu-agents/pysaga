"""Walking: where a walker steps to reach a point, and whether its swing would land, as the game's
own steering decides it, for the monsters, the bots and the goals.

Every function is elementwise over walkers: x, y, tx, ty, dx and dy are int32 pixel arrays of one
shape (or shapes that broadcast), and a move is an action's number (Actions' MOVE_FIRST + a
direction, or STOP). Nothing draws, writes the state or depends on the walkers' order.

A walk toward a point goes straight while every block on the way can be stood on (clear), and
otherwise toward the next block of the shortest walkable route. The route is the map's walking
tables (maps.nav_part, nav_index, nav_near), which the game's export writes from its own search,
one search a target block, so the search has one owner and the package reads its answers; the
tie between two neighbours equally near is broken here, as the search's caller breaks it: the one
most toward the target from the middle of the walker's block, then north, east, south, west.

The products of step's comparison stay inside an int for a displacement between two points of a
map, which is what every caller hands it (STEP_MOST).
"""
import jax.numpy as jnp

from . import core, jmath, maps, step as steps

I32 = jnp.int32


# --- directions and moves -------------------------------------------------------------------------

#: The largest component of a displacement step compares exactly: one between two points of a map,
#: whose side is below core.SIDE_MOST pixels (read_map refuses a wider one). A dot product with a
#: direction is then at most 2 * STEP_MOST, and its square times a direction's squared length (at
#: most 2) at most 2,147,221,512, below 2^31; the game compares in longs. Every caller hands such a
#: displacement: a walk's target is a character's place or a point snapped onto the map, a flight
#: is from one character to another, a route's next point is a block's middle.
STEP_MOST = core.SIDE_MOST - 1
assert 2 * (2 * STEP_MOST) ** 2 < 2 ** 31, "step's products would pass an int for a map's side"


def _move(w, direction):
    return direction + w("Actions.MOVE_FIRST")


def step(w, dx, dy):
    """The move whose direction best matches a displacement (dx, dy): of the directions with a
    positive dot product, the largest dot product over the direction's length, compared by cross
    multiplying the squares, the first of equals in the directions' order; STOP where none has one."""
    pairs, _ = steps.directions(w)
    dx, dy = jnp.asarray(dx, I32), jnp.asarray(dy, I32)
    best = jnp.full(jnp.broadcast_shapes(dx.shape, dy.shape), -1, I32)
    best_dot, best_len = jnp.zeros_like(best), jnp.ones_like(best)
    for k, (ux, uy) in enumerate(pairs):
        dot = ux * dx + uy * dy
        length = ux * ux + uy * uy
        better = (dot > 0) & ((best < 0) | (dot * dot * best_len > best_dot * best_dot * length))
        best = jnp.where(better, k, best)
        best_dot = jnp.where(better, dot, best_dot)
        best_len = jnp.where(better, length, best_len)
    return jnp.where(best < 0, w("Actions.STOP"), _move(w, best))


def in_melee_box(w, facing, dx, dy):
    """Whether a swing by a character facing `facing` covers the point (dx, dy) from it: along the
    cardinal it faces from the near edge (0 facing east or south, Steering's MELEENEAR facing north
    or west) to MELEEREACH, and at most MELEEHALFWIDTH across."""
    c = steps.direction_tables(w)[2]
    card = steps.cardinal(w, facing)
    along = jnp.where(card == c["N"], -dy, jnp.where(card == c["S"], dy, jnp.where(card == c["E"], dx, -dx)))
    across = jnp.where((card == c["N"]) | (card == c["S"]), jmath.absolute(dx), jmath.absolute(dy))
    near = jnp.where((card == c["E"]) | (card == c["S"]), 0, w("Steering.MELEENEAR"))
    return (along >= near) & (along <= w("Steering.MELEEREACH")) & (across <= w("Steering.MELEEHALFWIDTH"))


# --- the straight way -------------------------------------------------------------------------------

def samples(w):
    """The most samples a straight walk between two points of the map takes (NavField.Walk.steps):
    the map's longer side, less one, over a quarter block, and the end: the side's quarter blocks."""
    return len(range(0, max(maps.most(w)) * 2 ** w.shift, 2 ** (w.shift - 2)))


def _walked(w, x0, y0, x1, y1, most):
    """A straight walk's samples (NavField.Walk), on a last axis of `most`: each sample's number i
    from 1, the samples it takes n, the sample (x, y), the one before (px, py), and whether the step
    to it changes both the block's column and its row."""
    x0, y0, x1, y1 = (jnp.asarray(v, I32)[..., None] for v in (x0, y0, x1, y1))
    dx, dy = x1 - x0, y1 - y0
    n = jmath.div(jnp.maximum(jmath.absolute(dx), jmath.absolute(dy)), 2 ** (w.shift - 2)) + 1
    i = jnp.arange(1, most + 1, dtype=I32)
    x, y = x0 + jmath.div(dx * i, n), y0 + jmath.div(dy * i, n)
    px, py = x0 + jmath.div(dx * (i - 1), n), y0 + jmath.div(dy * (i - 1), n)
    cornered = (maps.block(w, x) != maps.block(w, px)) & (maps.block(w, y) != maps.block(w, py))
    return i, n, x, y, px, py, cornered


def clear(w, d, x0, y0, x1, y1):
    """Whether every block a straight walk from (x0, y0) to (x1, y1) passes through can be stood on:
    the segment followed at a quarter block's step, the start left out and the end in, and a step
    that changes both the block's column and its row tested on the two blocks beside it too. The
    walker stands on the map, as every character does; a walk longer than any between two points of
    it (samples) then ends beyond its edge, where nothing can be stood on, so it is not clear, as
    the game's own walk of every sample finds."""
    i, n, x, y, px, py, cornered = _walked(w, x0, y0, x1, y1, samples(w))
    ok = steps.walkable(w, d, x, y) & (~cornered | (steps.walkable(w, d, x, py) & steps.walkable(w, d, px, y)))
    return jnp.all(ok | (i > n), axis=-1) & (n[..., 0] <= samples(w))


def clear_safe(w, d, x0, y0, x1, y1):
    """Whether a straight walk from (x0, y0) to (x1, y1) passes only ground that can be stood on and
    fires nothing (SafeRoute.clear): clear, and no sample on a bounce or teleport tile but in the
    end's own block, nor a corner's two blocks beside on one."""
    i, n, x, y, px, py, cornered = _walked(w, x0, y0, x1, y1, samples(w))
    tx = maps.block(w, jnp.asarray(x1, I32)[..., None])
    ty = maps.block(w, jnp.asarray(y1, I32)[..., None])
    end = (maps.block(w, x) == tx) & (maps.block(w, y) == ty)
    fires = (~end & steps.trigger(w, d, x, y)) | (cornered & (steps.trigger(w, d, x, py) | steps.trigger(w, d, px, y)))
    return clear(w, d, x0, y0, x1, y1) & jnp.all(~fires | (i > n), axis=-1)


# --- the route --------------------------------------------------------------------------------------

def _target_block(w, d, tx, ty):
    """A walk's target (NavGrid.target, the game's one rule): the block holding (tx, ty), held onto
    the world's own map, and whether it can be walked on. One that cannot is reached by nothing:
    every way to it answers none (the game's target -1)."""
    gx, gy = maps.held(w, d, maps.block(w, tx), maps.block(w, ty))
    return gx, gy, maps.flags(w, d, ("walk",), gx, gy)[0]


def reachable(w, d, x, y, tx, ty):
    """Whether a walker at (x, y) can walk to (tx, ty) at all: straight (clear), or by a walkable
    route, its block in the target block's part."""
    bx, by = maps.block(w, x), maps.block(w, y)
    part = maps.nav_part(w, d, bx, by)
    gx, gy, _ = _target_block(w, d, tx, ty)   # an unwalkable target's part is -1: none joins it
    return clear(w, d, x, y, tx, ty) | ((part >= 0) & (part == maps.nav_part(w, d, gx, gy)))


#: A block's four neighbours in the order the walking tables number them, NavField's and SafeRoute's
#: (DX, DY): bit k of a near mask (maps.nav_near, maps.safe_near) is neighbour k, and of two equally
#: good the first is taken.
NEAR = ((0, -1), (1, 0), (0, 1), (-1, 0))


def _nearer(w, near, bx, by, tx, ty):
    """The neighbouring block a route steps into from block (bx, by) (NavField.next, SafeRoute.next):
    of those the mask `near` names, the one most toward (tx, ty) from this block's middle, the first
    of equals in NEAR's order. (any, nx, ny): whether the mask names one, and its block's middle."""
    mid = 2 ** (w.shift - 1)
    cx, cy = jmath.shl(bx, w.shift) + mid, jmath.shl(by, w.shift) + mid
    best = jnp.full(near.shape, -1, I32)
    best_dot = jnp.zeros_like(best)
    for k, (ux, uy) in enumerate(NEAR):
        dot = ux * (tx - cx) + uy * (ty - cy)
        better = ((jmath.sra(near, k) & 1) != 0) & ((best < 0) | (dot > best_dot))
        best = jnp.where(better, k, best)
        best_dot = jnp.where(better, dot, best_dot)
    kx = jnp.asarray([u for u, _ in NEAR], I32)[jnp.maximum(best, 0)]
    ky = jnp.asarray([v for _, v in NEAR], I32)[jnp.maximum(best, 0)]
    nx, ny = jmath.shl(bx + kx, w.shift) + mid, jmath.shl(by + ky, w.shift) + mid
    return best >= 0, nx, ny


def next_point(w, d, x, y, tx, ty):
    """Where to walk next from (x, y) toward (tx, ty) (NavField.next): (tx, ty) itself in its block,
    else the middle of the neighbouring block one nearer, the one most toward the target from the
    middle of this block, then north, east, south, west. (found, nx, ny); not found where the walker
    is beyond the map's edge or the target cannot be reached from its block."""
    x, y, tx, ty = (jnp.asarray(v, I32) for v in (x, y, tx, ty))
    bx, by = maps.block(w, x), maps.block(w, y)
    on = maps.on_map(w, d, bx, by)
    gx, gy, ok = _target_block(w, d, tx, ty)
    at = on & ok & (bx == gx) & (by == gy)
    part = maps.nav_part(w, d, bx, by)
    joined = on & (part >= 0) & (part == maps.nav_part(w, d, gx, gy))
    near = maps.nav_near(w, d, maps.nav_index(w, d, gx, gy), maps.nav_index(w, d, bx, by))
    chosen, nx, ny = _nearer(w, near, bx, by, tx, ty)
    found = at | (joined & chosen)
    return found, jnp.where(at, tx, nx), jnp.where(at, ty, ny)


def follow(w, x, y, nx, ny, reach):
    """The step toward a route's next point (nx, ny) that lands, held for `reach` pixels, in the
    walker's own block or the next point's (Steering.follow): the step toward the point where it
    does, else the cardinal from this block into the next. A diagonal's reach is scaled as the
    world moves it, rounded up."""
    pairs, _ = steps.directions(w)
    s = step(w, nx - x, ny - y)
    bx, by = maps.block(w, x), maps.block(w, y)
    gx, gy = maps.block(w, nx), maps.block(w, ny)
    direction = jnp.clip(s - w("Actions.MOVE_FIRST"), 0, len(pairs) - 1)
    ux = jnp.asarray([p[0] for p in pairs], I32)[direction]
    uy = jnp.asarray([p[1] for p in pairs], I32)[direction]
    st = w.settings
    r = jnp.where((ux != 0) & (uy != 0), steps.pixel_up(w, reach * st["diagNum"]), reach)
    lx, ly = maps.block(w, x + ux * r), maps.block(w, y + uy * r)
    keeps = (reach <= 0) | (s == w("Actions.STOP")) | ((gx == bx) & (gy == by)) \
        | ((lx == bx) & (ly == by)) | ((lx == gx) & (ly == gy))
    return jnp.where(keeps, s, step(w, gx - bx, gy - by))


def walk(w, d, x, y, tx, ty, reach):
    """The move that takes a walker at (x, y) toward (tx, ty) (Steering.walk): straight while the way
    is clear, else toward the route's next point (follow), straight where there is no route. `reach`
    is how far the step holds before the walker decides again."""
    straight = step(w, tx - x, ty - y)
    found, nx, ny = next_point(w, d, x, y, tx, ty)
    routed = jnp.where(found, follow(w, x, y, nx, ny, reach), straight)
    return jnp.where((straight == w("Actions.STOP")) | clear(w, d, x, y, tx, ty), straight, routed)


def back_off(w, d, x, y, dx, dy):
    """One step away from a target (dx, dy) off (Steering.backOff): straight back along the dominant
    axis while that way is open, else aside, away from the target's other component first, else at
    the target. On the same pixel it steps north-west, else north-east, south-west, south-east."""
    pairs, c = steps.directions(w)
    x, y, dx, dy = (jnp.asarray(v, I32) for v in (x, y, dx, dy))

    def opened(k):
        ux, uy = pairs[k]
        if ux != 0 and uy != 0:
            return steps.walkable(w, d, x + ux, y) | steps.walkable(w, d, x, y + uy)
        return steps.walkable(w, d, x + ux, y + uy)
    same = (dx == 0) & (dy == 0)
    level = jmath.absolute(dx) >= jmath.absolute(dy)
    back = jnp.where(same, c["NW"], jnp.where(level, jnp.where(dx > 0, c["W"], c["E"]), jnp.where(dy > 0, c["N"], c["S"])))
    open_by = jnp.stack([opened(k) for k in range(len(pairs))], axis=-1)

    def is_open(k):
        return jnp.take_along_axis(open_by, k[..., None], axis=-1)[..., 0]
    # The sides tried in order, each a direction a case: on the same pixel NE, SW, SE; backing off
    # along x, N then S where the target lies south, else S then N; along y, W then E where it lies
    # east, else E then W
    first = jnp.where(same, c["NE"], jnp.where(level, jnp.where(dy > 0, c["N"], c["S"]), jnp.where(dx > 0, c["W"], c["E"])))
    second = jnp.where(same, c["SW"], jnp.where(level, jnp.where(dy > 0, c["S"], c["N"]), jnp.where(dx > 0, c["E"], c["W"])))
    third = jnp.full_like(back, c["SE"])
    out = step(w, dx, dy)
    out = jnp.where(same & is_open(third), _move(w, third), out)
    out = jnp.where(is_open(second), _move(w, second), out)
    out = jnp.where(is_open(first), _move(w, first), out)
    return jnp.where(is_open(back), _move(w, back), out)


# --- the safe route (SafeRoute: the bots' and the goals' walks round pads) ---------------------------

def next_safe(w, d, x, y, tx, ty):
    """Where to walk next from (x, y) toward (tx, ty) by the safe route (SafeRoute.next): (tx, ty) in
    its block, else the middle of the neighbouring block maps.safe_near names, the one most toward the
    target from the middle of this block, then north, east, south, west. (found, nx, ny); not found
    beyond the map's edge or where the mask is empty (no way). A target block that cannot be walked
    on has no row of the tables and is not found: the callers walk to points that can be (GoTo
    snaps one first; a fighter rests by a character or a spawn point)."""
    x, y, tx, ty = (jnp.asarray(v, I32) for v in (x, y, tx, ty))
    bx, by = maps.block(w, x), maps.block(w, y)
    on = maps.on_map(w, d, bx, by)
    gx, gy, ok = _target_block(w, d, tx, ty)
    at = on & ok & (bx == gx) & (by == gy)
    near = maps.safe_near(w, d, maps.nav_index(w, d, gx, gy), maps.nav_index(w, d, bx, by))
    chosen, nx, ny = _nearer(w, near, bx, by, tx, ty)
    found = at | (on & chosen)
    return found, jnp.where(at, tx, nx), jnp.where(at, ty, ny)


def walk_safe(w, d, x, y, tx, ty, reach):
    """The move that takes a walker at (x, y) toward (tx, ty) round bounce and teleport tiles
    (Steering.walkSafe): straight while the way is clear and fires nothing, else toward the safe
    route's next point (follow), else as walk goes where the safe route finds no way. Toward a
    target block that can be walked on alone, as next_safe: the game routes toward any block, and
    the tables hold a row a walkable target (GoTo, the one caller, walks to a point snap found)."""
    straight = step(w, tx - x, ty - y)
    found, nx, ny = next_safe(w, d, x, y, tx, ty)
    routed = jnp.where(found, follow(w, x, y, nx, ny, reach), walk(w, d, x, y, tx, ty, reach))
    return jnp.where((straight == w("Actions.STOP")) | clear_safe(w, d, x, y, tx, ty), straight, routed)


def safe_route(w, d, ax, ay, tx, ty):
    """Whether a walk from pixel (ax, ay) reaches the block of (tx, ty) over plain ground alone
    (NavGrid.safeRoute): the target as _target_block gives it, none where it cannot be walked on; the walker's block the target's, or plain
    and in the target's part of plain ground (a plain target) or in a part it touches (one that is
    not). A walker beyond the map's edge has none."""
    ax, ay, tx, ty = (jnp.asarray(v, I32) for v in (ax, ay, tx, ty))
    abx, aby = maps.block(w, ax), maps.block(w, ay)
    on = maps.on_map(w, d, abx, aby)
    tbx, tby, ok = _target_block(w, d, tx, ty)
    pa, pt = maps.plain_part(w, d, abx, aby), maps.plain_part(w, d, tbx, tby)
    touches = ((maps.plain_part(w, d, tbx, tby - 1) == pa) | (maps.plain_part(w, d, tbx + 1, tby) == pa)
               | (maps.plain_part(w, d, tbx, tby + 1) == pa) | (maps.plain_part(w, d, tbx - 1, tby) == pa))
    same = (abx == tbx) & (aby == tby)
    return on & ok & (same | ((pa >= 0) & jnp.where(pt >= 0, pt == pa, touches)))


def reachable_through(w, d, x, y, tx, ty):
    """Whether (tx, ty)'s block is reached from (x, y)'s through the map's teleport pads
    (SafeRoute.reachable): through_reach's bit, which the export writes on a map with a teleport,
    the one map the game asks it of (Goals.snap). False beyond the map's edge. Toward a target
    block that can be walked on alone: the game's route starts from any block, and the table holds
    a row a walkable target; snap, the one caller, keeps its answer only for a block that can be."""
    x, y = jnp.asarray(x, I32), jnp.asarray(y, I32)
    bx, by = maps.block(w, x), maps.block(w, y)
    on = maps.on_map(w, d, bx, by)
    gx, gy, _ = _target_block(w, d, tx, ty)   # an unwalkable target's index is -1: none reached
    it = maps.nav_index(w, d, gx, gy)
    ib = maps.nav_index(w, d, bx, by)
    return on & maps.through_reach(w, d, it, ib)
