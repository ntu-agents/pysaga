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

def samples(w, length=None):
    """The most samples a straight walk takes (NavField.Walk.steps): of one no longer than `length`
    pixels along either axis (static, the walk's own length where its caller knows it), its quarter
    blocks and the end; with none, of one between any two points of the map, whose longest is its
    longer side less one."""
    if length is None:
        length = max(maps.most(w)) * 2 ** w.shift - 1
    return len(range(0, length + 1, 2 ** (w.shift - 2)))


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


def clear(w, d, x0, y0, x1, y1, length=None):
    """Whether every block a straight walk from (x0, y0) to (x1, y1) passes through can be stood on:
    the segment followed at a quarter block's step, the start left out and the end in, and a step
    that changes both the block's column and its row tested on the two blocks beside it too. The
    walker stands on the map, as every character does; a walk longer than any between two points of
    it (samples) then ends beyond its edge, where nothing can be stood on, so it is not clear, as
    the game's own walk of every sample finds. A caller that knows how long its walk is says so
    (length, static): the same answer from its samples alone, and never clear for one that takes more."""
    most = samples(w, length)
    i, n, x, y, px, py, cornered = _walked(w, x0, y0, x1, y1, most)
    ok = steps.walkable(w, d, x, y) & (~cornered | (steps.walkable(w, d, x, py) & steps.walkable(w, d, px, y)))
    return jnp.all(ok | (i > n), axis=-1) & (n[..., 0] <= most)


def clear_safe(w, d, x0, y0, x1, y1, length=None):
    """Whether a straight walk from (x0, y0) to (x1, y1) passes only ground that can be stood on and
    fires nothing (SafeRoute.clear): clear, and no sample on a bounce or teleport tile but in the
    end's own block, nor a corner's two blocks beside on one. length as clear's."""
    if not maps.pads(d):
        return clear(w, d, x0, y0, x1, y1, length)
    i, n, x, y, px, py, cornered = _walked(w, x0, y0, x1, y1, samples(w, length))
    tx = maps.block(w, jnp.asarray(x1, I32)[..., None])
    ty = maps.block(w, jnp.asarray(y1, I32)[..., None])
    end = (maps.block(w, x) == tx) & (maps.block(w, y) == ty)
    fires = (~end & steps.trigger(w, d, x, y)) | (cornered & (steps.trigger(w, d, x, py) | steps.trigger(w, d, px, y)))
    return clear(w, d, x0, y0, x1, y1, length) & jnp.all(~fires | (i > n), axis=-1)


# --- the route --------------------------------------------------------------------------------------

def _target_block(w, d, tx, ty):
    """A walk's target (NavGrid.target, the game's one rule): the block holding (tx, ty), held onto
    the world's own map, and whether it can be walked on. One that cannot is reached by nothing:
    every way to it answers none (the game's target -1)."""
    gx, gy = maps.held(w, d, maps.block(w, tx), maps.block(w, ty))
    return gx, gy, maps.flags(w, d, ("walk",), gx, gy)[0]


def joined(w, d, start, end):
    """Whether a walkable route leads from block `start` to block `end`, each (bx, by): the two in one
    part. The one form of the game's two reaches (Steering.reachable, Goals.reaches), which hand it the
    walker's block each by its own rule: as it stands, past the map's edge too, or held onto the map.

    The game asks the straight walk (clear) beside the route. A clear walk from a block that can be
    walked on ends in that block's part (notes/jax-bots.md, *A clear walk stays in its part*), so the
    parts alone are the game's answer for a walker on the ground, which every present character is:
    the export is refused where one could be placed off it (core.ground_faults), and world_test holds
    the game's own states to it (on_ground). For a walker in a wall they are not."""
    part = maps.nav_part(w, d, *start)
    return (part >= 0) & (part == maps.nav_part(w, d, *end))


def reachable(w, d, x, y, tx, ty):
    """Whether a walker at (x, y) can walk to (tx, ty) at all (Steering.reachable), by joined: the walker's
    block as it stands, the target's held onto the map (_target_block; one that cannot be walked on is
    in no part, so none joins it)."""
    return joined(w, d, (maps.block(w, x), maps.block(w, y)), _target_block(w, d, tx, ty)[:2])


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


def travel(w, ux, uy, reach):
    """How far a walk of `reach` px goes on each axis it moves on in the direction (ux, uy)
    (Steering.travel): a diagonal's part of it as the world moves one, rounded up, never short."""
    return jnp.where((ux != 0) & (uy != 0), steps.pixel_up(w, reach * w.settings["diagNum"]), reach)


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
    r = travel(w, ux, uy, reach)
    lx, ly = maps.block(w, x + ux * r), maps.block(w, y + uy * r)
    keeps = (reach <= 0) | (s == w("Actions.STOP")) | ((gx == bx) & (gy == by)) \
        | ((lx == bx) & (ly == by)) | ((lx == gx) & (ly == gy))
    return jnp.where(keeps, s, step(w, gx - bx, gy - by))


def as_monster(w, d, x, y, going, tx, ty, reach):
    """A monster's move from (x, y) toward (tx, ty), which takes a bounce or teleport tile for ground
    (Steering.walkAsMonster): straight while the way is clear, on in the direction it goes (`going`)
    as walk is (_direct), else toward the route's next point (follow), straight where there is no
    route. `reach` is how far the step holds before the walker decides again. Who may walk so is
    check_jaxenv's WALK_CALLERS."""
    x, y, going, tx, ty, reach = jnp.broadcast_arrays(*(jnp.asarray(v, I32) for v in (x, y, going, tx, ty, reach)))
    straight = step(w, tx - x, ty - y)
    taken, direct = _direct(w, d, x, y, going, tx, ty, straight, reach, minds=False)
    found, nx, ny = next_point(w, d, x, y, tx, ty)
    routed = jnp.where(found, follow(w, x, y, nx, ny, reach), straight)
    return jnp.where(straight == w("Actions.STOP"), straight, jnp.where(taken, direct, routed))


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


def longest_step(w):
    """The most pixels a walker goes before its host decides again, static: at the fastest anyone
    walks, for the longer of the two hosts' decisions, the environment's and a goal's run's. No view
    says more: whatever speed a character has, a walk is held to walkSpeedMax as it is stepped."""
    st = w.settings
    ticks = max(w.scenario["frameSkip"], w("GoalRun.EVERY"))
    return len(range(0, ticks * st["walkSpeedMax"] * st["tickMillis"], 1000))


def keeps(w, going, dx, dy, reach):
    """Whether a walker that goes `going` keeps to it for a point (dx, dy) away (Steering.keeps): it is
    one of the two directions of the way there, the diagonal for the shorter of the two sides or
    the longer side's axis for what that has more, and its part is at least the step's travel. Every
    step so kept lies on a shortest way. A walker that stands (Directions.NONE) keeps none."""
    ux, uy = _unit(w, going)
    ax, ay, sx, sy = jmath.absolute(dx), jmath.absolute(dy), jnp.sign(dx), jnp.sign(dy)
    diagonal = (ux != 0) & (uy != 0)
    toward = (ux == jnp.where(diagonal | (ax > ay), sx, 0)) & (uy == jnp.where(diagonal | (ay > ax), sy, 0))
    part = jnp.where(diagonal, jnp.minimum(ax, ay), jmath.absolute(ax - ay))
    return ((ux != 0) | (uy != 0)) & toward & (part >= travel(w, ux, uy, reach))


def _unit(w, direction):
    """A direction's step, (0, 0) for none."""
    pairs, _ = steps.directions(w)
    ux, uy = (jnp.asarray([p[k] for p in pairs] + [0], I32) for k in (0, 1))
    k = jnp.where((direction >= 0) & (direction < len(pairs)), direction, len(pairs))
    return ux[k], uy[k]


def _opens(w, d, x, y, direction, tx, ty, reach, minds):
    """Whether a step in a direction, held for `reach` px, is itself clear (Steering.opens): it ends
    on ground that can be stood on, passes no other, and for a walker that minds them (static) touches
    no tile that throws or carries it off but in the point's own block. reach is at most
    longest_step's; past it the answer is no, never a yes for ground unseen (clear's length)."""
    ux, uy = _unit(w, direction)
    r = travel(w, ux, uy, reach)
    lx, ly = x + ux * r, y + uy * r
    ok = (clear_safe if minds else clear)(w, d, x, y, lx, ly, length=longest_step(w))
    if not minds or not maps.pads(d):
        return ok
    end = (maps.block(w, lx) == maps.block(w, tx)) & (maps.block(w, ly) == maps.block(w, ty))
    return ok & (end | ~steps.trigger(w, d, lx, ly))


def _direct(w, d, x, y, going, tx, ty, straight, reach, minds):
    """The straight part of either walk (Steering.direct): whether the way is clear and one of its two
    directions may be taken, and the move, the one the walker goes in where it keeps it (keeps) and
    else the nearest (`straight`), each only where its own step is clear (_opens). minds, static:
    whether a tile that throws or carries the walker off shuts the way."""
    # The two directions of a straight way, side by side: the kept one and the nearest
    ways = jnp.stack([going, straight - w("Actions.MOVE_FIRST")], axis=-1)
    opened = _opens(w, d, *(v[..., None] for v in (x, y)), ways, *(v[..., None] for v in (tx, ty, reach)), minds)
    kept = keeps(w, going, tx - x, ty - y, reach) & opened[..., 0]
    taken = (clear_safe if minds else clear)(w, d, x, y, tx, ty) & (kept | opened[..., 1])
    return taken, jnp.where(kept, _move(w, going), straight)


def walk(w, d, x, y, going, tx, ty, reach):
    """The move that takes a walker at (x, y) toward (tx, ty) round bounce and teleport tiles, the
    one walk of the bots and the goals (Steering.walk), asked by goals.go alone. While the way is clear
    and fires nothing it is straight: on in the direction it goes (`going`) while that part of the way
    lasts (keeps), else in the nearest, each only where its own step is clear (_opens). Otherwise it is
    toward the safe route's next point (follow), which leads through teleports only where no plain way
    does, else as a monster goes. Toward a target block that can be walked on alone, as next_safe."""
    x, y, going, tx, ty, reach = jnp.broadcast_arrays(*(jnp.asarray(v, I32) for v in (x, y, going, tx, ty, reach)))
    straight = step(w, tx - x, ty - y)
    taken, direct = _direct(w, d, x, y, going, tx, ty, straight, reach, minds=True)
    if maps.pads(d):
        found, nx, ny = next_safe(w, d, x, y, tx, ty)
        otherwise = as_monster(w, d, x, y, going, tx, ty, reach)
    else:   # one route for all: where it has none, a monster too goes straight
        found, nx, ny = next_point(w, d, x, y, tx, ty)
        otherwise = straight
    routed = jnp.where(found, follow(w, x, y, nx, ny, reach), otherwise)
    return jnp.where(straight == w("Actions.STOP"), straight, jnp.where(taken, direct, routed))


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
    the one map the game asks it of. False beyond the map's edge, and toward a target block that
    cannot be walked on."""
    x, y = jnp.asarray(x, I32), jnp.asarray(y, I32)
    bx, by = maps.block(w, x), maps.block(w, y)
    on = maps.on_map(w, d, bx, by)
    gx, gy, _ = _target_block(w, d, tx, ty)   # an unwalkable target's index is -1: none reached
    it = maps.nav_index(w, d, gx, gy)
    ib = maps.nav_index(w, d, bx, by)
    return on & maps.through_reach(w, d, it, ib)
