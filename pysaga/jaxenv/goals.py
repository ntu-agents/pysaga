"""A goal: a walk to a point, an attack, an assist and a use, and the run that ends one, as the game's
goals decide them for a clicking player, a macro action and a built-in bot alike; with the bots'
parts an attack is made of (melee, closing in, walking toward, striking).

A part is a pure function of the world's static part and data, a view (view.View), the deciding
character self, its slot's record (int32 [words], the export's layout's order) and the static offset
`at` of the part's first word in it, and gives (action, record). An action is an action's number, or
DONE (Policy.DONE) where the part has finished, which its host turns into a stop or a no-op. Every
branch is computed and the answer chosen by jnp.where, the record merged word by word, so a part is
one program whatever it decides. A target is a slot's index computed before the part (-1 none),
never a rule handed in. Nothing here draws or writes the state.

The words a part keeps are named where it is (WORDS): the names the game claims in the same order,
which a host compares with the export's layout before it reads a record by offset.
"""
import jax
from jax import lax
import jax.numpy as jnp
import numpy as np

from . import core, jmath, maps, step, view, walk

I32 = jnp.int32

#: Each part's words, in the order the game claims them (its claim's names).
WORDS = {
    "go_to": ("goTo.x", "goTo.y", "goTo.resolved", "goTo.stopping", "goTo.replaced", "goTo.kept"),
    "melee": ("select.last",),
    "attack": ("select.last",),
    "assist": (),
    "use": (),
    "goal_run": ("goalRun.deaths", "goalRun.lost", "goalRun.ended"),
}



def word(words, name):
    """A word's place in a record's words, by its name: the one way a part finds a word it keeps,
    so no place is stated beside the names. A name the words do not hold is refused."""
    if words.count(name) != 1:
        raise core.Refused("%s is not one word of %s" % (name, list(words)))
    return words.index(name)


_GO_X, _GO_Y, _RESOLVED, _STOPPING, _REPLACED, _KEPT = (word(WORDS["go_to"], "goTo." + n)
                                                        for n in ("x", "y", "resolved", "stopping", "replaced", "kept"))
_DEATHS, _LOST, _ENDED = (word(WORDS["goal_run"], "goalRun." + n) for n in ("deaths", "lost", "ended"))
_LAST = word(WORDS["melee"], "select.last")                    # melee's word, which an attack keeps as its own
assert _LAST == word(WORDS["attack"], "select.last"), "an attack keeps melee's word where melee keeps it"

#: Where a goal's run's policy words begin in its region: after GoalRun's own.
POLICY = len(WORDS["goal_run"])


# --- what a selected ability does -------------------------------------------------------------------

def _kind_columns(w):
    """Each ability row's kind as an attack and as a help (Goals.attackKind, helpKind), from the
    content table on the host: one switch over every template, a present row of a template it does
    not name refused. It is made again at each call, while a program is traced, never when one
    runs: a few numpy operations on a table of tens of rows, which the program holds as constants."""
    t = {c: np.asarray(v) for c, v in w.tables["abilities"].items()}
    template = np.asarray(t["template"])
    friendly = np.asarray(t["targeting"]) == w("AbilityDef.TARGET_DEFENSIVE")
    radius = np.asarray(t["radius"])
    present = np.asarray(t["present"]) != 0
    none, strike, targeted, area, sweep = (w("Goals." + k) for k in ("NONE", "STRIKE", "TARGETED", "AREA", "SWEEP"))
    attack = np.full(template.shape, none, np.int32)
    help_ = np.full(template.shape, none, np.int32)
    named = np.zeros(template.shape, bool)
    for name in ("WEAPON", "UNIVERSAL", "POINT", "EFFECT", "RADIUS", "DIRECT", "STDEFFECT", "LOADING"):
        at = template == w("AbilityDef.TEMPLATE_" + name)
        named |= at
        if name == "WEAPON":
            attack[at] = strike
        elif name in ("UNIVERSAL", "POINT", "EFFECT"):
            attack[at] = np.where(friendly[at], none, targeted)
            help_[at] = np.where(friendly[at], targeted, none)
        elif name == "RADIUS":
            attack[at] = np.where(friendly[at] | (radius[at] <= 0), none, area)
            help_[at] = np.where(friendly[at] & (radius[at] > 0), area, none)
        elif name == "DIRECT":
            attack[at] = np.where(friendly[at], none, sweep)
    unnamed = [row for row, (there, known) in enumerate(zip(present, named)) if there and not known]
    if unnamed:
        raise core.Refused("ability row %d has template %d, which goals' kinds do not name" % (unnamed[0], int(template[unnamed[0]])))
    return attack, help_


def _ability(w, ability):
    """Whether an ability's number names a present row (the game's table gives none else), the row's
    index, and the table."""
    t = core.table(w, "abilities")
    rows = core.rows(w, "abilities")
    a = jnp.asarray(ability, I32)
    n = jnp.clip(a, 0, rows - 1)
    known = (a >= 0) & (a < rows) & (t["present"][n] != 0)
    return known, n, t


def attack_kind(w, ability):
    """How the ability attacks an enemy (Goals.attackKind): the strike for a number with no row."""
    known, n, _ = _ability(w, ability)
    return jnp.where(known, jnp.asarray(_kind_columns(w)[0])[n], w("Goals.STRIKE"))


def help_kind(w, ability):
    """How the ability helps a friend (Goals.helpKind): none for a number with no row."""
    known, n, _ = _ability(w, ability)
    return jnp.where(known, jnp.asarray(_kind_columns(w)[1])[n], w("Goals.NONE"))


def shot_reach(w, ability, limit=None):
    """A targeted cast's reach as a part decides on it (Goals.shotReach): the row's less MARGIN, at
    most limit (none: no limit)."""
    _, n, t = _ability(w, ability)
    reach = jnp.maximum(0, t["maxDistance"][n].astype(I32) - w("Goals.MARGIN"))
    return reach if limit is None else jnp.minimum(limit, reach)


def in_shot(w, v, self, i, ability, limit=None):
    """Whether a targeted cast of the ability from self reaches i (Goals.inShot): within shot_reach,
    in sight and not on the very pixel."""
    dx, dy = v.x[i] - v.x[self], v.y[i] - v.y[self]
    reach = shot_reach(w, ability, limit)
    return jmath.within(v.x[i], v.y[i], v.x[self], v.y[self], reach) & v.sees[self, i] & ((dx != 0) | (dy != 0))


def _in_sweep(w, v, self, i, ability, ticks):
    """Whether i lies in the box a sweep covers ahead of self's facing, both carried on `ticks`."""
    _, n, t = _ability(w, ability)
    dx = view.x_in(w, v, i, ticks) - view.x_in(w, v, self, ticks)
    dy = view.y_in(w, v, i, ticks) - view.y_in(w, v, self, ticks)
    side = jnp.maximum(0, jmath.div(t["invWidth"][n].astype(I32), 2) - 1)
    deep = jnp.maximum(0, t["invHeight"][n].astype(I32) - 1)
    _, _, c = step.direction_tables(w)
    way = step.cardinal(w, v.facing[self])
    along = jnp.where(way == c["N"], -dy, jnp.where(way == c["S"], dy, jnp.where(way == c["E"], dx, -dx)))
    across = jnp.where((way == c["N"]) | (way == c["S"]), dx, dy)
    return (along >= 1) & (along <= deep) & (jnp.abs(across) <= side)


def _melee_box(w, v, self, i, ticks):
    """Whether self's swing box covers i, each carried on `ticks` (Policies' meleeBox); False for no i."""
    j = jnp.maximum(i, 0)
    dx = view.x_in(w, v, j, ticks) - view.x_in(w, v, self, ticks)
    dy = view.y_in(w, v, j, ticks) - view.y_in(w, v, self, ticks)
    return (i >= 0) & walk.in_melee_box(w, v.facing[self], dx, dy)


def casts_from(w, v, self, i, ability, kind):
    """Whether self, standing where it is, would cast the ability at i now, by its kind
    (Goals.castsFrom): the strike's box, a shot's reach in sight, an area's radius at landing, a
    sweep's box now or at landing; False for no kind."""
    _, n, t = _ability(w, ability)
    strike = _melee_box(w, v, self, i, 0)
    shot = in_shot(w, v, self, i, ability)
    r = jnp.maximum(0, t["radius"][n].astype(I32) - w("Goals.MARGIN"))
    area = jmath.within(view.x_in(w, v, i, v.lag), view.y_in(w, v, i, v.lag),
                        view.x_in(w, v, self, v.lag), view.y_in(w, v, self, v.lag), r)
    sweep = _in_sweep(w, v, self, i, ability, 0) | _in_sweep(w, v, self, i, ability, v.lag)
    return jnp.where(kind == w("Goals.STRIKE"), strike, jnp.where(kind == w("Goals.TARGETED"), shot,
                     jnp.where(kind == w("Goals.AREA"), area, (kind == w("Goals.SWEEP")) & sweep)))


# --- the bots' parts an attack is made of ------------------------------------------------------------

def target_index(self, i):
    """A target's place among the action space's targets: every slot but the actor's, in order
    (Policies.targetIndex)."""
    return jnp.where(i < self, i, i - 1)


def toward(w, d, v, self, i):
    """A walk toward i, straight while the way is clear and round what stands between otherwise
    (Policies.moveToward); a stop for no i."""
    j = jnp.maximum(i, 0)
    a = walk.walk(w, d, v.x[self], v.y[self], v.x[j], v.y[j], v.walk_px[self])
    return jnp.where(i < 0, w("Actions.STOP"), a)


def step_back(w, d, v, self, i):
    """A step back from i, to come round facing it (Policies.stepBack); a stop for no i."""
    j = jnp.maximum(i, 0)
    a = walk.back_off(w, d, v.x[self], v.y[self], v.x[j] - v.x[self], v.y[j] - v.y[self])
    return jnp.where(i < 0, w("Actions.STOP"), a)


def close_in(w, d, v, self, i):
    """Closing on i (Policies.closeIn): within a step a step back, else a walk toward it; unless i is
    moving too, within two steps, and this slot is the one that holds (the lower, and the higher in
    every other HOLDWINDOW ticks): then a stop."""
    j = jnp.maximum(i, 0)
    moving = (view.x_in(w, v, j, 1) != v.x[j]) | (view.y_in(w, v, j, 1) != v.y[j])
    far = view.distance(v, self, j)
    holds = (i > self) != ((jmath.div(v.tick, w("Policies.HOLDWINDOW")) & 1) == 1)
    near = w("Policies.MELEESTEP")
    moved = jnp.where(far <= near, step_back(w, d, v, self, i), toward(w, d, v, self, i))
    return jnp.where(i < 0, toward(w, d, v, self, i), jnp.where(moving & holds & (far <= 2 * near), w("Actions.STOP"), moved))


def strike(w, v, self, i):
    """A blow at i where self is ready, else a stop (Policies.strike): a use ahead for no i."""
    blow = jnp.where(i < 0, w("Actions.USE_UNTARGETED"), w("Actions.USE_ON_TARGET_FIRST") + target_index(self, i))
    return jnp.where(v.ready[self], blow, w("Actions.STOP"))


def melee(w, d, v, self, i, rec, at):
    """Close with i and strike the moment the box would land (Policies.melee: select(inReach,
    strike, closeIn)): its one word the branch it took last."""
    reach = _melee_box(w, v, self, i, 0) | _melee_box(w, v, self, i, v.lag)
    rec = rec.at[at + _LAST].set(reach.astype(I32))
    return jnp.where(reach, strike(w, v, self, i), close_in(w, d, v, self, i)), rec


# --- the goals' parts ------------------------------------------------------------------------------

#: within30's products stay within an int for a displacement between two points of a map (each part
#: at most walk.STEP_MOST): 3 vv at most 6 STEP_MOST^2, and (4 / uu) dot^2 at most 4 STEP_MOST^2 for a
#: direction of squared length 1, 2 (2 STEP_MOST)^2 for one of 2, the game's longs compared exactly.
assert 6 * walk.STEP_MOST ** 2 < 2 ** 31 and 2 * (2 * walk.STEP_MOST) ** 2 < 2 ** 31, \
    "within30's products would pass an int for a map's side"


def within30(w, move, dx, dy):
    """Whether a move's direction lies within 30 degrees of (dx, dy) (Goals.within30), in integers.

    The game compares 4 dot^2 >= 3 uu vv in longs. A direction's squared length uu is 1 or 2 (the
    directions' components are -1, 0 or 1, refused otherwise), so both sides are divided by it:
    (4 / uu) dot^2 >= 3 vv, exact, and within an int for any displacement on a map (the assert above).
    """
    pairs = list(zip(w("Directions.DX"), w("Directions.DY")))
    if any(abs(a) > 1 or abs(b) > 1 for a, b in pairs):
        raise core.Refused("a direction of components past 1, %s: within30 divides by its squared length" % pairs)
    dxs, dys = jnp.asarray(w("Directions.DX"), I32), jnp.asarray(w("Directions.DY"), I32)
    first = w("Actions.MOVE_FIRST")
    is_move = (move >= first) & (move <= w("Actions.MOVE_LAST"))
    k = jnp.clip(move - first, 0, dxs.shape[0] - 1)
    ux, uy = jnp.where(is_move, dxs[k], 0), jnp.where(is_move, dys[k], 0)
    uu, vv = ux * ux + uy * uy, dx * dx + dy * dy
    dot = ux * dx + uy * dy
    return (uu != 0) & (vv != 0) & (dot >= 0) & (jnp.where(uu == 1, 4, 2) * dot * dot >= 3 * vv)


def _reaches(w, d, x, y, cx, cy, straight):
    """Whether a walk from (x, y) reaches (cx, cy) (Goals.reaches: straight, by the walkable blocks
    from the walker's own, held onto the map, or through teleport pads where the map's export holds
    their table), the straight walk asked only where `straight` says (a static choice): a clear
    walk from a block that can be walked on ends in that block's part (notes/jax-bots.md, *A clear
    walk stays in its part*), so for a walker on one the part alone gives the game's answer, and
    the walk is needed only for a walker that stands where nothing walks (snap)."""
    x, y = jnp.asarray(x, I32), jnp.asarray(y, I32)
    bx, by = maps.held(w, d, maps.block(w, x), maps.block(w, y))
    part = maps.nav_part(w, d, bx, by)
    reached = (part >= 0) & (part == maps.nav_part(w, d, maps.block(w, cx), maps.block(w, cy)))
    if straight:
        reached = reached | walk.clear(w, d, x, y, cx, cy)
    if not maps.has(d, "through_reach"):
        return reached
    return reached | walk.reachable_through(w, d, x, y, cx, cy)


def _snapped(w, d, x, y, tx, ty, straight):
    """snap's answer, its reach asked with the straight walk or without (_reaches)."""
    here = step.walkable(w, d, tx, ty) & _reaches(w, d, x, y, tx, ty, straight)
    search = w("Goals.SEARCH")
    side = 2 * search + 1
    offs = jnp.arange(-search, search + 1, dtype=I32)
    oy, ox = jnp.meshgrid(offs, offs, indexing="ij")
    oy, ox = oy.reshape(-1), ox.reshape(-1)
    mid = 2 ** (w.shift - 1)
    shape = jnp.broadcast_shapes(x.shape, tx.shape)
    cx = jmath.shl(maps.block(w, tx)[..., None] + ox, w.shift) + mid
    cy = jmath.shl(maps.block(w, ty)[..., None] + oy, w.shift) + mid
    xs, ys = jnp.broadcast_to(x, shape)[..., None], jnp.broadcast_to(y, shape)[..., None]
    ok = (cx >= 0) & (cy >= 0) & step.walkable(w, d, cx, cy) & _reaches(w, d, xs, ys, cx, cy, straight)
    ex, ey = cx - tx[..., None], cy - ty[..., None]
    key = (ex * ex + ey * ey) * (side * side) + (oy + search) * side + (ox + search)
    best = jnp.argmin(jnp.where(ok, key, jnp.iinfo(I32).max), axis=-1)
    found = jnp.take_along_axis(ok, best[..., None], -1)[..., 0]
    sx = jnp.take_along_axis(cx, best[..., None], -1)[..., 0]
    sy = jnp.take_along_axis(cy, best[..., None], -1)[..., 0]
    return here | found, jnp.where(here, tx, sx), jnp.where(here, ty, sy)


#: The name scope of snap's loop from where nothing walks (_snapped_off), by which a count of a
#: program's loops tells it from a march of sight (env_test's marches).
SNAP_LOOP = "snapped_off"


def _snapped_off(w, d, x, y, tx, ty, off):
    """snap's answer with the straight walk, in a loop of one turn that runs only where some walker
    of the batch stands off (on a block nothing walks on, or past the map's edge; no placement or
    move of the game's leaves a living character there), of none elsewhere, its answers zero. Only
    the answers are carried, so the loop parts nothing of snap's common form. The walk's start
    moves by the turn less itself through a barrier, a zero the compiler cannot see, so the body
    depends on the loop: one that did not would be hoisted out of it and computed every time
    (XLA's loop-invariant code motion)."""
    def turn(carry):
        j = carry[0]
        zero = j - lax.optimization_barrier(j)
        return (j + 1,) + _snapped(w, d, x + zero, y + zero, tx, ty, True)
    none = (jnp.int32(0), jnp.zeros(off.shape, bool), jnp.zeros(off.shape, I32), jnp.zeros(off.shape, I32))
    with jax.named_scope(SNAP_LOOP):
        return lax.while_loop(lambda carry: carry[0] < jnp.any(off).astype(I32), turn, none)[1:]


def snap(w, d, x, y, tx, ty):
    """Where a walk from (x, y) to (tx, ty) goes (Goals.snap): the point where it can be stood on and
    a walk reaches it, else the walkable block middle within SEARCH blocks nearest it that a walk
    reaches, the nearer row and then column first on a tie. (found, sx, sy). The game's answer by
    another form: from a walkable block, by the parts alone (_reaches); from where nothing walks,
    with the straight walk too (_snapped_off)."""
    x, y, tx, ty = (jnp.asarray(v, I32) for v in (x, y, tx, ty))
    found, sx, sy = _snapped(w, d, x, y, tx, ty, False)
    off = jnp.broadcast_to(~step.walkable(w, d, x, y), found.shape)
    f, ox, oy = _snapped_off(w, d, x, y, tx, ty, off)
    return jnp.where(off, f, found), jnp.where(off, ox, sx), jnp.where(off, oy, sy)


def go_to(w, d, v, self, rec, at):
    """A walk to the point in its words, stopping there (Goals.GoTo): at its first decision the point
    is snapped (a stop, then DONE, where nothing is reached); it stops where it or its landing lies
    within ARRIVE of the point or carries it past or onto it; walk where the point is a bounce or
    teleport tile, walk_safe elsewhere; the direction kept while the way is straight and the point
    within 30 degrees of it."""
    stop, done = w("Actions.STOP"), w("Policy.DONE")
    x, y = v.x[self], v.y[self]
    first = rec[at + _RESOLVED] == 0
    found, sx, sy = snap(w, d, x, y, rec[at + _GO_X], rec[at + _GO_Y])
    lost = first & ~found
    moved = first & found
    tx0, ty0 = rec[at + _GO_X], rec[at + _GO_Y]
    rec = rec.at[at + _RESOLVED].set(1)
    rec = rec.at[at + _REPLACED].set(jnp.where(moved, ((sx != tx0) | (sy != ty0)).astype(I32), rec[at + _REPLACED]))
    rec = rec.at[at + _GO_X].set(jnp.where(moved, sx, tx0)).at[at + _GO_Y].set(jnp.where(moved, sy, ty0))
    stopping = rec[at + _STOPPING] != 0
    tx, ty = rec[at + _GO_X], rec[at + _GO_Y]
    px, py = view.x_in(w, v, self, v.lag), view.y_in(w, v, self, v.lag)
    arrive = w("Goals.ARRIVE")

    def near(ax, ay):
        ex, ey = tx - ax, ty - ay
        return ex * ex + ey * ey <= arrive * arrive
    mx, my = px - x, py - y
    ax, ay, bx, by = tx - x, ty - y, tx - px, ty - py
    moving = (mx != 0) | (my != 0)
    passed = moving & (ax * bx + ay * by < 0) & (ax * ax + ay * ay <= mx * mx + my * my + arrive * arrive)
    inside = moving & (ax * ax + ay * ay <= mx * mx + my * my)
    arrived = near(x, y) | near(px, py) | passed | inside
    on_trigger = step.trigger(w, d, tx, ty)
    a = jnp.where(on_trigger, walk.walk(w, d, x, y, tx, ty, v.walk_px[self]), walk.walk_safe(w, d, x, y, tx, ty, v.walk_px[self]))
    straight = jnp.where(on_trigger, walk.clear(w, d, x, y, tx, ty), walk.clear_safe(w, d, x, y, tx, ty))
    kept = rec[at + _KEPT]
    a = jnp.where(straight & within30(w, kept, tx - x, ty - y), kept, a)
    walking = ~lost & ~stopping & ~arrived
    rec = rec.at[at + _STOPPING].set(jnp.where(lost | (~stopping & arrived), 1, rec[at + _STOPPING]))
    rec = rec.at[at + _KEPT].set(jnp.where(walking, a, kept))
    return jnp.where(lost, stop, jnp.where(stopping, done, jnp.where(arrived, stop, a))), rec


def _gone(v, self, i, enemy):
    """Whether i is no target of a goal that needs an enemy (or a friend): none, gone, dead, or of
    the other side."""
    j = jnp.maximum(i, 0)
    side = view.hostile(v, self, j)
    return (i < 0) | ~v.present[j] | ~v.alive[j] | (side != enemy)


def attack(w, d, v, self, i, ability, rec, at):
    """An attack on i with the ability (Goals.Attack), until it is gone, no longer an enemy, or the
    ability attacks nobody (DONE): the strike as melee strikes (its word at `at`), a shot or an area
    cast once in reach and ready, else a walk toward i; a sweep once i is in its box, else closing
    in."""
    done, stop = w("Policy.DONE"), w("Actions.STOP")
    kind = attack_kind(w, ability)
    by_melee, after = melee(w, d, v, self, i, rec, at)
    can = casts_from(w, v, self, i, ability, kind)
    ready = v.ready[self]
    j = jnp.maximum(i, 0)
    targeted = jnp.where(can, jnp.where(ready, w("Actions.USE_ON_TARGET_FIRST") + target_index(self, j), stop), toward(w, d, v, self, i))
    area = jnp.where(can, jnp.where(ready, w("Actions.USE_UNTARGETED"), stop), toward(w, d, v, self, i))
    sweep = jnp.where(can, jnp.where(ready, w("Actions.USE_UNTARGETED"), stop), close_in(w, d, v, self, i))
    a = jnp.where(kind == w("Goals.STRIKE"), by_melee, jnp.where(kind == w("Goals.TARGETED"), targeted,
                  jnp.where(kind == w("Goals.AREA"), area, jnp.where(kind == w("Goals.SWEEP"), sweep, done))))
    gone = _gone(v, self, i, True)
    struck = ~gone & (kind == w("Goals.STRIKE"))
    return jnp.where(gone, done, a), jnp.where(struck, after, rec)


def assist(w, d, v, self, i, ability):
    """An assist of friend i with the ability (Goals.Assist): a cast at it once in reach and in sight
    (not at self), or round self once i is in its radius at landing, when ready; else a walk toward
    i; DONE once i is gone or no longer a friend, or the ability helps nobody."""
    done, stop = w("Policy.DONE"), w("Actions.STOP")
    kind = help_kind(w, ability)
    can = casts_from(w, v, self, i, ability, kind)
    ready = v.ready[self]
    j = jnp.maximum(i, 0)
    targeted = jnp.where((i != self) & can, jnp.where(ready, w("Actions.USE_ON_TARGET_FIRST") + target_index(self, j), stop), toward(w, d, v, self, i))
    area = jnp.where(can, jnp.where(ready, w("Actions.USE_UNTARGETED"), stop), toward(w, d, v, self, i))
    a = jnp.where(kind == w("Goals.TARGETED"), targeted, jnp.where(kind == w("Goals.AREA"), area, done))
    return jnp.where(_gone(v, self, i, False), done, a)


def use(w, v, self):
    """An untargeted cast now (Goals.use): once ready, a stop while not."""
    return jnp.where(v.ready[self], w("Actions.USE_UNTARGETED"), w("Actions.STOP"))


# --- a goal's run -----------------------------------------------------------------------------------
#
# A goal is (kind, slot, x, y, ability): Goal's kind, its target's slot (attack, assist), its point
# (walk, shop) and the ability's number its decisions read (-1 none). Its run's words are GoalRun's
# three, then its policy's from at + POLICY: GoTo's six for a walk or a shop, Attack's one for an attack,
# none for an assist or a use. A region holds the most of every kind (REGION).

def run_words(w, kind):
    """The words a goal's run of a kind keeps, in the game's claim order (GoalRun's, then its
    policy's): what a host declares for the region it keeps a goal in (core.Record.offsets)."""
    part = {w("Goal.WALK"): "go_to", w("Goal.SHOP"): "go_to", w("Goal.ATTACK"): "attack",
            w("Goal.ASSIST"): "assist", w("Goal.USE"): "use"}[kind]
    return WORDS["goal_run"] + WORDS[part]


#: The most words a goal's run keeps, of every kind of goal (GoalRun.mostWords).
REGION = POLICY + max(len(WORDS[k]) for k in ("go_to", "attack", "assist", "use"))


def begin(w, kind, x, y, rec, at):
    """A goal's run made fresh over its region from at (Memory.region, fresh): each word its parts
    claim written with its first value, every other word of the region left as it was. GoalRun's:
    the target's deaths unread (-1), no decision lost, going; a walk's or a shop's (GoTo): the point,
    nothing resolved, stopped or replaced, no heading kept (-1); an attack's (Select): no branch taken
    (-1)."""
    walks = (kind == w("Goal.WALK")) | (kind == w("Goal.SHOP"))
    attacks = kind == w("Goal.ATTACK")
    rec = rec.at[at + _DEATHS].set(-1).at[at + _LOST].set(0).at[at + _ENDED].set(w("GoalRun.GOING"))
    p = at + POLICY
    for k, value in ((_GO_X, x), (_GO_Y, y), (_RESOLVED, 0), (_STOPPING, 0), (_REPLACED, 0), (_KEPT, -1)):
        rec = rec.at[p + k].set(jnp.where(walks, jnp.asarray(value, I32), rec[p + k]))
    return rec.at[p + _LAST].set(jnp.where(attacks, -1, rec[p + _LAST]))


def targeted(w, kind):
    """Whether a goal of this kind is aimed at a character (Goal.targeted): an attack or an assist."""
    return (kind == w("Goal.ATTACK")) | (kind == w("Goal.ASSIST"))


def _rules(w, v, self, kind, slot, ability, rec, at, keep):
    """GoalRun's rules but the reach, in their order: (why, rec), GOING where the goal stands; keep
    reads the target's deaths at the first decision and holds them (check's memory)."""
    going = w("GoalRun.GOING")
    cap = v.present.shape[0]
    t = jnp.clip(slot, 0, cap - 1)
    alive_self = v.present[self] & v.alive[self]
    gone = (slot < 0) | (slot >= cap) | ~v.present[t] | ~v.alive[t]
    deaths = rec[at + _DEATHS]
    moved = keep & (deaths >= 0) & (v.deaths[t] != deaths)
    enemy = view.hostile(v, self, t)
    attacks = kind == w("Goal.ATTACK")
    side = jnp.where(attacks, ~enemy, enemy)
    cannot = jnp.where(attacks, attack_kind(w, ability) == w("Goals.NONE"), help_kind(w, ability) == w("Goals.NONE"))
    aimed = targeted(w, kind)
    why = jnp.where(~alive_self, w("GoalRun.DIED"), jnp.where(~aimed, going,
          jnp.where(gone | moved, w("GoalRun.GONE"), jnp.where(side, w("GoalRun.GONE"),
          jnp.where(ability < 0, w("GoalRun.NOTHING"), jnp.where(cannot, w("GoalRun.CANNOT"), going))))))
    reads = keep & alive_self & aimed & ~gone & (deaths < 0)
    return why, rec.at[at + _DEATHS].set(jnp.where(reads, v.deaths[t], deaths))


def _reached(w, d, v, self, slot):
    """Whether a walk reaches the goal's target now (Steering.reachable): its one reach test."""
    t = jnp.clip(slot, 0, v.present.shape[0] - 1)
    return walk.reachable(w, d, v.x[self], v.y[self], v.x[t], v.y[t])


def _end(w, rec, at, why):
    """The run ended for why, where it was going; ended stays."""
    ended = rec[at + _ENDED]
    return rec.at[at + _ENDED].set(jnp.where((ended == w("GoalRun.GOING")) & (why != w("GoalRun.GOING")), why, ended))


def check(w, d, v, self, kind, slot, ability, rec, at):
    """The goal's rules at its decision (GoalRun.check): (why, rec), GOING while it stands, else why it
    ended, from then on. A targeted goal no walk reaches for GIVEUP decisions in a row ends NOWALK."""
    going = w("GoalRun.GOING")
    was = rec[at + _ENDED]
    why, ruled = _rules(w, v, self, kind, slot, ability, rec, at, True)
    ruled = _end(w, ruled, at, why)
    reach = _reached(w, d, v, self, slot)
    lost = jnp.where(reach, 0, ruled[at + _LOST] + 1)
    counts = (why == going) & targeted(w, kind)
    ruled = ruled.at[at + _LOST].set(jnp.where(counts, lost, ruled[at + _LOST]))
    ruled = _end(w, ruled, at, jnp.where(counts & ~reach & (lost >= w("GoalRun.GIVEUP")), w("GoalRun.NOWALK"), going))
    rec = jnp.where(was != going, rec, ruled)
    return rec[at + _ENDED], rec


def stands(w, d, v, self, kind, slot, ability, rec, at):
    """Whether the goal stands now, counting nothing (GoalRun.stands): GOING, or why it could not, a
    targeted goal no walk reaches failing at once."""
    why, _ = _rules(w, v, self, kind, slot, ability, rec, at, False)
    nowalk = (why == w("GoalRun.GOING")) & targeted(w, kind) & ~_reached(w, d, v, self, slot)
    return jnp.where(nowalk, w("GoalRun.NOWALK"), why)


def act(w, d, v, self, kind, slot, ability, rec, at):
    """The goal's action at its decision, asked after check said GOING (GoalRun.act): its policy's;
    where that finished, the run ends (GONE for an attack, ARRIVED else) and answers a stop."""
    going, stop, done = w("GoalRun.GOING"), w("Actions.STOP"), w("Policy.DONE")
    p = at + POLICY
    walked, by_walk = go_to(w, d, v, self, rec, p)
    struck, by_attack = attack(w, d, v, self, slot, ability, rec, p)
    helped = assist(w, d, v, self, slot, ability)
    used = use(w, v, self)
    walks = (kind == w("Goal.WALK")) | (kind == w("Goal.SHOP"))
    attacks = kind == w("Goal.ATTACK")
    a = jnp.where(walks, walked, jnp.where(attacks, struck, jnp.where(kind == w("Goal.ASSIST"), helped, used)))
    after = jnp.where(walks, by_walk, jnp.where(attacks, by_attack, rec))
    finished = a == done
    after = _end(w, after, at, jnp.where(finished, jnp.where(targeted(w, kind) & attacks, w("GoalRun.GONE"), w("GoalRun.ARRIVED")), going))
    ended = rec[at + _ENDED] != going
    return jnp.where(ended | finished, stop, a), jnp.where(ended, rec, after)


def ended(rec, at):
    """Why a goal's run ended, GOING while it goes (GoalRun.ended)."""
    return rec[at + _ENDED]


def made(w, rec, at):
    """The run ended ARRIVED: an untargeted use or an assist's cast made, by its host (GoalRun.made)."""
    return _end(w, rec, at, w("GoalRun.ARRIVED"))
