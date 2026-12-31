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
import jax.numpy as jnp
import numpy as np

from . import core, gates, jmath, maps, step, view, walk

I32 = jnp.int32

#: Each part's words, in the order the game claims them (its claim's names).
WORDS = {
    "go_to": ("goTo.x", "goTo.y", "goTo.resolved", "goTo.stopping", "goTo.replaced"),
    "melee": ("select.last",),
    "attack": ("select.last",),
    "assist": (),
    "use": (),
    "goal_run": ("goalRun.deaths", "goalRun.lost", "goalRun.ended"),
    "rest": ("rest.following", "rest.roomDir"),
}


def word(words, name):
    """A word's place in a record's words, by its name: the one way a part finds a word it keeps,
    so no place is stated beside the names. A name the words do not hold is refused."""
    if words.count(name) != 1:
        raise core.Refused("%s is not one word of %s" % (name, list(words)))
    return words.index(name)


_GO_X, _GO_Y, _RESOLVED, _STOPPING, _REPLACED = (word(WORDS["go_to"], "goTo." + n)
                                                 for n in ("x", "y", "resolved", "stopping", "replaced"))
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


def _op_rows(w, holds):
    """Which rows of the ability table have an op that `holds` takes, of its kind, a100 and b, on the
    host as _kind_columns."""
    ops = {c: np.asarray(v) for c, v in w.tables["ability_ops"].items()}
    there = np.arange(ops["opKind"].shape[1]) < ops["count"][:, None]
    return (there & holds(ops["opKind"], ops["opA100"], ops["opB"])).any(axis=1)


def pulls(w, ability):
    """Whether the ability pulls those in its radius toward its caster (Goals.pulls)."""
    known, n, _ = _ability(w, ability)
    return known & jnp.asarray(_op_rows(w, lambda kind, a, b: (kind == w("AbilityOps.DRIFT")) & (b != 0)))[n]


def quickens(w, ability):
    """Whether the ability does nothing but let its caster walk faster for a while (Goals.quickens)."""
    known, n, t = _ability(w, ability)
    faster = jnp.asarray(_op_rows(w, lambda kind, a, b: (kind == w("AbilityOps.SPEED")) & (a > 0)))[n]
    return known & faster & (t["template"][n] == w("AbilityDef.TEMPLATE_RADIUS")) & (t["radius"][n] <= 0)


def runs_along(w, ability):
    """Whether the ability is an area that goes along with its walking caster and hurts those in it
    pulse after pulse (Goals.runsAlong)."""
    known, n, t = _ability(w, ability)
    hurts = jnp.asarray(_op_rows(w, lambda kind, a, b: kind == w("AbilityOps.DAMAGE")))[n]
    return known & hurts & (t["template"][n] == w("AbilityDef.TEMPLATE_RADIUS")) & (t["fix"][n] == 0) & (t["multi"][n] != 0) & (t["intervalMs"][n] > 0)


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


def blow_lead(w):
    """How many ticks ahead a bot or a goal looks for its blow's target (Policies.blowLead): a step
    past the state it sees, on the guess that both walk on. Its choice, and not the place the blow
    is judged at: a strike stops its striker, whose true box stands one stride short."""
    return w("World.BLOW_JUDGED")


def in_reach(w, v, self, i):
    """Whether a swing of self's meets i, where both stand or by the lead (blow_lead)
    (Policies.inReach); False for no i."""
    return _melee_box(w, v, self, i, 0) | _melee_box(w, v, self, i, blow_lead(w))


def casts_from(w, v, self, i, ability, kind):
    """Whether self, standing where it is, would cast the ability at i now, by its kind
    (Goals.castsFrom): the strike's box now, a shot's reach in sight, an area's radius by the lead, a
    sweep's box now or by the lead; False for no kind."""
    _, n, t = _ability(w, ability)
    strike = _melee_box(w, v, self, i, 0)
    shot = in_shot(w, v, self, i, ability)
    r = jnp.maximum(0, t["radius"][n].astype(I32) - w("Goals.MARGIN"))
    at = blow_lead(w)
    area = jmath.within(view.x_in(w, v, i, at), view.y_in(w, v, i, at), view.x_in(w, v, self, at), view.y_in(w, v, self, at), r)
    sweep = _in_sweep(w, v, self, i, ability, 0) | _in_sweep(w, v, self, i, ability, at)
    return jnp.where(kind == w("Goals.STRIKE"), strike, jnp.where(kind == w("Goals.TARGETED"), shot,
                     jnp.where(kind == w("Goals.AREA"), area, (kind == w("Goals.SWEEP")) & sweep)))


# --- the bots' parts an attack is made of ------------------------------------------------------------

def prey(v, self):
    """Whom a fighter may fight (Policies.prey): another, present, alive, its enemy by the core's rule."""
    every = jnp.arange(v.present.shape[0])
    return (every != self) & v.present & v.alive & view.hostile(v, self, every)


def nearest(v, self, ok):
    """The nearest to self of the characters `ok` holds, the lower slot of equals, or -1."""
    far = jnp.where(ok, jmath.dist2(v.x, v.y, v.x[self], v.y[self]), jnp.iinfo(I32).max)
    best = jnp.argmin(far).astype(I32)
    return jnp.where(ok[best], best, -1)


def go(w, d, v, self, tx, ty, keeping=True):
    """The one walk of every bot and goal (Policies.walk): self's step toward (tx, ty), from where it
    stands, round the tiles that would move it (walk.walk), keeping the direction it walks in, or
    where not `keeping` in the nearest at every decision. Nothing gives a walk its start."""
    going = jnp.where(keeping, v.move_dir[self], w("Directions.NONE"))
    return walk.walk(w, d, v.x[self], v.y[self], going, tx, ty, v.walk_px[self])


def reaches(w, d, v, self, i):
    """Whether the walk leads self to character i (Policies.reaches), over the ground or through
    teleports: the one reach test of the bots and the goals' runs."""
    at = (v.x[self], v.y[self], v.x[i], v.y[i])
    over = walk.reachable(w, d, *at)
    return over | walk.reachable_through(w, d, *at) if maps.has(d, "through_reach") else over


def leads(w, d, v, self):
    """To which characters the walk leads self (reaches of each), [characters]."""
    return jax.vmap(lambda i: reaches(w, d, v, self, i))(jnp.arange(v.present.shape[0], dtype=I32))


def hunted(w, d, v, self):
    """The enemy hunted (Policies.Nearest): the nearest the walk leads to, or -1."""
    return nearest(v, self, prey(v, self) & leads(w, d, v, self))


def _mate_stands(w, v, self, x, y, far):
    """Whether a living team mate stands within a capture's reach of each place [n] and nearer to it than
    one at the squared distance far, the lower slot of two equally near (Policies.mateStands)."""
    i, reach = jnp.arange(v.present.shape[0]), w.settings["balance"]["CAPTURE_RADIUS"]
    mates = (i != self) & v.present & v.alive & ~view.hostile(v, self, i)
    his = jmath.dist2(v.x[None, :], v.y[None, :], x[:, None], y[:, None])         # [n, characters]
    nearer = (his < far[:, None]) | ((his == far[:, None]) & (i < self))
    return (mates & (his <= reach * reach) & nearer).any(-1)


def point_walked_to(w, d, v, self, kept):
    """Where domination has a character walk (Policies.pointWalkedTo), given the point it walked to a
    decision ago (kept, -1 none): that one until the character dies, its team holds it, a mate nearer to it
    stands on it, or the one wanted now is less than half as far (FullBot.TURNSFOR). The one wanted now
    is the nearest its team does not hold and no mate nearer to it stands on, and the nearest it does not
    hold where every one is so taken, the first of equals (Policies.pointWanted). The point's number among
    the map's start points, -1 for none, x, y, and whether there is one. Of a domination round alone."""
    p = maps.capture_points(w, d, v.point_holder.shape[0])
    most, turns = jnp.iinfo(I32).max, w("FullBot.TURNSFOR")
    open_ = (p["present"] != 0) & (v.point_holder != v.team[self])
    far = jmath.dist2(p["x"], p["y"], v.x[self], v.y[self])
    free = open_ & ~_mate_stands(w, v, self, p["x"], p["y"], far)
    # The free ones before the others: with none free, the nearest open one
    some = jnp.where(free.any(), free, open_)
    now, had = jnp.argmin(jnp.where(some, far, most)).astype(I32), jnp.clip(kept, 0, far.shape[0] - 1)
    keeps = (kept == had) & free[had] & ~(turns * turns * far[now] < far[had])
    k, there = jnp.where(keeps, had, now), v.alive[self] & open_.any()
    return jnp.where(there, k, -1), p["x"][k], p["y"][k], there


def flag_wanted(w, v, self):
    """Where capture the flag wants a character next (Policies.flagWanted): carrying a flag, its own
    base; else its own flag where it lies; else the nearest opponent's flag that can be taken, at its
    base or lying (the lowest team of equals). A flag lying where the view does not tell is passed
    over; one at home is at its base, which everybody knows. x, y, whether there is such a place, and
    which of the three it is: (carrying, lying, taking), the first that holds."""
    teams = v.flag_state.shape[0]
    t = jnp.arange(teams, dtype=I32)
    mine = jnp.clip(v.team[self], 0, teams - 1)
    home = (v.flag_state == w("World.FLAG_HOME")) & (v.base_present != 0)
    dropped = (v.flag_state == w("World.FLAG_DROPPED")) & v.flag_known
    at_x, at_y = jnp.where(home, v.base_x, v.flag_x), jnp.where(home, v.base_y, v.flag_y)
    takes = (t != v.team[self]) & (t >= 1) & (home | dropped)
    k = jnp.argmin(jnp.where(takes, jmath.dist2(at_x, at_y, v.x[self], v.y[self]), jnp.iinfo(I32).max))
    carrying, lying, taking = v.carried[self] != 0, dropped[mine], takes[k]
    x = jnp.where(carrying, v.base_x[mine], jnp.where(lying, v.flag_x[mine], at_x[k]))
    y = jnp.where(carrying, v.base_y[mine], jnp.where(lying, v.flag_y[mine], at_y[k]))
    return x, y, jnp.where(carrying, v.base_present[mine] != 0, lying | taking), (carrying, lying, taking)


def target_index(self, i):
    """A target's place among the action space's targets: every slot but the actor's, in order
    (Policies.targetIndex)."""
    return jnp.where(i < self, i, i - 1)


def toward(w, d, v, self, i):
    """A walk toward i (Policies.moveToward, by go); a stop for no i."""
    j = jnp.maximum(i, 0)
    a = go(w, d, v, self, v.x[j], v.y[j])
    return jnp.where(i < 0, w("Actions.STOP"), a)


def step_back(w, d, v, self, i):
    """A step back from i, to come round facing it (Policies.stepBack); a stop for no i."""
    j = jnp.maximum(i, 0)
    a = walk.back_off(w, d, v.x[self], v.y[self], v.x[j] - v.x[self], v.y[j] - v.y[self])
    return jnp.where(i < 0, w("Actions.STOP"), a)


def close_in(w, d, v, self, i):
    """Closing on i (Policies.closeIn): within a step a step back, else a walk toward it, in the nearest
    direction from SQUARESUP on, since a strike's box stands where the striker faces; unless i is
    moving too, within two steps, and this slot is the one that holds (the lower, and the higher in
    every other HOLDWINDOW ticks): then a stop. A stop for no i."""
    j = jnp.maximum(i, 0)
    moving = (view.x_in(w, v, j, 1) != v.x[j]) | (view.y_in(w, v, j, 1) != v.y[j])
    far = view.distance(v, self, j)
    holds = (i > self) != ((jmath.div(v.tick, w("Policies.HOLDWINDOW")) & 1) == 1)
    near = w("Policies.MELEESTEP")
    walks = go(w, d, v, self, v.x[j], v.y[j], keeping=far > w("Steering.SQUARESUP"))
    moved = jnp.where(far <= near, step_back(w, d, v, self, i), walks)
    return jnp.where((i < 0) | (moving & holds & (far <= 2 * near)), w("Actions.STOP"), moved)


def strike(w, v, self, i):
    """A blow at i where self is ready, else a stop (Policies.strike): a use ahead for no i."""
    blow = jnp.where(i < 0, w("Actions.USE_UNTARGETED"), w("Actions.USE_ON_TARGET_FIRST") + target_index(self, i))
    return jnp.where(v.ready[self], blow, w("Actions.STOP"))


def melee(w, d, v, self, i, rec, at):
    """Close with i and strike the moment the box would land (Policies.melee: select(inReach,
    strike, closeIn)): its one word the branch it took last."""
    reach = in_reach(w, v, self, i)
    rec = rec.at[at + _LAST].set(reach.astype(I32))
    return jnp.where(reach, strike(w, v, self, i), close_in(w, d, v, self, i)), rec


# --- at rest ----------------------------------------------------------------------------------------

_FOLLOWING, _ROOM = (word(WORDS["rest"], "rest." + n) for n in ("following", "roomDir"))

#: The ways a decision at rest goes (rest), in the order it tells them.
RESTS = ("follow", "crowd step", "crowd kept", "crowd stuck", "stand")


def _make_room(w, d, v, self, ax, ay, kept):
    """A crowded step (Policies.Resting.makeRoom): the direction kept while it still fits, else the
    one, of the eight in their order, whose place GUARDCROWD on leaves the most room from the nearest
    living other, stays a step inside GUARDNEAR of where it rests and is walked to over ground that
    fires nothing (SafeRoute.clear); a stop where none gains. The action, the direction kept and
    whether it was the one kept from before."""
    p = lambda n: w("Policies." + n)
    crowd, near = p("GUARDCROWD"), p("GUARDNEAR") - p("MELEESTEP")
    every = jnp.arange(v.present.shape[0])
    others = (every != self) & v.present & v.alive
    room = lambda x, y: jnp.min(jnp.where(others, jmath.dist2(v.x, v.y, x, y), jnp.iinfo(I32).max))
    sx, sy = v.x[self], v.y[self]
    best, pick, fits = room(sx, sy), jnp.int32(-1), []
    for k, (ux, uy) in enumerate(list(zip(w("Directions.DX"), w("Directions.DY")))[:w("Directions.COUNT")]):
        reach = jmath.div(crowd * 7, 10) if ux != 0 and uy != 0 else crowd
        nx, ny = sx + ux * reach, sy + uy * reach
        fit = (jmath.dist2(nx, ny, ax, ay) <= near * near) & walk.clear_safe(w, d, sx, sy, nx, ny, length=crowd)
        fits.append(fit)
        r = room(nx, ny)
        better = fit & (r > best)
        pick, best = jnp.where(better, k, pick), jnp.where(better, r, best)
    keep = (kept >= 0) & jnp.stack(fits)[jnp.clip(kept, 0, len(fits) - 1)]
    way = jnp.where(keep, kept, pick)
    return jnp.where(way < 0, w("Actions.STOP"), w("Actions.MOVE_FIRST") + way).astype(I32), way.astype(I32), keep


def rest(w, d, v, self, x, y, m, goes, does, rec, at, there):
    """A decision at rest at (x, y), with nobody to go to (Policies.Resting.act), by a master m (-1
    none), where it does rest (does), and what its words keep where it does not (leaves: the crowded
    step begun is not gone on with): to the place at once farther from it than GUARDNEAR, on to
    GUARDFOLLOW, or on whatever the distance where told so (goes, Resting.goes); there it stands, and
    steps out of a crowd within GUARDCROWD where the crowding one is a lower slot or the master. there
    is the walk to the place (go). The action, its words after (from at) and its way, an index of RESTS."""
    p = lambda n: w("Policies." + n)
    sx, sy = v.x[self], v.y[self]
    dd = jmath.dist2(sx, sy, x, y)
    following = (rec[at + _FOLLOWING] != 0) | goes
    follows = (following & (dd > p("GUARDFOLLOW") ** 2)) | (dd > p("GUARDNEAR") ** 2)
    every = jnp.arange(v.present.shape[0])
    close = nearest(v, self, (every != self) & v.present & v.alive)
    crowded = (close >= 0) & (jmath.dist2(v.x[close], v.y[close], sx, sy) <= p("GUARDCROWD") ** 2) \
        & ((close < self) | (close == m))
    roomed, way, kept = _make_room(w, d, v, self, x, y, rec[at + _ROOM])
    action = jnp.where(follows, there, jnp.where(crowded, roomed, w("Actions.STOP")))
    out = rec.at[at + _FOLLOWING].set(jnp.where(does, follows, following).astype(I32))
    out = out.at[at + _ROOM].set(jnp.where(does & ~follows & crowded, way, -1).astype(I32))
    told = jnp.int32(RESTS.index("stand"))
    for cond, name in ((crowded, "crowd step"), (crowded & (way < 0), "crowd stuck"), (crowded & kept, "crowd kept"), (follows, "follow")):
        told = jnp.where(cond, RESTS.index(name), told)
    return action.astype(I32), out, told.astype(I32)


# --- the goals' parts ------------------------------------------------------------------------------

def _snap_reaches(w, d, x, y, cx, cy):
    """Whether a walk from (x, y) reaches (cx, cy) (Goals.reaches): walk.joined's answer from the
    walker's block held onto the map, or through teleport pads where the map's export holds their
    table."""
    x, y = jnp.asarray(x, I32), jnp.asarray(y, I32)
    reached = walk.joined(w, d, maps.held(w, d, maps.block(w, x), maps.block(w, y)), (maps.block(w, cx), maps.block(w, cy)))
    if not maps.has(d, "through_reach"):
        return reached
    return reached | walk.reachable_through(w, d, x, y, cx, cy)


def snap(w, d, x, y, tx, ty):
    """Where a walk from (x, y) to (tx, ty) goes (Goals.snap): the point where it can be stood on and
    a walk reaches it, else the walkable block middle within SEARCH blocks nearest it that a walk
    reaches, the nearer row and then column first on a tie. (found, sx, sy)."""
    x, y, tx, ty = (jnp.asarray(v, I32) for v in (x, y, tx, ty))
    here = step.walkable(w, d, tx, ty) & _snap_reaches(w, d, x, y, tx, ty)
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
    ok = (cx >= 0) & (cy >= 0) & step.walkable(w, d, cx, cy) & _snap_reaches(w, d, xs, ys, cx, cy)
    ex, ey = cx - tx[..., None], cy - ty[..., None]
    key = (ex * ex + ey * ey) * (side * side) + (oy + search) * side + (ox + search)
    best = jnp.argmin(jnp.where(ok, key, jnp.iinfo(I32).max), axis=-1)
    found = jnp.take_along_axis(ok, best[..., None], -1)[..., 0]
    sx = jnp.take_along_axis(cx, best[..., None], -1)[..., 0]
    sy = jnp.take_along_axis(cy, best[..., None], -1)[..., 0]
    return here | found, jnp.where(here, tx, sx), jnp.where(here, ty, sy)


def _carried(w, d, x, y, tx, ty):
    """Whether (tx, ty) is on a teleport tile and the walker at (x, y) within a block of where that
    leads (GoTo.carried): it stepped on the tile and was taken on, so its walk has ended. Nothing is
    asked where no map of the world has a teleport (through_reach's presence says it, never w.points,
    which names every kind on every map)."""
    if not maps.has(d, "through_reach"):
        return jnp.zeros((), bool)
    p = maps.points(w, d, "teleport")
    on = (p["present"] != 0) & (maps.block(w, p["x"]) == maps.block(w, tx)) & (maps.block(w, p["y"]) == maps.block(w, ty))
    k = jnp.argmax(on)
    return on[k] & jmath.within(x, y, p["dstX"][k], p["dstY"][k], 2 ** w.shift)


def go_to(w, d, v, self, rec, at):
    """A walk to the point in its words, stopping there (Goals.GoTo): at its first decision the point
    is snapped (a stop, then DONE, where nothing is reached); it stops within ARRIVE
    of the point, or where the teleport tile it walked to has taken it on (_carried); else it walks
    (go)."""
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
    # The game asks too whether the walk an order in flight still makes ends at the point, passes it or
    # covers it (GoTo.near, passed, within): with none in flight that walk is empty and each says no
    dx, dy, arrive = tx - x, ty - y, w("Goals.ARRIVE")
    arrived = _carried(w, d, x, y, tx, ty) | (dx * dx + dy * dy <= arrive * arrive)
    a = go(w, d, v, self, tx, ty)
    rec = rec.at[at + _STOPPING].set(jnp.where(lost | (~stopping & arrived), 1, rec[at + _STOPPING]))
    return jnp.where(lost, stop, jnp.where(stopping, done, jnp.where(arrived, stop, a))), rec


def _gone(v, self, i, enemy):
    """Whether i is no target of a goal that needs an enemy (or a friend): none, gone, dead, or of
    the other side."""
    j = jnp.maximum(i, 0)
    side = view.hostile(v, self, j)
    return (i < 0) | ~v.present[j] | ~v.alive[j] | (side != enemy)


def waits(w, why):
    """Whether a cast refused for this reason is taken later with nothing done but wait (Goals.waits):
    the cooldown, the lock, the target's protection."""
    return (why == w("World.CAST_COOLDOWN")) | (why == w("World.CAST_BUSY")) | (why == w("World.CAST_GUARDED"))


def _cast(w, v, self, i, ability, onward):
    """The order of a cast at i from where it reaches (Goals.cast): the use where the core would take
    it (view.cast_refusal), a stand while it has to wait, and else, the ability running already among
    the reasons, the walk on after the target (onward). An order the core refuses is never given."""
    why = view.cast_refusal(w, v, self, ability, i)
    order = jnp.where(gates.needs_target(w, ability), w("Actions.USE_ON_TARGET_FIRST") + target_index(self, i),
                      w("Actions.USE_UNTARGETED"))
    return jnp.where(why == w("World.CAST_OK"), order, jnp.where(waits(w, why), w("Actions.STOP"), onward))


def attack(w, d, v, self, i, ability, rec, at):
    """An attack on i with the ability (Goals.Attack), until it is gone, no longer an enemy, or the
    ability attacks nobody (DONE): the strike as melee strikes (its word at `at`), a shot or an area
    cast once in reach (_cast), else a walk toward i; a sweep once i is in its box, else closing
    in."""
    done = w("Policy.DONE")
    kind = attack_kind(w, ability)
    by_melee, after = melee(w, d, v, self, i, rec, at)
    can = casts_from(w, v, self, i, ability, kind)
    onward = jnp.where(kind == w("Goals.SWEEP"), close_in(w, d, v, self, i), toward(w, d, v, self, i))
    ordered = jnp.where(can, _cast(w, v, self, jnp.maximum(i, 0), ability, onward), onward)
    a = jnp.where(kind == w("Goals.STRIKE"), by_melee, jnp.where(kind == w("Goals.NONE"), done, ordered))
    gone = _gone(v, self, i, True)
    struck = ~gone & (kind == w("Goals.STRIKE"))
    return jnp.where(gone, done, a), jnp.where(struck, after, rec)


def assist(w, d, v, self, i, ability):
    """An assist of friend i with the ability (Goals.Assist): a cast at it once in reach and in sight
    (not at self), or round self once i is in its radius at landing (_cast); else a walk toward
    i; DONE once i is gone or no longer a friend, or the ability helps nobody."""
    done = w("Policy.DONE")
    kind = help_kind(w, ability)
    can = casts_from(w, v, self, i, ability, kind) & ((kind == w("Goals.AREA")) | (i != self))
    onward = toward(w, d, v, self, i)
    ordered = jnp.where(can, _cast(w, v, self, jnp.maximum(i, 0), ability, onward), onward)
    return jnp.where(_gone(v, self, i, False) | (kind == w("Goals.NONE")), done, ordered)


def use(w, v, self, ability):
    """An untargeted cast now (Goals.use): once the core would take it, a stop while it has to wait,
    DONE where waiting is no use, since it runs already."""
    why = view.cast_refusal(w, v, self, ability, -1)
    return jnp.where(why == w("World.CAST_OK"), w("Actions.USE_UNTARGETED"),
                     jnp.where(waits(w, why), w("Actions.STOP"), w("Policy.DONE")))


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
    nothing resolved, stopped or replaced; an attack's (Select): no branch taken
    (-1)."""
    walks = (kind == w("Goal.WALK")) | (kind == w("Goal.SHOP"))
    attacks = kind == w("Goal.ATTACK")
    rec = rec.at[at + _DEATHS].set(-1).at[at + _LOST].set(0).at[at + _ENDED].set(w("GoalRun.GOING"))
    p = at + POLICY
    for k, value in ((_GO_X, x), (_GO_Y, y), (_RESOLVED, 0), (_STOPPING, 0), (_REPLACED, 0)):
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
    """Whether the walk leads to the goal's target now (GoalRun.reaches, by reaches)."""
    return reaches(w, d, v, self, jnp.clip(slot, 0, v.present.shape[0] - 1))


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
    used = use(w, v, self, ability)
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
