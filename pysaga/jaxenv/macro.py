"""The macro layout's runner: one agent's macro, its record, its ticks and its decision points.

A learner of the macro layout chooses a macro at a decision point (a walk to a point, a cast on a
character, an untargeted use, an economy action, a stop or CONTINUE), and its runner carries the
macro out tick by tick on the world, as a player's click does: the goal's run (goals.py) decides on
its grid of GoalRun.EVERY ticks, on the view the agent observes. Between decision points the
learner's mask is CONTINUE alone; a decision point comes where the macro ended, an interrupt fired
on the agent's two observations, or the check came round.

The runner keeps everything in one record of int words a slot, the game's own words in its order
(the export's memory layout, held to WORDS by core.Record.offsets): the running goal and the goal
begun, the flags, the pace of the executor's grid, the goal's run in a region of its own, and with
interrupts the observation it compares with. Every function here is elementwise over one slot's
record, with each branch computed and chosen by jnp.where, so a decision is one program whatever
the runner decides.

decide (a decision's choice), tick (the world action of a tick about to be stepped), end (after a
decision's last tick: the next decision point) and observe (the running macro as the agent sees it,
the observation's last block) are the runner's four doors; base and begun are what decide asks of
whether a macro begins.
"""
import decimal

import jax
import jax.numpy as jnp

from . import core, encode, gates, goals, jmath, maps, pairs, step, view, walk
from .core import Refused

I32 = jnp.int32

#: A goal's words in a record (Goal.WORDS), in the game's order: set, then the goal's fields.
GOAL = ("set", "kind", "x", "y", "slot", "shop", "ability", "form", "which")

#: The runner's own words after its two goals, in the game's claim order (MacroRunner).
OWN = ("running", "castSent", "instant", "point", "sinceCheck", "held", "began", "decided", "last", "ending")

#: The executor's pace's words (DecisionPace).
PACE = ("pace.tickOf", "pace.mid", "pace.lastWindow")

#: The built-in masks and interrupts by name, each with the number of its parameters (MacroMasks,
#: MacroInterrupts). A name registered in Python on the game's side is no built-in and is refused.
MASKS = {"in_range": 0, "engage_radius": 1, "ready_only": 0, "enemies_only": 0, "no_continue": 0,
         "near_regions": 1, "safe_routes": 0, "can_begin": 0, "no_shop": 0, "no_items": 0,
         "no_progression": 0, "movement_only": 0, "combat_only": 0}
INTERRUPTS = {"damaged": 0, "enemy_seen": 0, "ally_down": 0, "low_health": 1}

#: The observed macro's kinds, in its block's order (MacroRunner.KINDS): a walk, an attack, an
#: assist, a use.
KINDS = 4


def words(observed):
    """The runner's words in the game's claim order, `observed` pairs of the observation kept for
    the interrupts (0 without): what core.Record.offsets holds the export's layout to."""
    out = tuple("macro.goal." + n for n in GOAL) + tuple("macro.begun." + n for n in GOAL)
    out += tuple("macro." + n for n in OWN) + PACE
    out += tuple("macro.run.%d" % k for k in range(goals.REGION))
    for k in range(observed):
        out += ("macro.prev.num.%d" % k, "macro.prev.den.%d" % k)
    return out


#: The macro layout's static part, a core.Static (split makes it): where each word is (at, by name),
#: the record's first words (first, a tuple), the masks and interrupts by name with their parameters
#: (an interrupt's fields by slot), the check, the observation's pairs kept for the interrupts
#: (observed, 0 without). Static, so a runner's export compiles one program whatever its record's
#: values.


def spec(text):
    """A mask's or an interrupt's name and its parameters in hundredths (MacroMasks.Spec): name or
    name(p, ...), each parameter a number no finer than hundredths."""
    s = text.strip()
    if "(" not in s:
        return s, ()
    if not s.endswith(")"):
        raise Refused("'%s' is not name or name(parameters)" % text)
    name, inner = s[:s.index("(")].strip(), s[s.index("(") + 1:-1].strip()
    params = []
    for p in (inner.split(",") if inner else ()):
        try:
            hundredths = decimal.Decimal(p.strip()).scaleb(2)
        except decimal.InvalidOperation:
            raise Refused("'%s': %s is not a number" % (text, p.strip()))
        if hundredths != hundredths.to_integral_value():
            raise Refused("'%s': %s is finer than hundredths" % (text, p.strip()))
        params.append(int(hundredths))
    return name, tuple(params)


#: The masks whose parameter counts pixels or regions, taken as the whole number it must be when the
#: mask is made (MacroMasks.whole): a mask decides in integers.
WHOLE = ("engage_radius", "near_regions")


def whole(path, text, hundredths):
    """A mask's parameter in hundredths as the whole number it must be, refused where it has a
    fraction (MacroMasks.whole)."""
    value = decimal.Decimal(hundredths).scaleb(-2)
    if value != value.to_integral_value():
        raise Refused("%s: the mask %s takes a whole number" % (path, text))
    return int(value)


def _reads(where, name, reads):
    """An interrupt's fields as the export resolved them for one slot (Export.actionSpace's "reads",
    MacroInterrupts.Names.indices): {field: (index, ...)}, one index for a field of its own
    ("self:health"), one an other block for "*:name", in block order; refused where the game found a
    field absent (-1), which its runner would have refused when it was made."""
    out = {}
    for field, at in reads.items():
        out[field] = tuple(int(k) for k in at)
        if min(out[field], default=0) < 0:
            raise Refused("%s: the interrupt %s reads the field %s, which the observation has not" % (where, name, field))
    return out


def runner(where, sc, space, records, prefix=()):
    """A macro runner's static part (Runner) from an action space as the export writes it
    (Export.actionSpace: the scenario's for its learners, a trained policy's for its own slot) and
    the records of the slots it runs, [(slot, core.Record)]: each the words `prefix` names (a trained
    policy's own, policy.RECORD) and then the runner's in the game's claim order, every slot's
    beginning with the same words. Refused where the layout is not the macro layout, where monsters
    play (a slot's targets would count them, which no macro trace holds), where a user's mask stands,
    and where a mask or an interrupt is no built-in. Each interrupt's fields are the export's (_reads),
    by slot; the observation the interrupts keep is as wide as the record's kept words say (the
    game's runner's observation), which end holds the package's to."""
    if space["layout"] != "macro":
        raise Refused("%s: the %s action layout has no macro runner" % (where, space["layout"]))
    if sc.get("monsters", 0) > 0:
        raise Refused("%s: monsters in the macro layout, whose targets would count them, which no macro trace holds yet" % where)
    if space.get("user"):
        raise Refused("%s: a mask registered in Python on the game's side is not ported" % where)
    masks, interrupts = [], []
    for text in space.get("masks") or ():
        name, params = spec(text)
        if MASKS.get(name) != len(params):
            raise Refused("%s: the mask %s is no built-in of %s parameters" % (where, text, MASKS.get(name, "its")))
        if name in WHOLE:
            params = tuple(whole(where, text, p) for p in params)
        masks.append((name, params))
    reads, agents = space.get("reads"), int(sc["agents"])
    for i, text in enumerate(space.get("interrupts") or ()):
        name, params = spec(text)
        if INTERRUPTS.get(name) != len(params):
            raise Refused("%s: the interrupt %s is no built-in of %s parameters" % (where, text, INTERRUPTS.get(name, "its")))
        if not isinstance(reads, list) or len(reads) != agents:
            raise Refused("%s: its action space carries no interrupt's fields by slot (\"reads\"): export it again" % where)
        interrupts.append((name, params, tuple(_reads(where, text, reads[s][i]) for s in range(agents))))
    at, first, observed = None, None, 0
    for slot, record in records:
        if record is None:
            raise Refused("%s: slot %d keeps no record, and a macro runner keeps one" % (where, slot))
        kept = sum(1 for n in record.names if str(n).startswith("macro.prev.num."))
        observed = kept if interrupts else 0
        at = record.offsets(tuple(prefix) + words(observed), "%s: slot %d's runner" % (where, slot))
        mine = tuple(int(v) for v in record.first)
        if first is None:
            first = mine
        elif mine != first:
            raise Refused("%s: slot %d's runner begins with other words than slot %d's" % (where, slot, records[0][0]))
    return core.Static(at=at, first=first, masks=tuple(masks), interrupts=tuple(interrupts),
                       check=int(space.get("check") or 0), observed=observed)


def of_policy(policies, role):
    """Whether a slot's role is a trained policy of the macro layout: it decides a macro at its rate,
    and its world actions are its own runner's, ticked inside the decision (env.split's two actors).
    policies are the export's trained policies by hash (core.Export.policies). The one test the
    package and the comparisons take."""
    return isinstance(role, dict) and "sha256" in role and policies[role["sha256"]][0]["layout"] == "macro"


def split(export):
    """The learners' runner's static part from the export (runner, of the scenario's action space and
    the learners' records). Refused where a slot is played by another than a learner or a trained
    policy: one of the macro layout keeps its own runner (env.split), one of the primitive layout
    none."""
    sc = export.scenario
    learners = []
    for slot, role in enumerate(sc["roles"]):
        if role == "learner":
            learners.append((slot, (export.memory or (None,) * len(sc["roles"]))[slot]))
        elif not (isinstance(role, dict) and "sha256" in role):
            raise Refused("%s: slot %d is played by %r, which the macro layout does not take beside its learners"
                          % (export.path, slot, role))
    return runner(export.path, sc, sc["actionSpace"], learners)


def fresh(m):
    """A slot's record at a reset: every word as the game claims it (MacroRunner.reset)."""
    return jnp.asarray(m.first, I32)


# ---- The record's words ----

def _get(m, rec, name):
    return rec[m.at[name]]


def _set(m, rec, name, value):
    return rec.at[m.at[name]].set(jnp.asarray(value, I32))


def _goal(m, rec, which):
    """A goal's words from the record, {field: word}: which is "goal" or "begun"."""
    base = m.at["macro.%s.set" % which]
    return {n: rec[base + k] for k, n in enumerate(GOAL)}


def _store(m, rec, which, g, on=True):
    """A goal written to its words where `on` (Goal.store): g a dict of the fields, or None for no goal
    (every word as claimed)."""
    base = m.at["macro.%s.set" % which]
    for k, n in enumerate(GOAL):
        value = m.first[base + k] if g is None else (1 if n == "set" else g[n])
        rec = rec.at[base + k].set(jnp.where(on, jnp.asarray(value, I32), rec[base + k]))
    return rec


def _clear(m, rec, on):
    """No macro (MacroRunner.clear): no goal, nothing running or sent, no beginning, not ending."""
    rec = _store(m, rec, "goal", None, on)
    for name, value in (("macro.running", 0), ("macro.castSent", 0), ("macro.began", -1), ("macro.ending", 0)):
        rec = jnp.where(on, _set(m, rec, name, value), rec)
    return rec


def _finish(m, rec, on):
    """The running macro ended (MacroRunner.finish): its run gone, shown one tick more."""
    for name, value in (("macro.running", 0), ("macro.castSent", 0), ("macro.ending", 1)):
        rec = jnp.where(on, _set(m, rec, name, value), rec)
    return rec


# ---- The walks' points (MacroActions) ----

def _c(w, name):
    return w("MacroActions." + name)


def walks(w):
    """The walk actions' first and count: the steps, the regions and the landmarks."""
    return _c(w, "STEP_FIRST"), _c(w, "SLOT_TARGET_FIRST") - _c(w, "STEP_FIRST")


def _nearest(points, present, x, y):
    """The present point nearest (x, y), the first on a tie: (found, px, py)."""
    dx, dy = points[0] - x, points[1] - y
    far = jnp.where(present, dx * dx + dy * dy, jnp.iinfo(I32).max)
    k = jnp.argmin(far)
    return present.any(), points[0][k], points[1][k]


def landmark(o, od, state, self, l):
    """Landmark l of agent self (MacroActions.landmark): (found, x, y). The nearest shop; the nearest
    start point of its team (Modes.startsAt); domination's capture points 0 to 3 in the map's order.
    In capture the flag, the nearest flag in the round of its own team (OWN_FLAG) or of another
    (ENEMY_FLAG) where the agent perceives it (encode.observed_flag)."""
    w, d = o.world, od["world"]
    x, y = step.pixel(w, state["posX"][self]), step.pixel(w, state["posY"][self])
    team = state["team"][self].astype(I32)
    out = (jnp.bool_(False), jnp.int32(0), jnp.int32(0))
    if core.present(w, d, "shop points"):
        shop = maps.points(w, d, "shop")
        got = _nearest((shop["x"], shop["y"]), shop["present"] != 0, x, y)
        out = tuple(jnp.where(l == _c(w, "SHOP"), a, b) for a, b in zip(got, out))
    if "spawn" in w.points:
        spawn = maps.points(w, d, "spawn")
        capture = maps.capture_points(w, d, spawn["present"].shape[0])["present"] != 0
        if w.scenario["modeName"] in ("dm", "ma"):                           # Modes.everyPoint
            starts = spawn["present"] != 0
        else:
            starts = (spawn["present"] != 0) & ~capture & (spawn["team"] > 0) & (spawn["team"] == team)
        got = _nearest((spawn["x"], spawn["y"]), starts, x, y)
        out = tuple(jnp.where(l == _c(w, "START"), a, b) for a, b in zip(got, out))
        if w.scenario["modeName"] == "dom":
            rows = _c(w, "CAPTURES")
            cap = maps.capture_points(w, d, max(rows, spawn["present"].shape[0]))
            rank = jnp.cumsum(cap["present"]) - 1
            for k in range(rows):
                hit = (cap["present"] != 0) & (rank == k)
                got = (hit.any(), jnp.sum(jnp.where(hit, cap["x"], 0)), jnp.sum(jnp.where(hit, cap["y"], 0)))
                out = tuple(jnp.where(l == _c(w, "CAPTURE") + k, a, b) for a, b in zip(got, out))
    if w.scenario["modeName"] == "ctf":
        team = state["team"][self]
        teams = state["flagState"].shape[0]
        me = jnp.asarray([self])
        seen = [observed_flag_of(o, od, state, me, t) for t in range(1, teams)]
        for which, own in (("OWN_FLAG", True), ("ENEMY_FLAG", False)):
            ok = jnp.stack([s[0] & s[3] & ((team == t) == own) for t, s in zip(range(1, teams), seen)])
            got = _nearest((jnp.stack([s[1] for s in seen]), jnp.stack([s[2] for s in seen])), ok, x, y)
            out = tuple(jnp.where(l == _c(w, which), a, b) for a, b in zip(got, out))
    return out


def observed_flag_of(o, od, state, me, t):
    """Team t's flag as the one observer me perceives it: (seen, x, y, in the round), scalars."""
    seen, x, y, live = encode.observed_flag(o, od, state, me, t)
    return seen[0], x, y, live


def aimed_at(o, od, state, self, a):
    """Where walk action a of agent self aims (MacroActions.aimedAt): (found, x, y). A step two blocks
    in a direction; a region's middle, none past the map's edge; a landmark."""
    w = o.world
    x, y = step.pixel(w, state["posX"][self]), step.pixel(w, state["posY"][self])
    dx, dy, _ = step.direction_tables(w)
    first = _c(w, "STEP_FIRST")
    k = jnp.clip(a - first, 0, dx.shape[0] - 1)
    stepped = (jnp.bool_(True), x + _c(w, "STEPPX") * dx[k], y + _c(w, "STEPPX") * dy[k])
    r = a - _c(w, "REGION_FIRST")
    side, px = _c(w, "REGION_SIDE"), _c(w, "REGIONPX")
    gx, gy = jmath.floor_mod(r, side), jmath.div(r, side)
    cols, rows = maps.size(w, od["world"])
    inside = (gx * px < jmath.shl(cols, w.shift)) & (gy * px < jmath.shl(rows, w.shift))
    region = (inside, gx * px + jmath.div(px, 2), gy * px + jmath.div(px, 2))
    marked = landmark(o, od, state, self, a - _c(w, "LANDMARK_FIRST"))
    is_step = a < _c(w, "REGION_FIRST")
    is_region = a < _c(w, "LANDMARK_FIRST")
    return tuple(jnp.where(is_step, s, jnp.where(is_region, g, l)) for s, g, l in zip(stepped, region, marked))


def walk_point(o, od, state, self, a):
    """Walk action a's point, snapped to where a walk from the agent reaches (MacroActions.walkPoint,
    Goals.snap): (found, x, y)."""
    w, d = o.world, od["world"]
    found, tx, ty = aimed_at(o, od, state, self, a)
    x, y = step.pixel(w, state["posX"][self]), step.pixel(w, state["posY"][self])
    snapped, sx, sy = goals.snap(w, d, x, y, tx, ty)
    return found & snapped, sx, sy


def stands_at(w, state, self, x, y):
    """Whether (x, y) lies in the block the agent stands in (MacroActions.standsAt)."""
    px, py = step.pixel(w, state["posX"][self]), step.pixel(w, state["posY"][self])
    return (maps.block(w, x) == maps.block(w, px)) & (maps.block(w, y) == maps.block(w, py))


def walk_form(w, a):
    """A walk action's form and which (MacroActions.walkForm, walkWhich)."""
    is_step, is_region = a < _c(w, "REGION_FIRST"), a < _c(w, "LANDMARK_FIRST")
    form = jnp.where(is_step, w("Goal.STEP"), jnp.where(is_region, w("Goal.REGION"), w("Goal.LANDMARK")))
    which = a - jnp.where(is_step, _c(w, "STEP_FIRST"), jnp.where(is_region, _c(w, "REGION_FIRST"), _c(w, "LANDMARK_FIRST")))
    return form, which


# ---- The action space ----

def use_first(w, targets):
    return _c(w, "SLOT_TARGET_FIRST") + _c(w, "SLOTS") * max(0, targets)


def economy_first(w, targets):
    return use_first(w, targets) + _c(w, "SLOTS")


def total(w, targets):
    """The macro layout's action count (MacroActions.total)."""
    return economy_first(w, targets) + w("Actions.ECONOMY")


# ---- The base mask (ObsEncoder.macroMoves, macroOrders) ----

def base(o, od, st, f, progression=None):
    """Every agent's base mask of the macro layout, [agents, total] as 0 or 1: CONTINUE always; for an
    agent present, alive and neither stunned nor thrown on the state phase 2 meets, STOP and each walk
    that aims at a point; on the state as it stands, a slot on a character present, alive and seen
    that its ability can hurt (an enemy) or help (a friend), a use of a slot whose untargeted ability
    the world would cast now, and the economy's blocks as the primitive layout offers them, progression's
    opened by `progression` where given (a trained policy's encoder's own flag, encode.mask_as)."""
    w, wd = o.world, od["world"]
    n, cap = w.agents, w.capacity
    targets = encode.described(w)
    out = jnp.zeros((n, total(w, targets)), I32)
    out = out.at[:, _c(w, "CONTINUE")].set(1)
    # The moves, on the state phase 2 meets (World.atActions): phases 0 and 1, the door encode.mask asks by
    adv, _, _ = step.before_actions(w, wd, st, None, f.sees)
    free = (adv["present"] != 0) & (adv["alive"] != 0) & ~((adv["lockTicks"] > 0) | (adv["kbRemaining"] > 0))
    first, count = walks(w)
    aims = jnp.arange(first, first + count, dtype=I32)
    for me in range(n):
        found = jax.vmap(lambda a: aimed_at(o, od, adv, me, a)[0])(aims)
        out = out.at[me, _c(w, "STOP")].set(free[me].astype(I32))
        out = out.at[me, first:first + count].set((free[me] & found).astype(I32))
    # The orders, on the state as it stands
    me = jnp.arange(n)
    present = st["present"][:n] != 0
    able = present & (st["alive"][:n] != 0) & ~((st["lockTicks"][:n] > 0) | (st["kbRemaining"][:n] > 0))
    ids = encode.others(o, st)                                                   # [agents, targets]
    t = jnp.clip(ids, 0, cap - 1)
    seen = (ids >= 0) & ((f.every[me[:, None], t] & w("ObsLayout.POSITION")) != 0)
    bar = st["hotbar"][:n]                                                       # [agents, slots]
    slots = _c(w, "SLOTS")
    ab = core.table(w, "abilities")
    rows = core.rows(w, "abilities")
    held = (bar >= 0) & (bar < rows)
    row = jnp.clip(bar, 0, rows - 1)
    executable = held & (ab["present"][row] != 0) & (ab["supported"][row] != 0)
    hurts = goals.attack_kind(w, bar) != w("Goals.NONE")
    helps = goals.help_kind(w, bar) != w("Goals.NONE")
    enemy = gates.offends(st, me[:, None], t)                                   # [agents, targets]
    on = (able[:, None] & seen & (st["alive"][t] != 0) & (ids != me[:, None]))[:, :, None] \
        & executable[:, None, :] & jnp.where(enemy[:, :, None], hurts[:, None, :], helps[:, None, :])
    st0 = _c(w, "SLOT_TARGET_FIRST")
    out = out.at[:, st0:st0 + slots * targets].set(on.reshape(n, -1).astype(I32))
    untargeted = executable & ~gates.needs_target(w, bar) & gates.castable(w, wd, st, f.sees, me[:, None], bar, -1)
    u0 = use_first(w, targets)
    out = out.at[:, u0:u0 + slots].set((present[:, None] & untargeted).astype(I32))
    # The economy: the primitive layout's blocks, moved to the macro layout's place
    prim = encode.mask_economy(o, od, st, f)
    if progression is not None:
        prim = encode.mask_as(o, od, st, prim, progression)
    e0, e1 = step.economy_first(o, targets), economy_first(w, targets)
    return out.at[:, e1:e1 + w("Actions.ECONOMY")].set(prim[:, e0:e0 + w("Actions.ECONOMY")] * present[:, None].astype(I32))


# ---- Whether a macro begins (MacroRunner.begun) ----

def ability_of(w, v, self, ability):
    """The ability a goal's run reads (GoalRun.abilityOf): the selected one for Goal.SELECTED, else the
    one in its hotbar slot."""
    slot = jnp.clip(ability, 0, v.hotbar.shape[1] - 1)
    return jnp.where(ability == w("Goal.SELECTED"), v.selected[self], v.hotbar[self, slot])


def _walk_points(o, od, st, self):
    """Every walk action's snapped point (walk_point), each walk once: (found, px, py), [walks]."""
    first, count = walks(o.world)
    return jax.vmap(lambda a: walk_point(o, od, st, self, a))(jnp.arange(first, first + count, dtype=I32))


def begun(o, od, st, v, ids, base_row, self, a, points=None):
    """The goal action a of agent self begins now (MacroRunner.begun): (begins, goal), where goal is a
    dict of Goal's fields. On the state as it stands; base_row the agent's base mask; v the agent's
    observed view; ids its others. A walk's snapped point, not where it stands (points: every
    walk's, _walk_points, where a caller asks of many actions; snapped here where it is None); a
    slot on the character block k names, an attack where it is an enemy and an assist else; a use;
    and any only where its run stands on the observed view (GoalRun.stands)."""
    w, wd = o.world, od["world"]
    targets = encode.described(w)
    first, count = walks(w)
    st0, u0, e0 = _c(w, "SLOT_TARGET_FIRST"), use_first(w, targets), economy_first(w, targets)
    slots = _c(w, "SLOTS")
    is_walk = (a >= first) & (a < first + count)
    is_slot = (a >= st0) & (a < u0)
    is_use = (a >= u0) & (a < e0)
    if points is None:
        found, px, py = walk_point(o, od, st, self, jnp.clip(a, first, first + count - 1))
    else:
        found, px, py = (p[jnp.clip(a - first, 0, count - 1)] for p in points)
    form, which = walk_form(w, jnp.clip(a, first, first + count - 1))
    k, s = jmath.div(a - st0, slots), jmath.floor_mod(a - st0, slots)
    t = ids[jnp.clip(k, 0, max(targets - 1, 0))] if targets > 0 else jnp.int32(-1)
    enemy = view.hostile(v, self, jnp.clip(t, 0, w.capacity - 1))
    none = jnp.int32(-1)
    kind = jnp.where(is_walk, w("Goal.WALK"), jnp.where(is_slot, jnp.where(enemy, w("Goal.ATTACK"), w("Goal.ASSIST")), w("Goal.USE")))
    g = {"kind": kind,
         "x": jnp.where(is_walk, px, 0), "y": jnp.where(is_walk, py, 0),
         "slot": jnp.where(is_slot, t, none), "shop": none,
         "ability": jnp.where(is_walk, w("Goal.SELECTED"), jnp.where(is_slot, s, a - u0)),
         "form": jnp.where(is_walk, form, w("Goal.POINT")), "which": jnp.where(is_walk, which, 0)}
    ok = (is_walk & found & ~stands_at(w, st, self, px, py)) | (is_slot & (t >= 0)) | is_use
    ok = ok & (base_row[jnp.clip(a, 0, base_row.shape[0] - 1)] != 0)
    region = goals.begin(w, kind, g["x"], g["y"], jnp.zeros((goals.REGION,), I32), 0)
    stands = goals.stands(w, wd, v, self, kind, g["slot"], ability_of(w, v, self, g["ability"]), region, 0)
    return ok & (stands == w("GoalRun.GOING")), g


# ---- The final mask (MacroRunner.combine, MacroMasks) ----

#: The layout's groups in index order (MacroActions.groupNames): what the group masks switch.
GROUPS = ("continue", "stop", "step", "region", "landmark", "use_on", "use",
          "learn", "place", "clear", "spend", "buy", "item")


def groups(w, targets):
    """Each group's first index and size for `targets` other characters (MacroActions.groups)."""
    e = economy_first(w, targets)
    a = lambda n: w("Actions." + n)
    return dict(zip(GROUPS, (
        (_c(w, "CONTINUE"), 1), (_c(w, "STOP"), 1), (_c(w, "STEP_FIRST"), _c(w, "STEPS")),
        (_c(w, "REGION_FIRST"), _c(w, "REGIONS")), (_c(w, "LANDMARK_FIRST"), _c(w, "LANDMARKS")),
        (_c(w, "SLOT_TARGET_FIRST"), _c(w, "SLOTS") * max(0, targets)), (use_first(w, targets), _c(w, "SLOTS")),
        (e + a("ECON_LEARN"), a("LEARN_ROWS")), (e + a("ECON_PLACE"), a("LEARN_ROWS")),
        (e + a("ECON_CLEAR"), a("SLOTS")), (e + a("ECON_SPEND"), a("STATS")),
        (e + a("ECON_BUY"), a("BUY_SLOTS")), (e + a("ECON_ITEM"), a("BAG_SLOTS")))))


def _within_groups(w, targets, size, names):
    """[size] whether an action lies in one of the groups named."""
    a = jnp.arange(size)
    out = jnp.zeros((size,), bool)
    for n in names:
        first, count = groups(w, targets)[n]
        out = out | ((a >= first) & (a < first + count))
    return out


def _slot_target(w, targets, row):
    """The row's slot-on-target block as [targets, slots] (MacroActions.slotOn: k * SLOTS + s)."""
    st0, slots = _c(w, "SLOT_TARGET_FIRST"), _c(w, "SLOTS")
    return row[st0:st0 + slots * targets].reshape(targets, slots)


def _with_slot_target(w, targets, row, block):
    st0, slots = _c(w, "SLOT_TARGET_FIRST"), _c(w, "SLOTS")
    return row.at[st0:st0 + slots * targets].set(block.reshape(-1))


def apply_mask(name, params, o, od, st, v, ids, self, row):
    """One built-in mask on agent self's row (MacroMasks' built-ins), held to removing: an action it
    leaves on was on before (MacroRunner.only)."""
    w, wd = o.world, od["world"]
    targets = encode.described(w)
    size = row.shape[0]
    t = jnp.clip(ids, 0, w.capacity - 1)
    keep = jnp.ones((size,), bool)
    if name == "in_range":
        bar = st["hotbar"][self]
        slots = _c(w, "SLOTS")
        def casts(i, k):
            ab = bar[k]
            kind = jnp.where(view.hostile(v, self, i), goals.attack_kind(w, ab), goals.help_kind(w, ab))
            return goals.casts_from(w, v, self, i, ab, kind)
        ok = jax.vmap(lambda i: jax.vmap(lambda k: casts(i, k))(jnp.arange(slots)))(t)     # [targets, slots]
        held = (bar[:slots] >= 0) & (bar[:slots] < core.rows(w, "abilities"))
        on = ok | ~held[None, :]
        keep = _with_slot_target(w, targets, keep, on)
    elif name == "engage_radius":
        px = params[0]
        x, y = step.pixel(w, st["posX"]), step.pixel(w, st["posY"])
        near = jmath.within(x[t], y[t], x[self], y[self], px) | (ids < 0)
        keep = _with_slot_target(w, targets, keep, jnp.broadcast_to(near[:, None], (targets, _c(w, "SLOTS"))))
    elif name == "ready_only":
        first, last = _c(w, "SLOT_TARGET_FIRST"), economy_first(w, targets)
        a = jnp.arange(size)
        keep = v.ready[self] | (a < first) | (a >= last)
    elif name == "enemies_only":
        foe = jax.vmap(lambda i: view.hostile(v, self, i))(t) | (ids < 0)
        keep = _with_slot_target(w, targets, keep, jnp.broadcast_to(foe[:, None], (targets, _c(w, "SLOTS"))))
    elif name == "no_continue":
        others = jnp.arange(size) != _c(w, "CONTINUE")
        keep = keep.at[_c(w, "CONTINUE")].set(~jnp.any(others & (row != 0)))
    elif name == "near_regions":
        n = params[0]
        px = _c(w, "REGIONPX")
        cx = jmath.div(step.pixel(w, st["posX"][self]), px)
        cy = jmath.div(step.pixel(w, st["posY"][self]), px)
        g = jnp.arange(_c(w, "REGIONS"))
        gx, gy = jmath.floor_mod(g, _c(w, "REGION_SIDE")), jmath.div(g, _c(w, "REGION_SIDE"))
        near = jnp.maximum(jnp.abs(gx - cx), jnp.abs(gy - cy)) <= n
        r0 = _c(w, "REGION_FIRST")
        keep = keep.at[r0:r0 + _c(w, "REGIONS")].set(near)
    elif name == "safe_routes":
        first, count = walks(w)
        x, y = step.pixel(w, st["posX"][self]), step.pixel(w, st["posY"][self])
        found, px, py = _walk_points(o, od, st, self)
        keep = keep.at[first:first + count].set(found & walk.safe_route(w, wd, x, y, px, py))
    elif name == "can_begin":
        a = jnp.arange(size)
        goal = (a >= _c(w, "STEP_FIRST")) & (a < economy_first(w, targets))
        points = _walk_points(o, od, st, self)
        begins = jax.vmap(lambda x: begun(o, od, st, v, ids, row, self, x, points)[0])(a)
        keep = ~goal | (row == 0) | begins
    elif name == "no_shop":
        keep = ~_within_groups(w, targets, size, ("buy",))
        keep = keep.at[_c(w, "LANDMARK_FIRST") + _c(w, "SHOP")].set(False)
    elif name == "no_items":
        keep = ~_within_groups(w, targets, size, ("item",))
    elif name == "no_progression":
        keep = ~_within_groups(w, targets, size, ("learn", "place", "clear", "spend"))
    elif name == "movement_only":
        keep = _within_groups(w, targets, size, ("continue", "stop", "step", "region", "landmark"))
    elif name == "combat_only":
        keep = _within_groups(w, targets, size, ("continue", "stop", "use_on", "use"))
    else:
        raise Refused("the mask %s is not ported" % name)
    return jnp.where(keep, row, 0)


def final_mask(m, o, od, st, v, ids, base_row, self, rec):
    """Agent self's final mask (MacroRunner.combine): off a decision point CONTINUE alone; at one the
    base row narrowed by each mask in the layout's order, CONTINUE standing where none is left."""
    w = o.world
    row = base_row
    for name, params in m.masks:
        row = apply_mask(name, params, o, od, st, v, ids, self, row)
    cont = _c(w, "CONTINUE")
    row = jnp.where(jnp.any(row != 0), row, row.at[cont].set(1))
    only = jnp.zeros_like(row).at[cont].set(1)
    return jnp.where(_get(m, rec, "macro.point") != 0, row, only)


# ---- The four doors ----

def decide(m, o, od, st, v, ids, base_row, self, rec, a):
    """The agent's action for this decision (MacroRunner.decide): the record after it. Not at a
    decision point everything counts as CONTINUE. CONTINUE keeps a macro running (with none, the agent
    stands); STOP ends it and stops; an economy action is the next tick's world action and keeps the
    decision point; a macro that begins (begun) becomes the running goal, its run fresh in its region,
    the goal begun riding on its first tick; one that would make nothing counts as CONTINUE."""
    w = o.world
    targets = encode.described(w)
    point = _get(m, rec, "macro.point") != 0
    rec = _set(m, rec, "macro.decided", point)
    rec = _set(m, rec, "macro.last", _c(w, "CONTINUE"))
    running = _get(m, rec, "macro.goal.set") != 0
    keeps = point & (a == _c(w, "CONTINUE")) & running & (_get(m, rec, "macro.ending") == 0)
    rec = jnp.where(keeps, _set(m, rec, "macro.point", 0), rec)
    stops = point & (a == _c(w, "STOP"))
    stopped = _clear(m, rec, True)
    stopped = _set(m, stopped, "macro.instant", w("Actions.STOP"))
    rec = jnp.where(stops, _set(m, stopped, "macro.last", a), rec)
    economy = point & (a >= economy_first(w, targets))
    learn = step.economy_first(w, step.action_targets(w))
    bought = _set(m, rec, "macro.instant", learn + a - economy_first(w, targets))
    rec = jnp.where(economy, _set(m, bought, "macro.last", a), rec)
    goal_action = point & (a >= _c(w, "STEP_FIRST")) & (a < economy_first(w, targets))
    starts, g = begun(o, od, st, v, ids, base_row, self, a)
    on = goal_action & starts
    began = _store(m, rec, "goal", g)
    began = goals.begin(w, g["kind"], g["x"], g["y"], began, m.at["macro.run.0"])
    for name, value in (("macro.running", 1), ("pace.tickOf", 0), ("pace.mid", 0),
                        ("pace.lastWindow", m.first[m.at["pace.lastWindow"]]), ("macro.castSent", 0),
                        ("macro.instant", -1), ("macro.began", st["tick"]), ("macro.point", 0),
                        ("macro.sinceCheck", 0), ("macro.last", a), ("macro.ending", 0)):
        began = _set(m, began, name, value)
    began = _store(m, began, "begun", g)
    return jnp.where(on, began, rec)


def tick(m, o, od, st, v, self, rec):
    """The tick about to be stepped (MacroRunner.tick): (world action, record). The goal begun rides
    on its first tick and is cleared. An instant action first; a macro that ended on the tick before
    is gone from this one; with no run, NOOP; else the executor on its grid (goal_tick). v is the
    agent's observed view at its host's lag."""
    w = o.world
    rec = _store(m, rec, "begun", None)
    instant = _get(m, rec, "macro.instant")
    has_instant = instant >= 0
    after_instant = _set(m, rec, "macro.instant", -1)
    rec = _clear(m, rec, _get(m, rec, "macro.ending") != 0)
    running = _get(m, rec, "macro.running") != 0
    a, ran = goal_tick(m, w, od["world"], st, v, self, rec)
    action = jnp.where(has_instant, instant, jnp.where(running, a, w("Actions.NOOP")))
    rec = jnp.where(has_instant, after_instant, jnp.where(running, ran, rec))
    return action.astype(I32), rec


def goal_tick(m, w, d, st, v, self, rec):
    """The running goal's action for the tick (MacroRunner.goalTick): (action, record). On its grid
    (the pace's window of the tick seen, DecisionPace.dueAt): a cast sent ends the run made; a run
    whose rules end it finishes, the rules' memory kept where it goes on. A slotted goal selects its
    slot first, on any tick. Off the grid, NOOP; on it, the run's act, a cast of an assist or a use
    marked sent, and a run its act ended finished."""
    g = _goal(m, rec, "goal")
    window = jmath.floor_div(v.tick, w("GoalRun.EVERY"))
    due = window > _get(m, rec, "pace.lastWindow")
    rec = jnp.where(due, _set(m, rec, "pace.lastWindow", window), rec)
    run0, run1 = m.at["macro.run.0"], m.at["macro.run.0"] + goals.REGION
    ability = ability_of(w, v, self, g["ability"])
    sent = due & (_get(m, rec, "macro.castSent") != 0)
    made = _finish(m, rec.at[run0:run1].set(goals.made(w, rec[run0:run1], 0)), True)
    why, region = goals.check(w, d, v, self, g["kind"], g["slot"], ability, rec[run0:run1], 0)
    checks = due & ~sent
    rec = jnp.where(checks, rec.at[run0:run1].set(region), rec)
    ends = checks & (why != w("GoalRun.GOING"))
    slotted = (g["kind"] == w("Goal.ATTACK")) | (g["kind"] == w("Goal.ASSIST")) | (g["kind"] == w("Goal.USE"))
    selects = slotted & (st["selectedSlot"][self].astype(I32) != g["ability"])
    a, region = goals.act(w, d, v, self, g["kind"], g["slot"], ability, rec[run0:run1], 0)
    acted = rec.at[run0:run1].set(region)
    finished = goals.ended(region, 0) != w("GoalRun.GOING")
    cast = (a == w("Actions.USE_UNTARGETED")) | ((a >= w("Actions.USE_ON_TARGET_FIRST")) & (a < step.economy_first(w, step.action_targets(w))))
    marks = cast & ((g["kind"] == w("Goal.ASSIST")) | (g["kind"] == w("Goal.USE")))
    acted = jnp.where(finished, _finish(m, acted, True), jnp.where(marks, _set(m, acted, "macro.castSent", 1), acted))
    stop = w("Actions.STOP")
    action = jnp.where(sent | ends, stop, jnp.where(selects, w("Actions.SLOT_FIRST") + g["ability"],
                       jnp.where(~due, w("Actions.NOOP"), jnp.where(finished, stop, a))))
    out = jnp.where(sent, made, jnp.where(ends, _finish(m, rec, True), jnp.where(selects | ~due, rec, acted)))
    return action, out


def end(m, w, rec, now_num, now_den, self):
    """Whether the next decision is a decision point (MacroRunner.end): the record after it. With
    interrupts, the observation now is compared with the one kept (where one is held and a macro
    runs) and kept in its place. A decision point where no macro runs, one ended, or an interrupt
    fired; else, with a check, one where the decisions since the last point reach it."""
    fired = jnp.bool_(False)
    if m.interrupts:
        held = (_get(m, rec, "macro.held") != 0) & (_get(m, rec, "macro.goal.set") != 0)
        prev_num, prev_den = kept(m, rec)
        for name, params, fields in m.interrupts:
            fired = fired | (held & fires(name, params, fields[self], prev_num, prev_den, now_num, now_den))
        p0 = m.at["macro.prev.num.0"]
        if now_num.shape[0] != m.observed:
            raise Refused("the observation is %d pairs, and the runner's record keeps %d (the game's runner's observation)"
                          % (now_num.shape[0], m.observed))
        both = jnp.stack([now_num, now_den], axis=-1).reshape(-1).astype(I32)
        rec = rec.at[p0:p0 + both.shape[0]].set(both)
        rec = _set(m, rec, "macro.held", 1)
    point = (_get(m, rec, "macro.goal.set") == 0) | (_get(m, rec, "macro.ending") != 0) | fired
    to_point = _set(m, _set(m, rec, "macro.point", 1), "macro.sinceCheck", 0)
    if m.check > 0:
        counting = _get(m, rec, "macro.point") == 0
        since = _get(m, rec, "macro.sinceCheck") + 1
        counted = _set(m, rec, "macro.sinceCheck", since)
        counted = jnp.where(since >= m.check, to_point, counted)
        other = jnp.where(counting, counted, rec)
    else:
        other = rec
    return jnp.where(point, to_point, other)


def end_words(m):
    """The record's places end writes: the decision point and the decisions counted since the last
    check, and with interrupts the observation kept and that one is held. A trace writes a slot's
    record after each tick, before end, so a record carried past a decision is compared without them
    (env_test) and end is judged through the next decision; macro_test holds end to these places."""
    out = [m.at["macro.point"], m.at["macro.sinceCheck"]]
    if m.interrupts:
        p0 = m.at["macro.prev.num.0"]
        out += [m.at["macro.held"]] + list(range(p0, p0 + 2 * m.observed))
    return tuple(out)


def observed_words(m):
    """The record's places observe reads: the running goal's words (_goal's "goal", GOAL's order). An
    agent's observation is made before end on a decision's record (env's macro policy, a learner's
    decision), which is the same answer only while these and end_words are apart (macro_test holds it)."""
    base = m.at["macro.goal.set"]
    return tuple(range(base, base + len(GOAL)))


def kept(m, rec):
    """The observation the record keeps for the interrupts: (num, den), each [observed]."""
    p0 = m.at["macro.prev.num.0"]
    both = rec[p0:p0 + 2 * m.observed].reshape(m.observed, 2)
    return both[:, 0], both[:, 1]


def fires(name, params, fields, pn, pd, nn, nd):
    """Whether an interrupt fires between the observation kept (pn, pd) and the one now (nn, nd)
    (MacroInterrupts): damaged, a lower share of health; low_health(f), health falling below f of
    its most; enemy_seen, an enemy's position newly known; ally_down, a friend known alive and now
    known dead."""
    if name in ("damaged", "low_health"):
        h = fields["self:health"][0]
        if name == "damaged":
            return nn[h] * pd[h] < pn[h] * nd[h]
        f = params[0]
        at_least = lambda n_, d_: 100 * n_[h] >= f * d_[h]
        return at_least(pn, pd) & ~at_least(nn, nd)
    if name == "enemy_seen":
        out = jnp.bool_(False)
        for pos, same in zip(fields["*:known:position"], fields["*:same-team"]):
            out = out | ((nn[pos] != 0) & (pn[pos] == 0) & (nn[same] == 0))
        return out
    out = jnp.bool_(False)
    for known, alive, same in zip(fields["*:known:health"], fields["*:alive"], fields["*:same-team"]):
        out = out | ((nn[same] != 0) & (nn[known] != 0) & (pn[known] != 0) & (pn[alive] != 0) & (nn[alive] == 0))
    return out


def observe(m, w, st, self, ids, rec):
    """The running macro as the agent observes it, the observation's last block (MacroRunner.observe):
    (num, den), each [block]. Running, its kind, a walk's point from the agent over the position's
    scale, the slot of a cast, and the character block of its target; zeros with no macro."""
    g = _goal(m, rec, "goal")
    on = g["set"] != 0
    kind = jnp.where(g["kind"] == w("Goal.ATTACK"), 1, jnp.where(g["kind"] == w("Goal.ASSIST"), 2,
                     jnp.where(g["kind"] == w("Goal.USE"), 3, 0)))
    scale = w("ObsLayout.POSITION_SCALE")
    x, y = step.pixel(w, st["posX"][self]), step.pixel(w, st["posY"][self])
    out = [pairs.flag(on)]
    out += [pairs.flag(on & (kind == k)) for k in range(KINDS)]
    out += [pairs.put(jnp.where(on & (kind == 0), g["x"] - x, 0), jnp.where(on & (kind == 0), scale, 1)),
            pairs.put(jnp.where(on & (kind == 0), g["y"] - y, 0), jnp.where(on & (kind == 0), scale, 1))]
    out += [pairs.flag(on & (kind != 0) & (g["ability"] == s)) for s in range(_c(w, "SLOTS"))]
    aimed = goals.targeted(w, g["kind"])
    out += [pairs.flag(on & aimed & (ids[k] == g["slot"])) for k in range(ids.shape[0])]
    return pairs.stack(out)


def _joined(m, o, st, num, den, ids, a, rec):
    """Agent a's pairs in the macro layout, (num, den) each [obsPairs]: its row of the primitive
    layout's (num, den) [agents, pairs], then its running macro (observe) of its record rec
    (ActionLayout.MACRO.observe after the primitive pairs)."""
    bn, bd = observe(m, o.world, st, a, ids[a], rec)
    return jnp.concatenate([num[a], bn]), jnp.concatenate([den[a], bd])


def observation(m, o, od, st, f, recs):
    """Every agent's observation in the macro layout as pairs, (num, den) each [agents, obsPairs]:
    each agent's _joined, its record recs[agent]."""
    num, den = encode.observation(o, od, st, f)
    ids = encode.others(o, st)
    pairs = [_joined(m, o, st, num, den, ids, a, recs[a]) for a in range(o.world.agents)]
    return jnp.stack([p[0] for p in pairs]), jnp.stack([p[1] for p in pairs])


def slot_observation(m, o, od, st, f, self, rec):
    """Agent self's observation in the macro layout as pairs, (num, den) each [obsPairs], its
    _joined of its record rec: a trained policy's own (its encoder's runner), where the
    environment's is of another layout or runner."""
    num, den = encode.observation(o, od, st, f)
    return _joined(m, o, st, num, den, encode.others(o, st), self, rec)


def observed_view(o, od, st, f, self):
    """Agent self's observed view at the environment's lag, deciding on the run's grid: the executor's
    and the masks' (MacroRunner.view, ObservedView), the state's sight and reveal from its facts."""
    w = o.world
    v = view.of_world(w, od["world"], st, f.sees, w("SagaEnv.VIEW_LAG"), w("GoalRun.EVERY"))
    observes = (f.every[self] & w("ObsLayout.POSITION")) != 0
    return view.observed(v, self, observes)
