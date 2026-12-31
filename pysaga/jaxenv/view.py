"""The view a built-in bot and a macro's goals decide on: one type, View, and its two builders.

The game's bots and goals read the world through one interface, a view of one world: WorldView
over the world's state, at its host's decision length, and ObservedView, the same as one agent is
told it (a macro's executor, a full bot). View here is that interface's
answers as arrays, computed once from a state: of_world builds WorldView's, observed ObservedView's
from it, so every part that decides reads one type. The helpers the interface gives every host are
ported once, here: distance, hostile, nearest_enemy and the projections x_in and y_in.

Who is told a question's answer, and what whoever is not hears instead, is said by the game at the
question (Told) and by the export (its "view"): the groups one must be told of a character, the
answer otherwise and whether the asker alone is answered. Nothing of it is typed here. ANSWERS
says which question each field answers, and observed narrows every field by it in one loop; a
question no field answers stands in UNASKED, and the two together are every question of the export
(faults, which the split refuses by), so a question the game adds is met here by name.

A monster's choice of target is not this rule: npcs.py keeps its own (the lower slot wins a tie, by
sight and aggro).

Capture the flag's flags are where the world has them (World.flagAt) in of_world, and where the
agent perceives them (encode.observed_flag) in observed, unknown where it does not. The bases, the
flags' states and the points' holders are everybody's in both.

Every array is one world's; the step's vmap runs it over worlds. Nothing here draws or writes.
"""
from typing import NamedTuple

import jax.numpy as jnp

from . import gates, jmath, objectives, pool, shop, step

I32 = jnp.int32
_MOST = jnp.iinfo(jnp.int32).max
#: What a mask tells of a character that a question is told by (Told.Of, ObsLayout's bits)
_GROUPS = ("VIEW", "SIDE", "POSITION", "HEALTH", "FIGURE", "STATUS")


class Own(NamedTuple):
    """What the state answers a character about itself, for one slot (own_of's have an axis of slots
    before): the questions of the game's view that a bot which grows, buys and weighs its casts asks
    of its own slot and of no other."""
    level: jnp.ndarray
    coins: jnp.ndarray
    strength: jnp.ndarray       # its own, the ones a requirement is held against (gates.own_stats)
    intelligence: jnp.ndarray
    slot: jnp.ndarray           # the hotbar slot selected
    free_in: jnp.ndarray        # ticks until neither its cooldown nor a lock holds it
    row_depth: jnp.ndarray      # [rows]: how many of the row it has learned
    next_in_row: jnp.ndarray    # [rows]: the row's next ability, or -1
    can_learn: jnp.ndarray      # bool [rows]: whether it may learn that now
    bag: jnp.ndarray            # [bag]: each place's item, or -1
    usable: jnp.ndarray         # bool [bag]: whether it may use it now
    may_buy: jnp.ndarray        # bool [Actions.BUY_SLOTS]: whether it may buy the item of that row now
    buff: jnp.ndarray           # bool [slots]: whether the slot's ability is a buff of its kind that runs
    hit: jnp.ndarray            # [slots + 1, capacity]: what one hit of the slot's ability, and last of
                                #   the plain strike, takes off each character (pool.hit_damage)
    crash: jnp.ndarray          # [slots, capacity]: what the walls a bot counts would add to that hit,
                                #   were it a throw into them (pool.crash_damage)


class View(NamedTuple):
    """A world as a bot reads it, by character slot [capacity] unless said."""
    present: jnp.ndarray        # bool: the slot holds a character (an observed view: one it observes)
    alive: jnp.ndarray          # bool
    x: jnp.ndarray              # pixels
    y: jnp.ndarray
    pos_x: jnp.ndarray          # fixed point, for the projections
    pos_y: jnp.ndarray
    in_view: jnp.ndarray        # bool: its screen shows it, whom a player can click on (of the world itself: it is there)
    health: jnp.ndarray
    max_health: jnp.ndarray
    team: jnp.ndarray
    party: jnp.ndarray
    npc: jnp.ndarray            # bool: a monster, a character the world drives
    foe: jnp.ndarray            # bool [a, b]: whether b is a's enemy (hostile)
    spawn_x: jnp.ndarray        # pixels
    spawn_y: jnp.ndarray
    facing: jnp.ndarray
    deaths: jnp.ndarray
    kills: jnp.ndarray
    skill_points: jnp.ndarray
    type: jnp.ndarray
    ready: jnp.ndarray          # bool: off cooldown and not locked
    selected: jnp.ndarray       # the ability in the selected hotbar slot, or -1
    hotbar: jnp.ndarray         # [capacity, slots]: each slot's ability, or -1
    walk_px: jnp.ndarray        # how far it walks before its host decides again, whole pixels rounded up
    move_dir: jnp.ndarray       # the direction it walks in, Directions' number
    step_x: jnp.ndarray         # a tick's walk of the projections in fixed point: 0 for one that stands or is locked
    step_y: jnp.ndarray
    sees: jnp.ndarray           # bool [observer, target]: a clear line between their pixels
    tick: jnp.ndarray           # int32 scalar: ticks elapsed
    flag_known: jnp.ndarray     # bool [teams]: whether the view tells where each team's flag is
    flag_x: jnp.ndarray         # [teams]: where (World.flagAt), pixels; -1 where it does not, where the
    flag_y: jnp.ndarray         #   game gives null
    flag_state: jnp.ndarray     # [teams]: its state, -1 where it is not in the round (WorldView.flagState)
    base_present: jnp.ndarray   # [teams]: whether the map gives the team a base (World.flagBase), 1 or 0
    base_x: jnp.ndarray         # [teams]: the base, pixels; a value stands where base_present is 0 too,
    base_y: jnp.ndarray         #   where the game gives null: a reader gates it by base_present
    carried: jnp.ndarray        # [capacity]: the team whose flag each carries, or 0 (World.carriedFlag)
    guarded: jnp.ndarray        # bool: safe for a moment since it came back, so that nobody's attack reaches it
    point_holder: jnp.ndarray = None    # [points]: who holds each start point, 0 nobody; None outside
                                #   domination, whose rounds alone have points to hold (maps.capture_points)
    own: Own = None             # the deciding slot's own answers, where its bot asks them (bots.SIGHTED)
    truth: dict = None          # the state the core's own rule of a cast is asked of: cast_refusal reads it alone


#: The questions of the game's view each field answers for a character, all of which one must be told:
#: a projection is asked of the place too, since one whose place is not told is nowhere.
ANSWERS = {
    "present": ("present",), "alive": ("alive",), "x": ("x",), "y": ("y",), "pos_x": ("x",), "pos_y": ("y",),
    "in_view": ("inView",), "health": ("health",), "max_health": ("maxHealth",), "team": ("team",), "party": ("party",),
    "npc": ("npc",), "facing": ("facing",), "deaths": ("deaths",), "kills": ("kills",), "skill_points": ("skillPoints",),
    "type": ("type",), "ready": ("ready",), "selected": ("selectedAbility",), "hotbar": ("hotbarAbility",),
    "walk_px": ("walkPx",), "move_dir": ("goingIn",), "step_x": ("xIn", "x"), "step_y": ("yIn", "y"),
    "carried": ("carriedFlag",), "guarded": ("guarded",), "spawn_x": ("spawnX",), "spawn_y": ("spawnY",)}

#: The questions of two characters, of a flag, of a cast or of the asker's own answers (Own), each
#: answered where it is named: hostile and sees in observed, a hit's and a crash's in own_of, a cast's
#: in cast_refusal, distance and the nearest enemy of the characters present.
BESIDE = ("hostile", "sees", "flagAt", "castRefusal", "hitDamage", "crashDamage", "distance", "nearestEnemy")
#: Everybody's: fields observed hands on as they are, and Own's, which are made for the asker alone
OPEN = {"tick": "tick", "flag_state": "flagState", "base_present": "flagBase", "point_holder": "pointHolder"}
OWNED = {"level": "level", "coins": "coins", "strength": "ownStrength", "intelligence": "ownIntelligence", "slot": "selectedSlot",
         "free_in": "freeIn", "row_depth": "rowDepth", "next_in_row": "nextInRow", "can_learn": "canLearn", "bag": "bagItem",
         "usable": "canUseItem", "may_buy": "canBuy", "buff": "buffRunning"}
#: The questions no field answers: the host's sizes, tables and map, which the parts read of the world's
#: static part, and its lag, which is none here (of_world)
UNASKED = ("count", "nav", "mapData", "ability", "items", "actionTargets", "lagTicks", "blowTicks")


def faults(told):
    """Why the package's fields and the questions of an export's view (told) differ, or None: a question
    no field answers, one named here that the game does not ask, one handed on to everybody that is
    not everybody's. The asker's own (OWNED) are made of itself alone, which is told everything of itself."""
    named = {q for qs in ANSWERS.values() for q in qs} | set(BESIDE) | set(OPEN.values()) | set(OWNED.values()) | set(UNASKED)
    if named != set(told):
        return "the view's questions are not those of the package: %s" % ", ".join(sorted(named ^ set(told)))
    shut = [q for q in OPEN.values() if told[q]["told"] != ["ALL"]]
    return "the package hands on %s to everybody, which the game does not" % ", ".join(shut) if shut else None


def _told(w, question, reveal, me, ours=None):
    """To which characters' answers of a question the observer is told (Told.value): by its reveal of
    each, by which of them it is itself (me), itself everything, and by which are of its own side
    (ours, where the question is one of a start). A question told by anything else is refused: its
    rule is not one character's groups."""
    ok = jnp.ones(jnp.shape(me), bool)
    for group in w.view[question]["told"]:
        if group == "OWN":
            ok = ok & False
        elif group == "START" and ours is not None:
            ok = ok & ours
        elif group in _GROUPS:
            bit = w("ObsLayout." + group)
            ok = ok & ((reveal & bit) == bit)
        elif group != "ALL":
            raise ValueError("the question %s is told by %s, which this does not answer" % (question, group))
    return me | ok


def _otherwise(w, question, dtype):
    """What a question answers whoever is not told (Told.otherwise), as the field's number. An answer
    this has no number for, of that question or in a field of that type, is refused."""
    other = w.view[question]["otherwise"]
    # Where it is now, and standing: no direction, and no step on
    now = {"goingIn": w("Directions.NONE"), "xIn": 0, "yIn": 0}
    if other == "UNKNOWN":
        return False if dtype == bool else -1
    if other == "NOW" and question in now:
        return now[question]
    if other in ("NONE", "FAR", "MOST") and dtype != bool:
        return 0 if other == "NONE" else _MOST
    raise ValueError("the question %s answers %s to whoever is not told, which a field of %s has no number for"
                     % (question, other, dtype))


def of_world(w, d, state, seen, every):
    """The view of a state for a host whose actions take effect on the next step and which decides
    every `every` ticks (WorldView); seen is the state's sight (gates.sight_of).

    There is no lag to give it: the environment has none (core refuses an export that says one). A
    host whose orders are a while on their way, as a game client's are, gives its view the decider's
    own orders in flight, and the package has none to give."""
    if isinstance(every, int) and every < 1:
        raise ValueError("a host decides every %d ticks: 1 or more" % every)
    shift = w("SimConfig.FP_SHIFT")
    bar = state["hotbar"]
    me = jnp.arange(bar.shape[0])
    unit_x, unit_y, stride = step.stride(w, state["speed"], state["moveDir"])
    on = jnp.where((state["moveDir"] != w("Directions.NONE")) & (state["lockTicks"] <= 0), stride, 0)
    team, party, npc = state["team"].astype(I32), state["party"].astype(I32), state["kind"] != 0
    walk = step.pixel_up(w, every * step.step_per_tick(w, state["speed"]))
    return View(
        present=state["present"] != 0, alive=state["alive"] != 0,
        x=step.pixel(w, state["posX"]), y=step.pixel(w, state["posY"]),
        pos_x=state["posX"], pos_y=state["posY"], in_view=state["present"] != 0,
        health=state["health"].astype(I32), max_health=state["maxHealth"].astype(I32),
        team=team, party=party, npc=npc,
        foe=gates.hostile(team[:, None], npc[:, None], party[:, None], team[None, :], npc[None, :], party[None, :]),
        spawn_x=jmath.sra(state["spawnX"], shift), spawn_y=jmath.sra(state["spawnY"], shift),
        facing=state["facing"].astype(I32), deaths=state["deaths"].astype(I32), kills=state["kills"].astype(I32),
        skill_points=state["skillPoints"].astype(I32), type=state["type"].astype(I32),
        ready=(state["abCooldown"] <= 0) & (state["lockTicks"] <= 0),
        selected=bar[me, jnp.clip(state["selectedSlot"], 0, bar.shape[1] - 1)].astype(I32),
        hotbar=bar.astype(I32), walk_px=walk,
        move_dir=state["moveDir"].astype(I32), step_x=unit_x * on, step_y=unit_y * on,
        sees=seen, tick=jnp.asarray(state["tick"], I32), guarded=gates.guards(state), truth=state,
        point_holder=objectives.point_holder(state) if w.scenario["modeName"] == "dom" else None,
        **_flags(w, d, state))


def _flags(w, d, state):
    """The flags' fields of a view (WorldView's flagAt, flagBase, flagState and carriedFlag): from
    objectives.place, in_play, bases and carried and the state's flagState, in every mode, as
    the game's view answers them: a map's flag points are bases whatever the round, its flags in play
    in capture the flag alone; a map with none gives no base and no flag in play."""
    x, y, in_play = objectives.place(w, d, state)
    at = objectives.bases(w, d, state)
    s = state["flagState"].astype(I32)
    carried = objectives.carried(w, state)
    return dict(flag_known=in_play, flag_x=jnp.where(in_play, x, -1).astype(I32), flag_y=jnp.where(in_play, y, -1).astype(I32),
                flag_state=jnp.where(in_play, s, -1),
                base_present=at["present"].astype(I32), base_x=at["x"].astype(I32), base_y=at["y"].astype(I32),
                carried=carried.astype(I32))


def own_of(w, d, state, slots, reveals):
    """The state's answers to each of `slots` about itself (Own), an axis of the slots first. Each is
    the core's own rule asked of the state (gates, shop, pool), made once for every slot asked. A hit
    is one at nobody known where the slot is not told of a character what the hit reads of it, and a
    throw at one it cannot place adds nothing: reveals [slots asked, capacity], its masks."""
    slots = jnp.asarray(slots, I32)
    of = lambda v: v[slots]
    tick = w.settings["tickMillis"]
    bar = state["hotbar"].astype(I32)[slots]                                      # [slots asked, slots]
    cast = jnp.concatenate([bar, jnp.zeros((bar.shape[0], 1), I32)], axis=1)      # and the plain strike, 0
    every = jnp.arange(state["present"].shape[0], dtype=I32)
    strength, intelligence = gates.own_stats(w, state)
    me = every[None, :] == slots[:, None]
    met = jnp.where(_told(w, "hitDamage", reveals, me), every[None, :], -1)
    placed = _told(w, "crashDamage", reveals, me)
    items = jnp.broadcast_to(jnp.arange(w("Actions.BUY_SLOTS"), dtype=I32), (every.shape[0], w("Actions.BUY_SLOTS")))
    cooling = jmath.div(jnp.maximum(0, state["abCooldown"].astype(I32)) + tick - 1, tick)
    return Own(
        level=of(state["level"]).astype(I32), coins=of(state["credits"]).astype(I32),
        strength=of(strength), intelligence=of(intelligence), slot=of(state["selectedSlot"]).astype(I32),
        free_in=of(jnp.maximum(cooling, jnp.maximum(0, state["lockTicks"].astype(I32)))),
        row_depth=of(state["rowDepth"]).astype(I32), next_in_row=of(gates.next_in_row(w, state)),
        can_learn=of(gates.can_learn(w, state)), bag=of(state["bag"]).astype(I32), usable=of(gates.usable(w, d, state)),
        may_buy=of(shop.refusal(w, d, state, items) == w("World.BUY_OK")),
        buff=gates.buff_running(w, state, slots[:, None], bar),
        hit=pool.hit_damage(w, state, slots[:, None, None], cast[:, :, None], met[:, None, :]),
        crash=jnp.where(placed[:, None, :], pool.crash_damage(w, d, state, slots, bar, w("FullBot.WALLS")), 0))


def ours_told(view, self):
    """Who is of self's own side, itself among them, seen or not (ObservedView.ours), which every
    player knows; of an enemy unseen it says no more than that it is none of them."""
    return ~view.foe[self]


def foes_told(w, view, self, reveal):
    """Whether b is a's enemy as self is told it, [a, b] (ObservedView.hostile): of itself and another
    with the other's place, which a mask tells it by, and of two others by their sides."""
    me = jnp.arange(view.present.shape[0]) == self
    placed, side = _told(w, "hostile", reveal, me), _told(w, "team", reveal, me)
    return view.foe & jnp.where(me[:, None] | me[None, :], placed[:, None] & placed[None, :], side[:, None] & side[None, :])


def flags_told(view, flags):
    """Where each team's flag is, as a view's fields, of those told (flags, bool [teams]), as
    encode.observed_flag tells an observer (ObservedView.flagAt); of none given the view holds no
    flag's place, and a part that asks for one fails as it is traced."""
    if flags is None:
        return dict(flag_known=None, flag_x=None, flag_y=None)
    there = view.flag_known & flags
    return dict(flag_known=there, flag_x=jnp.where(there, view.flag_x, -1), flag_y=jnp.where(there, view.flag_y, -1))


def observed(w, view, self, reveal, flags=None):
    """The view as agent self is told it (ObservedView), by what it perceives of each character
    (reveal [capacity], a sight's masks) and which flags it perceives: every field narrowed by the
    questions it answers (ANSWERS), and beside them the three whose rule is not one character's
    groups: who is whose enemy (foes_told), where one comes back, which its own side is told of
    (ours_told), and where a flag is (flags_told)."""
    me = jnp.arange(view.present.shape[0]) == self
    out = {}
    for field, questions in ANSWERS.items():
        value, ok = getattr(view, field), True
        for q in questions:
            ok = ok & _told(w, q, reveal, me, ours_told(view, self))
        out[field] = jnp.where(ok if value.ndim == 1 else ok[:, None], value, _otherwise(w, questions[0], value.dtype))
    seen = _told(w, "sees", reveal, me)
    return view._replace(foe=foes_told(w, view, self, reveal), sees=view.sees & seen[:, None] & seen[None, :],
                         **flags_told(view, flags), **out)


def cast_refusal(w, view, self, ability, target):
    """Why the core would not take self's cast of the ability at the target now, its reach and its
    sight measured (View.castRefusal, World.castRefusal's codes); at -1, and at one whose place self
    is not told, a cast aimed at nobody."""
    t = jnp.clip(target, 0, view.present.shape[0] - 1)
    aim = jnp.where((target >= 0) & view.present[t], target, -1)
    return gates.cast_refusal(w, view.truth, view.sees, self, ability, aim)


def x_in(w, view, i, ticks):
    """Where character i will be along x in `ticks` ticks if it keeps doing what it is doing,
    walking on in its direction at its speed or standing, walls aside (View.xIn): its position where
    ticks is 0."""
    return jmath.sra(view.pos_x[i] + view.step_x[i] * ticks, w("SimConfig.FP_SHIFT"))


def y_in(w, view, i, ticks):
    """x_in's y."""
    return jmath.sra(view.pos_y[i] + view.step_y[i] * ticks, w("SimConfig.FP_SHIFT"))


def distance(view, a, b):
    """The distance between characters a and b in whole pixels, the square root rounded half up: of
    jmath.dist2, below 2^31 for two pixels on a map. Asked of characters the view holds (present):
    of any other the game answers as far as can be, and a reader here leaves them out."""
    return jmath.rsqrt(jmath.dist2(view.x[a], view.y[a], view.x[b], view.y[b]))


def hostile(view, a, b):
    """Whether b is a's enemy as the view tells it: the core's one rule (gates.hostile), made for
    every pair by of_world."""
    return view.foe[a, b]


def nearest_enemy(view, self):
    """The closest living enemy of self that the view holds, the lower slot on a tie, or -1."""
    every = jnp.arange(view.present.shape[0])
    ok = (every != self) & view.present & view.alive & hostile(view, self, every)
    far = jnp.where(ok, distance(view, self, every), jnp.iinfo(I32).max)
    best = jnp.argmin(far).astype(I32)
    return jnp.where(ok[best], best, -1)
