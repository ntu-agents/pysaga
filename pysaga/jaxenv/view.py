"""The view a built-in bot and a macro's goals decide on: one type, View, and its two builders.

The game's bots and goals read the world through one interface, a view of one world: WorldView
over the world's state, at its host's lag and decision length, and ObservedView, the same with the
characters an agent cannot observe left out (a macro's executor). View here is that interface's
answers as arrays, computed once from a state: of_world builds WorldView's, observed ObservedView's
from it, so every part that decides reads one type. The helpers the interface gives every host are
ported once, here: distance, hostile, nearest_enemy and the projections x_in and y_in.

A monster's choice of target is not this rule: npcs.py keeps its own (the lower slot wins a tie, by
sight and aggro).

Capture the flag's answers (where a flag is, its base, its state, whose flag a character carries)
are the world's truth, World.flagAt, flagBase, flagInPlay and carriedFlag through objectives.py, in
both builders: the game's ObservedView hands them on from the view it wraps. They are not where an
agent perceives a flag: the observation and the macro layout's landmarks read that through
encode.observed_flag (ObsEncoder.observedFlagAt), its one owner, a different fact; the two readers
are not to be merged. They are the map's and the state's in every mode, as the game answers them.

Every array is one world's; the step's vmap runs it over worlds. Nothing here draws or writes.
"""
from typing import NamedTuple

import jax.numpy as jnp

from . import gates, jmath, objectives, step

I32 = jnp.int32

class View(NamedTuple):
    """A world as a bot reads it, by character slot [capacity] unless said."""
    present: jnp.ndarray        # bool: the slot holds a character (an observed view: one it observes)
    alive: jnp.ndarray          # bool
    x: jnp.ndarray              # pixels
    y: jnp.ndarray
    pos_x: jnp.ndarray          # fixed point, for the projections
    pos_y: jnp.ndarray
    health: jnp.ndarray
    max_health: jnp.ndarray
    team: jnp.ndarray
    party: jnp.ndarray
    npc: jnp.ndarray            # bool: a monster, a character the world drives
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
    move_dir: jnp.ndarray       # the projections' direction, Directions' number
    locked: jnp.ndarray         # bool: a lock holds it, so it is projected standing
    unit_x: jnp.ndarray         # the direction's unit and a tick's step in fixed point (step.stride)
    unit_y: jnp.ndarray
    stride: jnp.ndarray
    sees: jnp.ndarray           # bool [observer, target]: a clear line between their pixels
    tick: jnp.ndarray           # int32 scalar: ticks elapsed
    lag: jnp.ndarray            # int32 scalar: ticks from a decision to its effect on the host
    flag_x: jnp.ndarray         # [teams]: where each team's flag is (World.flagAt), pixels; a value
    flag_y: jnp.ndarray         #   stands for a flag out of the round too, where the game gives null:
                                #   a reader gates it by flag_state >= 0
    flag_state: jnp.ndarray     # [teams]: its state, -1 where it is not in the round (WorldView.flagState)
    base_present: jnp.ndarray   # [teams]: whether the map gives the team a base (World.flagBase), 1 or 0
    base_x: jnp.ndarray         # [teams]: the base, pixels; a value stands where base_present is 0 too,
    base_y: jnp.ndarray         #   where the game gives null: a reader gates it by base_present
    carried: jnp.ndarray        # [capacity]: the team whose flag each carries, or 0 (World.carriedFlag)


def of_world(w, d, state, seen, lag, every):
    """The view of a state for a host whose actions take effect lag ticks after they are decided
    and which decides every `every` ticks (WorldView); seen is the state's sight (gates.sight_of)."""
    if isinstance(every, int) and every < 1:
        raise ValueError("a host decides every %d ticks: 1 or more" % every)
    shift = w("SimConfig.FP_SHIFT")
    bar = state["hotbar"]
    me = jnp.arange(bar.shape[0])
    unit_x, unit_y, stride = step.stride(w, state["speed"], state["moveDir"])
    walk = step.pixel_up(w, every * step.step_per_tick(w, state["speed"]))
    return View(
        present=state["present"] != 0, alive=state["alive"] != 0,
        x=step.pixel(w, state["posX"]), y=step.pixel(w, state["posY"]),
        pos_x=state["posX"], pos_y=state["posY"],
        health=state["health"].astype(I32), max_health=state["maxHealth"].astype(I32),
        team=state["team"].astype(I32), party=state["party"].astype(I32), npc=state["kind"] != 0,
        spawn_x=jmath.sra(state["spawnX"], shift), spawn_y=jmath.sra(state["spawnY"], shift),
        facing=state["facing"].astype(I32), deaths=state["deaths"].astype(I32), kills=state["kills"].astype(I32),
        skill_points=state["skillPoints"].astype(I32), type=state["type"].astype(I32),
        ready=(state["abCooldown"] <= 0) & (state["lockTicks"] <= 0),
        selected=bar[me, jnp.clip(state["selectedSlot"], 0, bar.shape[1] - 1)].astype(I32),
        hotbar=bar.astype(I32), walk_px=walk,
        move_dir=state["moveDir"].astype(I32), locked=state["lockTicks"] > 0,
        unit_x=unit_x, unit_y=unit_y, stride=stride,
        sees=seen, tick=jnp.asarray(state["tick"], I32), lag=jnp.asarray(lag, I32),
        **_flags(w, d, state))


def _flags(w, d, state):
    """The flags' fields of a view (WorldView's flagAt, flagBase, flagState and carriedFlag): from
    objectives.place, in_play, bases and carried and the state's flagState, in every mode, as
    the game's view answers them: a map's flag points are bases whatever the round, where the
    flags stay at home but in capture the flag; a map with none gives no base and no flag in play."""
    x, y, in_play = objectives.place(w, d, state)
    at = objectives.bases(w, d, state)
    s = state["flagState"].astype(I32)
    carried = objectives.carried(w, state)
    return dict(flag_x=x.astype(I32), flag_y=y.astype(I32), flag_state=jnp.where(in_play, s, -1),
                base_present=at["present"].astype(I32), base_x=at["x"].astype(I32), base_y=at["y"].astype(I32),
                carried=carried.astype(I32))


def observed(view, self, observes):
    """The view as agent self observes it (ObservedView): a character it cannot observe is not
    present; itself always is. observes [capacity] bool, whether self observes each slot's position
    (the observation's reveal). Every other answer is the view's, the flags' too, as ObservedView
    hands them on."""
    me = jnp.arange(view.present.shape[0]) == self
    return view._replace(present=view.present & (me | observes))


def x_in(w, view, i, ticks):
    """Where character i will be along x in `ticks` ticks if it keeps doing what it is doing,
    walking on in its direction at its speed or standing, walls aside (View.xIn): its position where
    ticks is 0, so a host of lag 0 projects nothing."""
    return _projected(w, view, i, ticks, view.pos_x, view.unit_x)


def y_in(w, view, i, ticks):
    """x_in's y."""
    return _projected(w, view, i, ticks, view.pos_y, view.unit_y)


def _projected(w, view, i, ticks, pos, unit):
    moving = (ticks > 0) & (view.move_dir[i] != w("Directions.NONE")) & ~view.locked[i]
    return jmath.sra(pos[i] + jnp.where(moving, unit[i] * view.stride[i] * ticks, 0), w("SimConfig.FP_SHIFT"))


def distance(view, a, b):
    """The distance between characters a and b in whole pixels, the square root rounded half up: of
    jmath.dist2, below 2^31 for two pixels on a map."""
    return jmath.rsqrt(jmath.dist2(view.x[a], view.y[a], view.x[b], view.y[b]))


def hostile(view, a, b):
    """Whether b is a's enemy: the core's one rule (gates.hostile) on the view's teams, kinds and
    parties."""
    return gates.hostile(view.team[a], view.npc[a], view.party[a], view.team[b], view.npc[b], view.party[b])


def nearest_enemy(view, self):
    """The closest living enemy of self that the view holds, the lower slot on a tie, or -1."""
    every = jnp.arange(view.present.shape[0])
    ok = (every != self) & view.present & view.alive & hostile(view, self, every)
    far = jnp.where(ok, distance(view, self, every), jnp.iinfo(I32).max)
    best = jnp.argmin(far).astype(I32)
    return jnp.where(ok[best], best, -1)
