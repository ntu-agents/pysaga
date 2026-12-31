"""One tick of the world, a phase a function, in the game's order.

Each phase takes the world's static part and its data (core.Export.split: w sets the program and
holds the settings, constants, layout, bounds, tables and the map's block and size; d holds the
map's grid and points and the scenario's numbers) and a state record (core), and gives the next
record. w is static under jit, d traced, so one compiled step serves every map of one shape. A phase computes every character at once: the game visits
characters one at a time, and a phase is ported only where no character's result depends on
another's visited first.

The tick (tick): the order block, phases 0 and 1 (clocks), 2 (actions), 3 (movement), 4
(knockback), 5 (map points), 6 (the ability pool), 7 (damage), 8 (deaths), 9 (objectives) and 10,
the clock. The action mask asks of the state after phases 0 and 1 (encode), as the game does.
Phase 0 is the monsters' (npcs.phase0), run in a scenario with monsters and in Monster Attack; a
world with no monster runs none of it. Phase 9 is the mode's objectives (objectives.phase9:
domination's points and capture the flag's flags). A player's casts and items are the order block's, a
monster's bite phase 2's (act); phase 6 is the pool's (pool.py); a hit with a source earns
experience in phase 7 and a kill its credits in phase 8, a monster killed its kind's pay. What a part of stage 1 still lacks, the phase says; it is
extended there, never copied.

The merge's bits, one for each clamp that could have bound in some order, are the tick's second
output (tick_bits): a comparison names the rule at a first difference by them.
"""
from typing import NamedTuple

import jax.numpy as jnp
from jax import lax

from . import core, draws, gates, jmath, maps, npcs, objectives, pool, progress, shop
from .core import narrowed


def put(w, state, name, value):
    """The record with one field written, narrowed to the field's own type as the game's write is."""
    jtype = w.layout[name][0]
    state[name] = narrowed(jtype, value)


def pixel(w, fixed):
    """A position's pixel: the fixed-point value shifted down, as the game's pixelX and pixelY.
    w is any static part: the shift is the build's."""
    return jmath.sra(fixed, w("SimConfig.FP_SHIFT"))


def placed(w, d, state, which):
    """The points a character stands on remembered afresh where `which` holds: what it arrived on.

    Map points fire on entering, so a character put somewhere new (a respawn, a teleport) must
    remember what it stands on there, or it fires a point it never entered or misses one it did.
    A new record, as every step gives: the one handed in is not changed.
    """
    out = dict(state)
    px, py = pixel(w, state["posX"]), pixel(w, state["posY"])
    stood = maps.point_on(w, d, maps.block(w, px), maps.block(w, py))
    put(w, out, "onBounce", jnp.where(which, stood.bounce, state["onBounce"]))
    put(w, out, "onTeleport", jnp.where(which, stood.teleport, state["onTeleport"]))
    return out


def respawn(w, d, state, which):
    """Every character `which` holds back to life on its spawn point, whole, owing nobody."""
    out = dict(state)
    none = w("Directions.NONE")
    writes = {
        "alive": 1,
        "health": state["maxHealth"],
        "lastHitBy": -1,
        "strength": state["maxStrength"],
        "intelligence": state["maxIntelligence"],
        "posX": state["spawnX"],
        "posY": state["spawnY"],
        "moveDir": none,
        "lockTicks": 0,
        "hitStunGap": 0,
        # Protected for a while, a player alone (gates.guards); the clock has run this tick
        "guardTicks": jnp.where(state["kind"] == 0,
                                jmath.div(w.settings["balance"]["RETURN_GUARD_MS"], w.settings["tickMillis"]), 0),
        "npcTarget": -1,
        "npcAnswer": 0,
        "npcWait": 0,
        "kbRemaining": 0,
    }
    for name, value in writes.items():
        put(w, out, name, jnp.where(which, value, state[name]))
    return placed(w, d, out, which)


def release(w, d, state, which):
    """Every slot `which` holds released at once (World.releaseSlot): its party gone, its own casts
    in flight dropped, a cast aimed at it aimed at nobody, nobody's thrower or last hitter any more,
    a monster after it given up (home, no answer), a flag it carried dropped where it stands. A
    release of one slot changes nothing another release reads, so the slots are released together.
    Monster Attack's corpse freed (clocks) and its spawn (objectives.spawner) release by it."""
    C = state["present"].shape[0]
    out = dict(state)
    put(w, out, "party", jnp.where(which, 0, state["party"]))

    def at(v):
        return (v >= 0) & (v < C) & which[jnp.clip(v, 0, C - 1)]

    active = state["abActive"] != 0
    own = active & at(state["abSrc"])
    out = pool.clear_rows(w, out, own)
    put(w, out, "abDst", jnp.where(active & ~own & at(state["abDst"]), -1, out["abDst"]))
    for name in ("kbSrc", "lastHitBy"):
        put(w, out, name, jnp.where(at(state[name]), -1, state[name]))
    after = at(state["npcTarget"])
    put(w, out, "npcTarget", jnp.where(after, w("World.NPC_HOME"), state["npcTarget"]))
    put(w, out, "npcAnswer", jnp.where(after, 0, state["npcAnswer"]))
    return objectives.drop_carried(w, out, at(state["flagCarrier"]))


def free_monsters(w, d, state, which):
    """Monster Attack's corpses `which` holds gone (World.freeMonster): each slot released, then left
    empty for the spawner, which spawns whole."""
    out = release(w, d, state, which)
    for name, value in (("present", 0), ("alive", 0), ("health", 0), ("kind", 0), ("npcMega", 0), ("npcTarget", -1),
                        ("npcAnswer", 0), ("npcWait", 0), ("moveDir", w("Directions.NONE"))):
        put(w, out, name, jnp.where(which, value, out[name]))
    return out


def clocks(w, d, state):
    """Phase 1: the tick's accumulators cleared, and each present character's clocks run.

    The lock, the weapon's stun gap, a return's protection and the cooldown count down; a character whose respawn count
    reaches zero this tick respawns, but a monster's corpse in Monster Attack, which is freed
    (free_monsters). The frees release before the respawns, which read nothing a release writes.
    """
    out = dict(state)
    put(w, out, "dmgIn", jnp.zeros_like(state["dmgIn"]))
    put(w, out, "dmgOut", jnp.zeros_like(state["dmgOut"]))
    put(w, out, "lastHitBy", jnp.full_like(state["lastHitBy"], -1))
    present = state["present"] != 0
    for name in ("lockTicks", "hitStunGap", "guardTicks"):
        v = state[name]
        put(w, out, name, jnp.where(present & (v > 0), v - 1, v))
    cooldown = state["abCooldown"]
    run = jnp.maximum(0, cooldown - w.settings["tickMillis"])
    put(w, out, "abCooldown", jnp.where(present & (cooldown > 0), run, cooldown))
    left = state["respawnTicks"]
    counting = present & (left > 0)
    put(w, out, "respawnTicks", jnp.where(counting, left - 1, left))
    back = counting & (left == 1)
    if w.scenario["modeName"] == "ma" and npcs.present(w):
        # Monster Attack's corpse is freed for the spawner, never brought back
        gone = back & (state["kind"] != 0)
        return respawn(w, d, free_monsters(w, d, out, gone), back & ~gone)
    return respawn(w, d, out, back)


# --- the map's ground -------------------------------------------------------------------------

def walkable(w, d, x, y):
    """Whether the pixel (x, y) can be walked on: its block's walk flag, as the game answers it
    (maps.TERRAIN), and outside the map none is."""
    return maps.flags(w, d, ("walk",), maps.block(w, x), maps.block(w, y))[0]


def trigger(w, d, x, y):
    """Whether the pixel (x, y) is a tile that acts on whoever arrives: a bounce or a teleport
    point, its block's trigger flag as the game answers it (maps.TERRAIN). Outside the map none is."""
    return maps.flags(w, d, ("trigger",), maps.block(w, x), maps.block(w, y))[0]


def fixed(w, px):
    """A pixel as a fixed-point position: the pixel shifted up, as the game's SimConfig.toFixed.
    The one rule every write of a position from a pixel takes; pixel is its inverse."""
    return jmath.shl(px, w("SimConfig.FP_SHIFT"))


# --- directions -------------------------------------------------------------------------------

#: Each of the eight directions' compass name by its step (dx, dy): the one table of the names.
COMPASS = {(0, -1): "N", (1, 0): "E", (0, 1): "S", (-1, 0): "W", (-1, -1): "NW", (1, -1): "NE",
           (-1, 1): "SW", (1, 1): "SE"}


def directions(w):
    """The game's directions' steps as Python numbers in its order (Directions.DX, DY, COUNT), and
    each one's number by its compass name (COMPASS)."""
    pairs = list(zip(w("Directions.DX"), w("Directions.DY")))[:w("Directions.COUNT")]
    return pairs, {COMPASS[p]: k for k, p in enumerate(pairs)}


def direction_tables(w):
    """The eight directions' steps and the four cardinals' numbers, from the game's own tables."""
    dx = jnp.asarray(w("Directions.DX"), jnp.int32)
    dy = jnp.asarray(w("Directions.DY"), jnp.int32)
    named = directions(w)[1]
    return dx, dy, {name: named[name] for name in ("N", "E", "S", "W")}


def cardinal(w, facing):
    """The nearest of the four ways a character looks: north for any northward facing, south for
    any southward one and for none, else east or west."""
    dx, dy, c = direction_tables(w)
    f = jnp.clip(facing, 0, dx.shape[0] - 1)
    fx, fy = dx[f], dy[f]
    return jnp.where(fy < 0, c["N"], jnp.where(fy > 0, c["S"], jnp.where(fx > 0, c["E"], jnp.where(fx < 0, c["W"], c["S"]))))


def faced(w, facing, direction):
    """Where a character looks after moving: a cardinal move faces it; a diagonal keeps the facing
    when that is one of its two halves, and else faces its vertical half."""
    dx, dy, c = direction_tables(w)
    dc = jnp.clip(direction, 0, dx.shape[0] - 1)
    mx, my = dx[dc], dy[dc]
    diagonal = (direction != w("Directions.NONE")) & (mx != 0) & (my != 0)
    card = cardinal(w, facing)
    keeps = ((card == c["N"]) & (my < 0)) | ((card == c["S"]) & (my > 0)) | ((card == c["E"]) & (mx > 0)) | ((card == c["W"]) & (mx < 0))
    turned = jnp.where(keeps, card, jnp.where(my < 0, c["N"], c["S"]))
    return jnp.where(diagonal, turned, direction)


# --- the order block and phase 2 -----------------------------------------------------------------

def action_targets(w):
    """How many targets a cast may aim at in the world's action layout (World.actionTargets): every
    character but the actor, monsters included, as SagaEnv sets it (the scenario's characters less
    one). The world's own count, read by the order block, a bot's spend (WorldView.actionTargets) and
    the macro runner. An agent's own layout counts by encode.described, the observation encoder's
    count of others: a second fact of the game's, equal to this one only by SagaEnv's construction
    (it sets both from the scenario's characters). Kept as two functions so that the day they part,
    each caller already reads the one it means; do not merge them."""
    return w.characters - 1


def economy_first(k, targets):
    """Where the economy's blocks begin (Actions.learnFirst): after the combat actions, one cast a
    target. k answers a constant's name (a world's or an observation's static part)."""
    return k("Actions.USE_ON_TARGET_FIRST") + max(0, targets)


def orders(w, d, state, actions, sees):
    """The order block, before phase 0: (state, the merge's bits). sees is who sees whom on the
    state the block found ([characters, characters], gates.sight_of).

    A player's orders, each judged on the state the block found (gates), then applied: a slot's
    selection in any state, dead or stunned; a cast into a pool row taken by rank (pool.allocate)
    and started (pool.start_cast); an item used (pool.use_item); an item bought (shop.buy),
    judged on the state the block found as the others; a timed item into a row taken with the casts'
    (pool.start_items). The casts' start effects and the items' merge at once. A learn, a place, a
    clear and a spend (progress.orders), where the export says they can occur (progression_orders).
    """
    out = dict(state)
    k = lambda name: w("Actions." + name)
    C = state["present"].shape[0]
    me = jnp.arange(C, dtype=jnp.int32)
    combat = economy_first(w, action_targets(w))                                 # the casts' end, the economy's first
    item_first = combat + k("ECON_ITEM")
    player = (state["present"] != 0) & (state["kind"] == 0)
    order = player & (actions >= k("SLOT_FIRST"))

    select = order & (actions <= k("SLOT_LAST"))
    put(w, out, "selectedSlot", jnp.where(select, actions - k("SLOT_FIRST"), state["selectedSlot"]))

    # A cast: the selected slot's ability, untargeted or on the k-th other character
    bar = state["hotbar"].shape[1]
    selected = state["hotbar"][me, jnp.clip(state["selectedSlot"], 0, bar - 1)]
    casting = order & (actions > k("SLOT_LAST")) & (actions < combat)
    nth = actions - k("USE_ON_TARGET_FIRST")
    other = nth + jnp.where(nth >= me, 1, 0)
    target = jnp.where(actions == k("USE_UNTARGETED"), -1, jnp.where(other < C, other, -1))
    cast = casting & gates.castable(w, d, state, sees, me, selected, target)

    # An item: the bag slot's, if usable; a timed one takes a row as a cast does, and starts there
    using = order & (actions >= item_first)
    slot = actions - item_first
    bag = state["bag"].shape[1]
    s = jnp.clip(slot, 0, bag - 1)
    usable = using & (slot < bag) & gates.usable(w, d, state)[me, s]
    timed = usable & gates.timed(w, state["bag"][me, s])

    row = pool.allocate(w, state, cast | timed)
    out, started = pool.start_cast(w, d, out, cast, selected, target, row)
    out, used = pool.use_item(w, d, out, usable & ~timed, slot)
    # A timed item starts only where a world can hold one (core.item_kinds, a static choice)
    out, kept = pool.start_items(w, d, out, timed, slot, row) if "TIMED" in w.item_kinds else (out, [])
    # A purchase, where a shop of the world sells anything (core.sells, a static choice: else every
    # purchase is refused, and nothing of the block's buying is computed)
    if w.sells:
        buy_first = combat + k("ECON_BUY")
        out = shop.buy(w, d, out, state, order & (actions >= buy_first) & (actions < buy_first + k("BUY_SLOTS")),
                       actions - buy_first)
    # Progression's orders, where the export says they can occur (core's progression_orders), a
    # static choice: else none is computed
    if getattr(w, "progression_orders", False):
        out = progress.orders(w, out, state, order, actions - combat)
    return pool.merge(w, d, out, started + used + kept)


def busy(w, state):
    """Whether a character can only stand: stunned or locked, or thrown."""
    return (state["lockTicks"] > 0) | (state["kbRemaining"] > 0)


def act(w, d, state, actions):
    """Phase 2: a living character's move or stop, a monster's selection and its bite (its every
    action is decided in phase 0, and a player's orders were the order block's): (state, the merge's
    bits, None where nothing merges).

    A no-op keeps the walking direction; a busy character does nothing. A monster's bite is the one
    cast of the phase, untargeted (phase 0 decides no other cast), judged on the state the phase
    finds and given a pool row by rank after the block's (pool.allocate, the one allocator asked
    again), started, and its start effects merged at once. A world with no monster casts nothing
    here (a static choice).
    """
    out = dict(state)
    noop, stop = w("Actions.NOOP"), w("Actions.STOP")
    move_first, move_last = w("Actions.MOVE_FIRST"), w("Actions.MOVE_LAST")
    slot_first, slot_last = w("Actions.SLOT_FIRST"), w("Actions.SLOT_LAST")
    order = actions >= slot_first
    acting = ((state["present"] != 0) & (state["alive"] != 0) & (actions != noop)
              & ~((state["kind"] == 0) & order) & ~busy(w, state))
    moving = acting & (actions >= move_first) & (actions <= move_last)
    direction = actions - move_first
    move_dir = jnp.where(acting & (actions == stop), w("Directions.NONE"), state["moveDir"])
    put(w, out, "moveDir", jnp.where(moving, direction, move_dir))
    put(w, out, "facing", jnp.where(moving, faced(w, state["facing"], direction), state["facing"]))
    selects = acting & (actions >= slot_first) & (actions <= slot_last)
    put(w, out, "selectedSlot", jnp.where(selects, actions - slot_first, state["selectedSlot"]))
    if not npcs.present(w):
        return out, None
    C = state["present"].shape[0]
    me = jnp.arange(C, dtype=jnp.int32)
    bar = state["hotbar"].shape[1]
    selected = state["hotbar"][me, jnp.clip(state["selectedSlot"], 0, bar - 1)]
    bites = acting & (state["kind"] != 0) & (actions == w("Actions.USE_UNTARGETED"))
    bite = bites & gates.castable(w, d, state, None, me, selected, -1, reach=False)
    out, started = pool.start_cast(w, d, out, bite, selected, jnp.full((C,), -1, jnp.int32), pool.allocate(w, state, bite))
    return pool.merge(w, d, out, started)


# --- phase 3 --------------------------------------------------------------------------------------

def sweep(w, d, along, across_px, delta, horizontal):
    """One axis of a walk: the position moved by delta, or resting on the last free pixel before
    the first that cannot be walked. Every pixel passed is tested, never the destination alone.

    The pixels passed are at most the scenario's bound (walk_pixels), all tested at once.
    """
    shift = w("SimConfig.FP_SHIFT")
    start = jmath.sra(along, shift)
    target = jmath.sra(along + delta, shift)
    sign = jnp.where(delta > 0, 1, -1)
    passed = jnp.abs(target - start)
    k = jnp.arange(1, core.bound(w, "walk_pixels") + 1, dtype=jnp.int32)
    cells = start[..., None] + k * sign[..., None]
    other = jnp.broadcast_to(across_px[..., None], cells.shape)
    free = walkable(w, d, cells, other) if horizontal else walkable(w, d, other, cells)
    blocked = (k <= passed[..., None]) & ~free
    first = jnp.argmax(blocked, axis=-1).astype(jnp.int32) + 1
    rest = fixed(w, start + (first - 1) * sign)
    end_free = walkable(w, d, target, across_px) if horizontal else walkable(w, d, across_px, target)
    end = jnp.where(end_free, along + delta, fixed(w, target - sign))
    return jnp.where(delta == 0, along, jnp.where(blocked.any(axis=-1), rest, end))


def pixel_up(w, fixed):
    """A fixed-point length in whole pixels, rounded up: how far a step held a while reaches (a
    monster's tick, World.tickWalk; a host's decision, WorldView.walkPx; a diagonal's reach,
    Steering.follow). The one rounding the three read."""
    return jmath.sra(fixed + w.settings["fpOne"] - 1, w("SimConfig.FP_SHIFT"))


def step_per_tick(w, speed):
    """A character's step a tick in fixed point at a speed (SimConfig.stepPerTick): the speed held to
    the fastest walk (at most 495 px/s, 256 and 50 ms: the product stays far below 2^31)."""
    st = w.settings
    return jmath.div(jnp.minimum(speed, st["walkSpeedMax"]) * st["fpOne"] * st["tickMillis"], 1000)


def stride(w, speed, way):
    """A tick's walk at a speed in direction way: the direction's unit (mx, my) and the step in
    fixed point, a diagonal's scaled by 181/256; for no direction the unit is the last table row's,
    which a caller masks (the movement walks only those with a direction). The one statement of it,
    which the movement and a bot's projection both read."""
    st = w.settings
    dx, dy, _ = direction_tables(w)
    none = w("Directions.NONE")
    step = step_per_tick(w, speed)
    dc = jnp.clip(way, 0, dx.shape[0] - 1)
    mx, my = dx[dc], dy[dc]
    diagonal = (way != none) & (mx != 0) & (my != 0)
    return mx, my, jnp.where(diagonal, jmath.sra(step * st["diagNum"], w("SimConfig.FP_SHIFT")), step)


def move(w, d, state):
    """Phase 3: every living character that is not busy walks its direction one tick, an axis at
    a time, so one sliding along a wall keeps the free part of its step (stride)."""
    out = dict(state)
    way = state["moveDir"]
    walking = (state["present"] != 0) & (state["alive"] != 0) & ~busy(w, state) & (way != w("Directions.NONE"))
    mx, my, step = stride(w, state["speed"], way)
    shift = w("SimConfig.FP_SHIFT")
    x = sweep(w, d, state["posX"], jmath.sra(state["posY"], shift), mx * step, True)
    x = jnp.where(walking, x, state["posX"])
    y = sweep(w, d, state["posY"], jmath.sra(x, shift), my * step, False)
    y = jnp.where(walking, y, state["posY"])
    put(w, out, "posX", x)
    put(w, out, "posY", y)
    return out


# --- phase 4 --------------------------------------------------------------------------------------

def round_dir(w, heading):
    """One pixel of a throw along a heading in 1/65536, rounded away from zero."""
    midway = jmath.shl(1, w("World.DIR_SHIFT") - 1)
    return jnp.where(heading > midway, 1, jnp.where(heading < -midway, -1, 0))


def first_wall(w, d, px, py, stepx, stepy, most):
    """The first pixel nothing walks on a straight run of at most `most` steps (stepx, stepy) from
    (px, py), counted in steps from it: most + 1 where there is none. Walkability is a block's, so it
    changes only where the run enters another block on an axis, or at its first pixel where it
    stands on a block nothing walks: only those are asked."""
    past, block = most + 1, 2 ** w.shift
    edges_at = jnp.arange(len(range(0, most, block)), dtype=jnp.int32) * block

    def first_edge(p, s):
        at = maps.block(w, p)
        ahead, behind = jmath.shl(at + 1, w.shift) - p, p - jmath.shl(at, w.shift) + 1
        return jnp.where(s > 0, ahead, jnp.where(s < 0, behind, past))[..., None] + edges_at

    k = jnp.minimum(jnp.concatenate([jnp.ones_like(px)[..., None], first_edge(px, stepx), first_edge(py, stepy)], axis=-1), past)
    blocked = ~walkable(w, d, px[..., None] + k * stepx[..., None], py[..., None] + k * stepy[..., None]) & (k < past)
    return jnp.min(jnp.where(blocked, k, past), axis=-1)


def turns_x(w, d, nx, py, stepx, stepy):
    """Whether a throw stepping (stepx, stepy) that meets a wall at column nx turns back on x, and not
    on y (World.turnsX): one stepping on one axis alone turns on that axis; one stepping on both
    turns x at a vertical surface."""
    return (stepy == 0) | ((stepx != 0) & ~walkable(w, d, nx, py - 1) & ~walkable(w, d, nx, py + 1))


class Throw(NamedTuple):
    """What a tick's straight runs of a throw carry from one to the next (throw_run), an array a
    character each, read and written by name."""
    x: object                                              # the position, fixed point
    y: object
    px: object                                             # its pixel
    py: object
    left: object                                           # the distance left
    interval: object                                       # the milliseconds the next move costs
    hx: object                                             # the heading
    hy: object
    budget: object                                         # the tick's milliseconds left
    hurt: object                                           # the damage the walls met have dealt
    here: object                                           # whether the pixel can be walked on


def throw_run(w, d, present, alive):
    """One straight run of a throw (knockback): (moves, run), each on what a tick's runs carry (Throw).
    moves says which characters can pay for a move: thrown, with distance left and the time
    for its interval. run gives what is carried after the run, and leaves a character that cannot
    pay for a move as it was, since it asks moves itself and does nothing where it says no. So a
    tick needs no run once moves says no of everybody."""
    b = w.settings["balance"]
    most = core.bound(w, "knockback_steps")
    ease_below, ease_step = b["KB_EASE_BELOW"], b["KB_EASE_STEP"]

    def cost(t, each, eased_from):
        # The time the first t moves of a run take: each its interval, KB_EASE_STEP more a move
        # from the eased_from-th on (an arithmetic series; r (r - 1) is even)
        r = jnp.maximum(t - eased_from, 0)
        return t * each + ease_step * jmath.sra(r * (r - 1), 1)

    def eased(interval, eased_from, j):
        # The interval the j-th move starts with: KB_EASE_STEP more for each move before it from
        # the eased_from-th on, as the game adds it a move at a time (a wrap the same)
        return jmath.add(interval, jmath.mul(ease_step, jnp.maximum(j - eased_from, 0)))

    def moves(t):
        return present & (t.left > 0) & (t.budget >= t.interval)

    def run(t):
        px, py, hx, hy = t.px, t.py, t.hx, t.hy
        left, interval, budget = t.left, t.interval, t.budget
        going = moves(t)
        stepx, stepy = round_dir(w, hx), round_dir(w, hy)
        wall = first_wall(w, d, px, py, stepx, stepy, most)        # in moves from here

        # The moves the time pays for: the most whose cost it holds, short of the wall and the
        # distance left
        eased_from = jnp.maximum(left - 1 - ease_below, 0)
        each = jnp.clip(interval, 1, jnp.maximum(budget, 0) + 1)
        limit = jnp.where(going, jnp.clip(jnp.minimum(left, wall - 1), 0, most), 0)
        n = jnp.zeros_like(left)
        for bit in reversed([2 ** j for j in range(most.bit_length())]):
            more = n + bit
            n = jnp.where((more <= limit) & (cost(more, each, eased_from) <= budget), more, n)

        # The n moves made
        budget = budget - cost(n, each, eased_from)
        interval = eased(interval, eased_from, n)
        left = left - n
        px, py = px + n * stepx, py + n * stepy
        x = jnp.where(n > 0, fixed(w, px), t.x)
        y = jnp.where(n > 0, fixed(w, py), t.y)
        here = t.here | (n > 0)

        # The wall's step, where the time left pays for it: a crash, or a stop. A throw standing
        # where nothing walks stops at a wall rather than crash for ever
        meets = going & (wall <= most) & (n == wall - 1) & (left > 0) & (budget >= interval)
        budget = jnp.where(meets, budget - jnp.maximum(1, interval), budget)
        crash = meets & (left >= b["KB_CRASH_ABOVE"]) & here
        left = jnp.where(meets & ~crash, 0, left)
        turns = turns_x(w, d, px + stepx, py, stepx, stepy)
        hx = jnp.where(crash & turns, jmath.neg(hx), hx)
        hy = jnp.where(crash & ~turns, jmath.neg(hy), hy)
        dealt = jnp.where(crash & alive, jmath.share(left, b["KB_CRASH_FACTOR100"]), 0)
        hurt = jmath.add(t.hurt, jnp.maximum(dealt, 0))
        return Throw(x=x, y=y, px=px, py=py, left=left, interval=interval, hx=hx, hy=hy, budget=budget, hurt=hurt, here=here)
    return moves, run


def knockback(w, d, state):
    """Phase 4: every present character thrown travels a pixel an interval, the interval growing
    as the throw nears its end; a dead one keeps flying.

    A wall met with KB_CRASH_ABOVE pixels or more left turns the throw back on an axis it steps on and
    deals KB_CRASH_FACTOR100 hundredths of the distance left to the thrown, from the throw's
    source; with less left the throw stops.

    The game walks a throw a pixel a step, each step paying max(1, interval) of the tick's
    milliseconds while the time left is at least the interval and some distance is left
    (World.integrateKnockback). Between two walls a throw runs straight: its heading, and so its
    pixel step (round_dir), changes only at a crash. So a tick is walked here by its straight runs,
    at most knockback_crashes + 1 of them (a stop ends the throw and the game refuses a crash past
    the bound), each a few operations across the run's at most knockback_steps moves, with no loop
    over pixels. Each quantity after a run is the per-step one's:

    - The wall: walkability is a block's, so along a straight run it changes only where the run
      enters another block on an axis, or at its first pixel where it stands on a block nothing
      walks. The first blocked pixel among those (one gather) is the first blocked pixel of the run.
    - The time: the j-th move of a run (from 0) starts with the interval I + KB_EASE_STEP for each
      move before it that left KB_EASE_BELOW or less, which is every move from the e-th on
      (e = left - 1 - KB_EASE_BELOW, at least 0), and pays it. A throw's interval is 1 at its start
      and only grows, so it is at least 1 wherever distance is left and max(1, I) is I (the game
      writes it 1 at a throw's start, 0 only with no distance left, and adds the ease's step; the
      port's starts write 1, pool's KNOCK and map_points' bounce; the form rests on this): the first t
      moves cost t I + KB_EASE_STEP r (r - 1) / 2, r = max(0, t - e), which grows with t, and the
      j-th move's test (the time left before it at least its interval) is that the first j + 1
      cost no more than the time. The moves made are the most whose cost the time holds, no more
      than the distance left and the moves before the wall: n, found by a search over the bits of
      knockback_steps. The interval is taken no wider than the time plus one in the cost (a move
      it cannot pay for either way), so no product is wide.
    - After the n moves the pixel is n steps on, the distance left n less, the time left the n
      moves' cost less and the interval the n-th move's own, as n single steps leave them.
    - At the wall, where the time left pays for the step (the same test), the step is paid; the
      crash or the stop then follows the game's rule once, on the pixel the run ended on (which
      can be walked on once the throw has moved, and is the throw's start where it has not).
    """
    out = dict(state)
    tick = w.settings["tickMillis"]
    shift = w("SimConfig.FP_SHIFT")
    moves, run = throw_run(w, d, state["present"] != 0, state["alive"] != 0)
    px, py = jmath.sra(state["posX"], shift), jmath.sra(state["posY"], shift)
    left = state["kbRemaining"]
    start = Throw(x=state["posX"], y=state["posY"], px=px, py=py, left=left, interval=state["kbInterval"],
                  hx=state["kbDirX"], hy=state["kbDirY"], budget=jnp.full_like(left, tick), hurt=jnp.zeros_like(left),
                  here=walkable(w, d, px, py))             # the pixel a run starts on can be walked on
    # As many runs as the tick's throws need, seldom more than one, in a structured loop: written out
    # as a Python loop around the run's bit search, JaxMARL's whole training compiled for over 45
    # minutes on the CPU (notes/jax-speed.md, *The throw's runs as a scan*, *The throw's runs end early*)
    most = core.bound(w, "knockback_crashes") + 1
    _, end = lax.while_loop(lambda c: (c[0] < most) & jnp.any(moves(c[1])), lambda c: (c[0] + 1, run(c[1])),
                            (jnp.int32(0), start))
    for name, value in (("posX", end.x), ("posY", end.y), ("kbRemaining", end.left), ("kbInterval", end.interval),
                        ("kbDirX", end.hx), ("kbDirY", end.hy)):
        put(w, out, name, value)
    return damage_queued(w, d, out, out["kbSrc"], end.hurt)


def damage_queued(w, d, state, source, amount):
    """Damage queued against each character from its source (-1: none): its tick's damage and its
    total, its last hitter, and the source's own damage dealt and total.

    The game sums every damage a character takes in a tick and keeps as last hitter the source
    of the record with the largest key; a throw's crash is one record a character a tick here.
    """
    out = dict(state)
    hit = amount > 0
    put(w, out, "dmgIn", jmath.add(state["dmgIn"], amount))
    put(w, out, "dmgTakenTotal", jmath.add(state["dmgTakenTotal"], amount))
    put(w, out, "lastHitBy", jnp.where(hit, source, state["lastHitBy"]))
    slots = jnp.arange(state["dmgOut"].shape[0], dtype=jnp.int32)
    dealt = jnp.sum(jnp.where(hit[None, :] & (source[None, :] == slots[:, None]), amount[None, :], 0), axis=1)
    put(w, out, "dmgOut", jmath.add(state["dmgOut"], dealt))
    put(w, out, "dmgDealtTotal", jmath.add(state["dmgDealtTotal"], dealt))
    return out


# --- phase 5 --------------------------------------------------------------------------------------

def map_points(w, d, state):
    """Phase 5: a living character fires a bounce or teleport point on entering it, never while it
    stays: a bounce throws it along the point's heading, from no source; a teleport puts it on
    the point's destination where that can be walked, and it remembers what it arrived on."""
    out = dict(state)
    shift = w("SimConfig.FP_SHIFT")
    here = (state["present"] != 0) & (state["alive"] != 0)
    px, py = jmath.sra(state["posX"], shift), jmath.sra(state["posY"], shift)

    # Each row is its own list's, which the table's maker took it from (maps.points_by_block), so below
    # only the -1 for none is held to a row, and no row is held to the list's length
    stood = maps.point_on(w, d, maps.block(w, px), maps.block(w, py))
    bp, tp = stood.bounce, stood.teleport
    entered = here & (bp != state["onBounce"])
    put(w, out, "onBounce", jnp.where(entered, bp, state["onBounce"]))
    bounce = maps.points(w, d, "bounce")
    k = jnp.maximum(bp, 0)
    hx, hy, far = bounce["dirX"][k], bounce["dirY"][k], bounce["distance"][k]
    thrown = entered & (bp >= 0) & ~((hx == 0) & (hy == 0)) & (far > 0)
    for name, value in (("kbDirX", hx), ("kbDirY", hy), ("kbRemaining", far), ("kbInterval", 1), ("kbSrc", -1)):
        put(w, out, name, jnp.where(thrown, value, out[name]))

    arrived = here & (tp != state["onTeleport"])
    put(w, out, "onTeleport", jnp.where(arrived, tp, state["onTeleport"]))
    teleport = maps.points(w, d, "teleport")
    k = jnp.maximum(tp, 0)
    tx, ty = teleport["dstX"][k], teleport["dstY"][k]
    sent = arrived & (tp >= 0) & walkable(w, d, tx, ty)
    put(w, out, "posX", jnp.where(sent, fixed(w, tx), out["posX"]))
    put(w, out, "posY", jnp.where(sent, fixed(w, ty), out["posY"]))
    return placed(w, d, out, sent)


# --- phases 7 and 8 -----------------------------------------------------------------------------

def bonus(w, state, i, amount):
    """An award scaled by i's weapon's experience bonus, rounded once an award."""
    eq = core.table(w, "equipment")
    rows = core.rows(w, "equipment")
    item = state["eqpItem"][i]
    k = jnp.clip(item, 0, rows - 1)
    held = (item >= 0) & (item < rows) & (eq["present"][k] != 0) & (eq["eBonus100"][k] != 0)
    return jnp.where(held, jmath.share(amount, jmath.HUNDRED + eq["eBonus100"][k]), amount)


def gain(w, state, amount):
    """Experience gained by every character, and every level it reaches: each level's threshold
    met in turn, its rest carried to the next, at most level_ups levels for any award."""
    out = dict(state)
    b = w.settings["balance"]
    put(w, out, "experience", jmath.add(state["experience"], amount))
    rest, level, nxt, total = amount, state["level"], state["nextLevelExp"], state["nextLevelExpTotal"]
    ab, sk = state["abilityPoints"], state["skillPoints"]
    for _ in range(core.bound(w, "level_ups")):
        going = rest > 0
        total = jnp.where(going, total - rest, total)
        rises = going & (total <= 0)
        rest = jnp.where(rises, jnp.abs(total), 0)
        level = jnp.where(rises, level + 1, level)
        nxt = jnp.where(rises, jmath.share(nxt, b["NEXT_LEVEL_FACTOR100"]), nxt)
        total = jnp.where(rises, nxt, total)
        ab = jnp.where(rises, ab + b["AB_POINTS_PER_LEVEL"], ab)
        sk = jnp.where(rises, sk + b["SK_POINTS_PER_LEVEL"], sk)
    for name, value in (("level", level), ("nextLevelExp", nxt), ("nextLevelExpTotal", total),
                        ("abilityPoints", ab), ("skillPoints", sk)):
        put(w, out, name, value)
    return out


def awards(w, state, made, amount):
    """A phase's awards gained at its end: amount and made are per giver ([characters, ...] last the
    receiver). Each award is worked out from the levels the phase found and summed per receiver; a
    monster gains nothing. Where the phase made two awards or more and a level was reached, every
    receiver is marked (the merge's level bit). (state, bits)."""
    C = state["present"].shape[0]
    player = state["kind"] == 0
    counts = jnp.sum(made, axis=0).astype(jnp.int32) * player
    summed = jnp.sum(jnp.where(made, amount, 0), axis=0).astype(jnp.int32) * player
    out = gain(w, state, summed)
    rose = ((out["level"] != state["level"]) & (counts > 0)).any()
    level_bit = jmath.shl(1, w("Merge.BIT_LEVEL"))
    return out, jnp.where((counts > 0) & (jnp.sum(counts) > 1) & rose, level_bit, 0).astype(jnp.int32)


def damage(w, d, state):
    """Phase 7: every hit of the tick lands at once: (state, bits). A living character loses its
    tick's damage, never below 0, and its last hitter, if another present, earns experience by
    both their levels as the phase found them."""
    out = dict(state)
    C = state["present"].shape[0]
    me = jnp.arange(C, dtype=jnp.int32)
    hit = (state["present"] != 0) & (state["alive"] != 0) & (state["dmgIn"] > 0)
    put(w, out, "health", jnp.where(hit, jnp.maximum(state["health"] - state["dmgIn"], 0), state["health"]))
    src = state["lastHitBy"]
    s = jnp.clip(src, 0, C - 1)
    earns = hit & (src >= 0) & (src != me) & (state["present"][s] != 0)
    level = state["level"]
    amount = bonus(w, state, s, jmath.rnd(level, level[s]) + level)
    made = earns[:, None] & (s[:, None] == me[None, :])                         # [hit, receiver]
    return awards(w, out, made, amount[:, None])


def player_deaths(state):
    """Every team's players' deaths, team numbers from 1 (World.playerDeaths): Monster Attack's count
    against its budget, and what its observation shows."""
    return jnp.sum(state["teamDeaths"][1:]).astype(jnp.int32)


def players_present(state):
    """The players present, every team's (World.playersPresent)."""
    return jnp.sum((state["present"] != 0) & (state["kind"] == 0)).astype(jnp.int32)


def die(w, d, state, dies):
    """A death's own writes where `dies` holds, whoever killed (World.die): health 0, not alive, a
    death to itself and to its team (a player's, of a team in the count), standing, and the
    respawn's wait; in Monster Attack the overrun latched. A kill's reward is its caller's: phase
    8's, and none for a death by an item. The deaths of one call are one: the latch reads the count
    after them all, as the game's latch, set at the first death that reaches the budget, holds."""
    out = dict(state)
    put(w, out, "health", jnp.where(dies, 0, state["health"]))
    put(w, out, "alive", jnp.where(dies, 0, state["alive"]))
    put(w, out, "deaths", jnp.where(dies, state["deaths"] + 1, state["deaths"]))
    put(w, out, "moveDir", jnp.where(dies, w("Directions.NONE"), state["moveDir"]))
    teams = state["teamDeaths"].shape[0]
    side = state["team"]
    counted = dies & (state["kind"] == 0) & (side > 0) & (side < teams)
    fallen = jnp.sum(counted[None, :] & (side[None, :] == jnp.arange(teams, dtype=jnp.int32)[:, None]), axis=1).astype(jnp.int32)
    deaths = jmath.add(state["teamDeaths"], fallen)
    put(w, out, "teamDeaths", deaths)
    ma = w.scenario["modeName"] == "ma"
    if ma:
        # The overrun, latched by a death that uses the budget up: every team's players' deaths
        # against lives a player present (World.deathBudget), the tick after this one
        budget = jmath.mul(d["scenario"]["lives"], players_present(state))
        over = (state["overrun"] == 0) & counted.any() & (player_deaths(out) >= budget)
        put(w, out, "overrun", jnp.where(over, jmath.add(state["tick"], 1), state["overrun"]))
    wait = jmath.div(w.settings["balance"]["RESPAWN_MS"], w.settings["tickMillis"])
    if npcs.present(w):
        # A monster of a known kind comes back after its kind's respawnMs, at least a tick on; in
        # Monster Attack its corpse lies for MA_CORPSE_MS and is then freed (clocks)
        known, kind = npcs.kinds(w, state["kind"])
        ms = w.settings["balance"]["MA_CORPSE_MS"] if ma else kind["respawnMs"]
        own = jnp.maximum(1, jmath.div(ms, w.settings["tickMillis"]))
        wait = jnp.where((state["kind"] != 0) & known, own, wait)
    put(w, out, "respawnTicks", jnp.where(dies, wait, state["respawnTicks"]))
    return out


def deaths(w, d, state):
    """Phase 8: every living character at no health dies at once, so two may kill each other: it
    stops, counts a death to itself and to its team, and waits to come back (die). (state, the
    merge's bits, None where no award is made.)

    Its killer, another character present: a monster's kill earns nothing; a monster killed pays
    the player who killed it a count of its own (npcKills), its kind's credits and experience, each
    MEGA_REWARD times for a Mega, the experience gained at the phase's end from the levels the phase
    found (awards); a player killed counts a kill, scores the dead one's level and pays that level in
    credits and a draw more. A world with no monster pays none of a monster's (a static choice).
    """
    b = w.settings["balance"]
    C = state["present"].shape[0]
    me = jnp.arange(C, dtype=jnp.int32)
    dies = (state["present"] != 0) & (state["alive"] != 0) & (state["health"] <= 0)
    out = die(w, d, state, dies)

    killer = state["lastHitBy"]
    k = jnp.clip(killer, 0, C - 1)
    killed = dies & (killer >= 0) & (killer != me) & (state["present"][k] != 0) & (state["kind"][k] == 0)
    kill = killed & (state["kind"] == 0)
    by = kill[:, None] & (k[:, None] == me[None, :])                            # [dead, killer]
    drawn = draws.below(state["seed_low"], state["seed_high"], state["tick"], w("Draws.Site.KILL_CREDITS"), me,
                        b["KILL_CREDITS_SPREAD"] + 1)
    level = state["level"]
    pay = [("kills", by, 1), ("score", by, level), ("credits", by, level + drawn)]
    if npcs.present(w):
        known, kind = npcs.kinds(w, state["kind"])
        prey = killed & (state["kind"] != 0)
        paid = (prey & known)[:, None] & (k[:, None] == me[None, :])           # [dead, killer]
        times = jnp.where(state["npcMega"] != 0, b["MEGA_REWARD"], 1)
        pay += [("npcKills", prey[:, None] & (k[:, None] == me[None, :]), 1), ("credits", paid, kind["creditReward"] * times)]
        if w.scenario["modeName"] == "ma":
            # Monster Attack's score: the monsters a team has killed, the killer's team's
            teams = state["teamScore"].shape[0]
            side = state["team"][k]
            scored = prey & (side > 0) & (side < teams)
            got = jnp.sum(scored[None, :] & (side[None, :] == jnp.arange(teams, dtype=jnp.int32)[:, None]), axis=1)
            put(w, out, "teamScore", jmath.add(out["teamScore"], got.astype(jnp.int32)))
    for name, at, each in pay:
        got = jnp.sum(jnp.where(at, jnp.broadcast_to(jnp.asarray(each, jnp.int32), (C,))[:, None], 0), axis=0)
        put(w, out, name, jmath.add(out[name], got.astype(jnp.int32)))
    if not npcs.present(w):
        return out, None
    return awards(w, out, paid, bonus(w, state, k, kind["expReward"] * times)[:, None])


# --- phase 9: the modes' scores and a round's end ------------------------------------------------

#: The modes whose score is the team's own count (teamScore: points held, flags carried home,
#: monsters killed), not its players' scores summed.
COUNTED_MODES = ("dom", "ctf", "ma")


def team_sum(w, state, team, field):
    """A count of a team's present players summed (score, kills, deaths): the one team sum. A
    count a round holds stays far below 2^31 summed over every character."""
    mine = (state["present"] != 0) & (state["kind"] == 0) & (state["team"] == team)
    return jnp.sum(jnp.where(mine, state[field], 0)).astype(jnp.int32)


def score_of(w, state, team):
    """A team's score, the one score by mode that a round's end, the leading score and the winner
    read: the team's own count (teamScore) in domination, capture the flag and Monster Attack, else
    its players' scores summed (each the levels of the players it killed, at their deaths). The
    mode is static, so a world computes its mode's rule alone."""
    if w.scenario["modeName"] in COUNTED_MODES:
        return state["teamScore"][team]
    return team_sum(w, state, team, "score")


def leading_score(w, state):
    """The highest score a side holds: a player's in deathmatch, a team's in every team mode."""
    if w.scenario["modeName"] == "dm":
        players = (state["present"] != 0) & (state["kind"] == 0)
        return jnp.maximum(0, jnp.max(jnp.where(players, state["score"], 0)))
    teams = state["teamScore"].shape[0]
    return jnp.maximum(0, jnp.max(jnp.stack([score_of(w, state, t) for t in range(1, teams)])))


def round_over(w, d, state):
    """Whether the round is over: Monster Attack overrun, its clock run out, or a score at its limit (0: none)."""
    ticks, limit = d["scenario"]["roundTicks"], d["scenario"]["scoreLimit"]
    over = ((ticks > 0) & (state["tick"] >= ticks)) | ((limit > 0) & (leading_score(w, state) >= limit))
    if w.scenario["modeName"] == "ma":
        over = over | (state["overrun"] != 0)
    return over


# --- the tick -----------------------------------------------------------------------------------

def tick_bits(w, d, state, actions, sees=None):
    """One tick of the world with every character's action, the phases in the game's order:
    (state, the merge's bits of the tick per character). sees is who sees whom on `state` where
    the caller made it already (a decision's facts, which the agents were handed), else made here.

    Phase 9 writes nothing in deathmatch and team deathmatch, whose scores a death writes.
    """
    sees = gates.sight_of(w, d, state) if sees is None else sees
    state, ordered, found = to_pool(w, d, state, actions, sees)
    state, phased = from_pool(w, d, state, found)
    return state, ordered | phased


def _merged(bits, more):
    """The merge's bits of two parts of a tick, where the second may have merged nothing (None)."""
    return bits if more is None else bits | more


def to_pool(w, d, state, actions, sees):
    """A tick up to phase 6, sees as tick_bits': the order block and phases 0 to 5, (the state
    phase 6 finds, the bits of the order block and phase 2, the monsters' targets as phase 0 found
    them). The one way to that state, which tick_bits steps through and a test reads to count what
    phase 6 merges (pool.set_counts)."""
    state, ordered = orders(w, d, state, actions, sees)
    state, acted, found = before_pool(w, d, state, actions)
    return state, _merged(ordered, acted), found


def phases(w, d, state, actions):
    """The tick after its order block, phases 0 to 9 and the tick's count: (state, the merge's
    bits of the tick per character)."""
    state, acted, found = before_pool(w, d, state, actions)
    state, phased = from_pool(w, d, state, found)
    return state, _merged(phased, acted)


def before_actions(w, d, state, actions, sees=None):
    """Phases 0 and 1: the monsters decide (npcs.phase0) and the clocks run, (state, actions with
    the monsters' written in; None asks with no host's actions, the monsters' targets as phase 0
    found them, npcs.phase0's one taking). What phase 2 meets, and the one door
    the action mask asks of it by (encode.mask), so the mask meets every phase the step's actions
    meet. sees: who sees whom on `state` where the caller made it (the mask's facts), handed to phase 0
    so no line is marched twice."""
    state, actions, found = npcs.phase0(w, d, state, actions, sees)
    return clocks(w, d, state), actions, found


def before_pool(w, d, state, actions):
    """Phases 0 to 5: phases 0 and 1 (before_actions), the actions, the moves, the knockback and the
    map's points: (state, phase 2's bits, None where it merged nothing, the monsters' targets as
    phase 0 found them). Those targets are npcs.phase0's one taking, which its hunters pick by and
    Monster Attack's spawner weighs by (from_pool)."""
    state, actions, found = before_actions(w, d, state, actions)
    state, acted = act(w, d, state, actions)
    state = move(w, d, state)
    state = knockback(w, d, state)
    return map_points(w, d, state), acted, found


def from_pool(w, d, state, found):
    """Phases 6 to 9 and the tick's count, from the state phase 6 finds: (state, the merge's bits
    of the tick per character). Phase 9 is the mode's objectives (objectives.phase9). found: the
    monsters' targets as phase 0 found them (before_pool's), which Monster Attack's spawner weighs
    its pick by (World.huntFound)."""
    state, pooled = pool.phase(w, d, state)
    state, awarded = damage(w, d, state)
    state, paid = deaths(w, d, state)
    state = objectives.phase9(w, d, state, found)
    out = dict(state)
    put(w, out, "tick", jmath.add(state["tick"], 1))
    return out, _merged(pooled | awarded, paid)


def tick(w, d, state, actions, sees=None):
    """One tick of the world with every character's action: the next state (sees as tick_bits)."""
    return tick_bits(w, d, state, actions, sees)[0]
