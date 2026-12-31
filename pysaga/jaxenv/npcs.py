"""Phase 0: the monsters' decisions, before the clocks and after the order block, as the game's
World.decideNpcs runs them.

A monster is a character row of kind not 0. Each decides on the state as phase 0 finds it and writes
its own action and memory (npcTarget, npcAnswer, npcWait), which are the world's state, and, where no
walk leads home, its own place. It walks by walk.py's interface, never a search of its own.

Every monster decides at once: each writes its own row alone, and what it reads of another is a
character it may chase, which no monster is (two monsters are never enemies), so no monster's decision
depends on another's made first. Its draws (a stand's length, a stroll's heading) are keyed by its
slot and the tick, drawn for every monster and taken where its decision makes them, as the game draws
them only there.

The monsters stand in the rows after the agents (the scenario's homes, filled in order from the
agents' count on), a static range: a world with none runs none of this and compiles the program it
compiled before. In Monster Attack every monster is a hunter (hunt): no leash, no home, no sight
needed; it keeps a player it can hunt and else picks one (pick), which the spawner's pick shares.
"""
import jax.numpy as jnp

from . import core, draws, gates, jmath, pool, sight, walk
from . import step as steps

I32 = jnp.int32

def present(w):
    """Whether the world holds monsters: a static question of the scenario."""
    return w.characters > w.agents


def rows(w):
    """The rows a monster stands in: those after the agents, static."""
    return jnp.arange(w.agents, w.characters, dtype=I32)


def kinds(w, kind):
    """Each kind's row of the monsters' table (World.npcKind), and whether the table holds the kind:
    (known, {column: value}). A row of no known kind decides nothing."""
    table = core.table(w, "npcs")
    n = core.rows(w, "npcs")
    k = jnp.clip(kind, 0, n - 1)
    known = (kind > 0) & (kind < n) & (table["present"][k] != 0)
    return known, {c: v[k] for c, v in table.items()}


def sight_from(w, d, state, m):
    """Whether each monster of rows m sees each character on the state phase 0 finds: [monsters,
    characters]. Phase 0's own march, of its own state (the order block may have moved a character
    since the tick's sight was made), and of the monsters' lines alone."""
    x, y = steps.pixel(w, state["posX"]), steps.pixel(w, state["posY"])
    return sight.line_of_sight(w, d, x[m][:, None], y[m][:, None], x[None, :], y[None, :])


def pause(w, state, m, kind):
    """A stand's length in ticks for each monster of rows m, drawn from its kind's range: at least
    one, at most a short's."""
    spread = jnp.maximum(1, kind["pauseMaxMs"] - kind["pauseMinMs"] + 1)
    drawn = draws.below(state["seed_low"], state["seed_high"], state["tick"], w("Draws.Site.NPC_PAUSE"), m, spread)
    return jnp.maximum(1, jnp.minimum(jmath.SHORT_MOST, jmath.div(kind["pauseMinMs"] + drawn, w.settings["tickMillis"])))


def stopped(w, move_dir):
    """A stop, or nothing where the character already stands: movement is latched."""
    return jnp.where(move_dir == w("Directions.NONE"), w("Actions.NOOP"), w("Actions.STOP"))


def tick_walk(w, speed):
    """How far a character walks in one tick, in whole pixels rounded up (Steering.walk's reach)."""
    return steps.pixel_up(w, steps.step_per_tick(w, speed))


def _at(table, t):
    """Each monster's entry of a [monsters, characters] table at its character t; False where t names
    no character (none, home)."""
    C = table.shape[1]
    there = (t >= 0) & (t < C)
    return there & jnp.take_along_axis(table, jnp.clip(t, 0, C - 1)[:, None], axis=1)[:, 0]


def _closes_by(w, x, y, tx, ty, move_dir):
    """The direction a closing monster has to keep: its own, but none for the last steps, in which it
    squares up to its target (Steering.SQUARESUP)."""
    return jnp.where(jmath.within(x, y, tx, ty, w("Steering.SQUARESUP")), w("Directions.NONE"), move_dir)


def close_and_bite(w, d, st, m, x, y, tx, ty, backed, walked, move_dir):
    """Each monster of rows m closing on its target at (tx, ty) (World.closeAndBite): within its
    swing's box a bite where it may cast, else a stop; within MELEESTEP a step back (backed), else a
    walk there (walked). backed and walked are its caller's, made toward the target where it chases.
    (the action, the stop it would make), the stop for a caller that stands a monster elsewhere."""
    A = lambda name: w("Actions." + name)
    bar = st["hotbar"].shape[1]
    selected = st["hotbar"][m, jnp.clip(st["selectedSlot"][m], 0, bar - 1)]
    bites = gates.castable(w, d, st, None, m, selected, -1, reach=False) & pool.free_rows(w, st).any()
    stop = stopped(w, move_dir)
    return jnp.where(walk.in_melee_box(w, st["facing"][m], tx - x, ty - y),
                     jnp.where(bites, A("USE_UNTARGETED"), stop),
                     jnp.where(jmath.within(x, y, tx, ty, w("Steering.MELEESTEP")), backed, walked)), stop


def huntable(w, d, st, m, x, y):
    """Whether each hunter of rows m, at (x, y), may hunt each character (World.huntable): a living
    player present, not itself, hostile to it, and a walk away. [hunters, characters]."""
    C = st["present"].shape[0]
    j = jnp.arange(C, dtype=I32)
    monster = st["kind"] != 0
    px, py = steps.pixel(w, st["posX"]), steps.pixel(w, st["posY"])
    hostile = gates.offends(st, m[:, None], j[None, :])
    player = (st["present"] != 0) & (st["alive"] != 0) & ~monster
    return ((j[None, :] != m[:, None]) & player[None, :] & hostile
            & walk.reachable(w, d, x[:, None], y[:, None], px[None, :], py[None, :]))


def pick(w, st, site, m, may, found):
    """The player each hunter of rows m picks (World.pickTarget), or -1 where it may hunt nobody:
    among those it may hunt (may), each weighed HUNT_WEIGHT / (1 + a)^2, a the other living monsters
    whose target phase 0 found was that player (found, World.huntFound), one draw below the total at
    the site, keyed by the hunter, taken through the weights in slot order. Every hunter's weights
    read the targets as phase 0 found them, so the picks of one tick are made at once."""
    C = st["present"].shape[0]
    j = jnp.arange(C, dtype=I32)
    living = (st["kind"] != 0) & (st["present"] != 0) & (st["alive"] != 0)
    after = living[:, None] & (found[:, None] == j[None, :])                    # [monster, player]
    a = jnp.sum(after, axis=0).astype(I32)[None, :] - after[m].astype(I32)
    weight = jnp.where(may, jmath.div(w("World.HUNT_WEIGHT"), (1 + a) * (1 + a)), 0)
    total = jnp.sum(weight, axis=1).astype(I32)
    drawn = draws.below(st["seed_low"], st["seed_high"], st["tick"], site, m, jnp.maximum(total, 1))
    passed = jnp.cumsum(weight, axis=1) > drawn[:, None]
    return jnp.where(total > 0, jnp.argmax(passed, axis=1).astype(I32), -1)


def hunt(w, d, st, actions, m, x, y, deciding, acting, found):
    """Monster Attack's phase 0 (World.decideHunter), every hunter at once: it keeps a target it may
    still hunt and else picks one weighed by `found`, the targets phase 0 found (phase0 takes them,
    World.huntFound), forgets any wait, and closes on its target and bites, or stands where it has
    none. (state, actions) as phase0's."""
    A = lambda name: w("Actions." + name)
    C = st["present"].shape[0]
    may = huntable(w, d, st, m, x, y)
    held = st["npcTarget"][m]
    target = jnp.where(_at(may, held), held, pick(w, st, w("Draws.Site.HUNT_TARGET"), m, may, found))
    px, py = steps.pixel(w, st["posX"]), steps.pixel(w, st["posY"])
    t = jnp.clip(target, 0, C - 1)
    tx, ty = px[t], py[t]
    move_dir = st["moveDir"][m]
    backed = walk.back_off(w, d, x, y, tx - x, ty - y)
    walked = walk.as_monster(w, d, x, y, _closes_by(w, x, y, tx, ty, move_dir), tx, ty, tick_walk(w, st["speed"][m]))
    closing, stop = close_and_bite(w, d, st, m, x, y, tx, ty, backed, walked, move_dir)
    act = jnp.where(target < 0, stop, closing)
    out = dict(st)
    for name, value in (("npcTarget", target), ("npcWait", 0)):
        steps.put(w, out, name, st[name].at[m].set(jnp.where(acting, value, st[name][m])))
    actions = jnp.full((C,), A("NOOP"), I32) if actions is None else jnp.asarray(actions, I32)
    return out, actions.at[m].set(jnp.where(deciding, jnp.where(acting, act, A("NOOP")), actions[m]))


def phase0(w, d, state, actions, sees=None):
    """Phase 0: every monster's decision, (state, actions, found): its action written over whatever the
    host put in its slot (a dead monster's and one of no known kind a no-op), its memory and, where
    no walk leads home, its place. The state and actions as they were in a world with no monster.
    actions None: no host's (the mask's question), every other slot's a no-op. sees: who sees whom
    on this same state where the caller made it already (the mask's facts), else marched here
    (sight_from: the step's phase 0 finds the state the order block left). found: the monsters'
    targets as phase 0 finds them (World.huntFound), taken here once: Monster Attack's hunters weigh
    their pick by them, and so does its spawner in phase 9 (step.before_pool hands them on).

    A kept target that can no longer be chased sends the monster home. With none, it chases whoever
    hit it last tick from anywhere, runs from one it cannot walk to for NPC_FLEE_MS, else takes the
    nearest it sees within its aggro radius that it may chase, the lower slot on a tie. Chasing, it
    bites where its swing would land, steps back within MELEESTEP, else walks. Going home, it walks
    there, is put there where no walk leads, and there stands a drawn while. Idle, a stand and a
    stroll in a drawn direction by turns (npcWait: above 0 standing, below 0 strolling)."""
    found = state["npcTarget"]
    if not present(w):
        return state, actions, found
    k = lambda name: w("World." + name)
    A = lambda name: w("Actions." + name)
    st = state
    m = rows(w)
    C = st["present"].shape[0]
    j = jnp.arange(C, dtype=I32)
    px, py = steps.pixel(w, st["posX"]), steps.pixel(w, st["posY"])
    x, y = px[m], py[m]
    hx, hy = steps.pixel(w, st["spawnX"][m]), steps.pixel(w, st["spawnY"][m])
    known, kind = kinds(w, st["kind"][m])
    deciding = (st["present"][m] != 0) & (st["kind"][m] != 0)
    acting = deciding & (st["alive"][m] != 0) & known
    if w.scenario["modeName"] == "ma":
        return hunt(w, d, st, actions, m, x, y, deciding, acting, found) + (found,)
    leash = st["npcLeash"][m]
    reach = jmath.add(leash, kind["aggroPx"])

    # Whom each monster may answer (present, alive, visible, hostile, not itself), and chase: a walk
    # away, from anywhere (one who hit it) or within its reach of home
    hostile = gates.offends(st, m[:, None], j[None, :])
    answerable = ((j[None, :] != m[:, None]) & (st["present"] != 0)[None, :] & (st["alive"] != 0)[None, :]
                  & (st["visible"] != 0)[None, :] & hostile)
    anywhere = answerable & walk.reachable(w, d, x[:, None], y[:, None], px[None, :], py[None, :])
    near = anywhere & jmath.within(hx[:, None], hy[:, None], px[None, :], py[None, :], reach[:, None])

    # A flight goes on while its wait runs; a kept target that can no longer be chased sends it home
    none, home = jnp.int32(-1), k("NPC_HOME")
    target, wait = st["npcTarget"][m], st["npcWait"][m]
    answer = jnp.where(target >= 0, st["npcAnswer"][m], k("ANSWER_NONE"))
    fleeing = answer == k("ANSWER_FLEE")
    source = jnp.where(fleeing & (wait < 0), target, none)
    target = jnp.where(fleeing, none, target)
    answer = jnp.where(fleeing, k("ANSWER_NONE"), answer)
    kept = jnp.where(answer == k("ANSWER_CHASE"), _at(anywhere, target), _at(near, target))
    lost = (target >= 0) & ~kept
    target = jnp.where(lost, home, target)
    answer = jnp.where(lost, k("ANSWER_NONE"), answer)

    # With none: last tick's hitter chased, or run from; else the nearest it sees and may chase
    free = target < 0
    hitter = st["lastHitBy"][m]
    chases = free & _at(anywhere, hitter)
    runs = free & ~chases & _at(answerable, hitter)
    looks = free & ~chases & ~runs
    aggro = jmath.within(x[:, None], y[:, None], px[None, :], py[None, :], kind["aggroPx"][:, None])
    seen = sight_from(w, d, st, m) if sees is None else sees[m]
    may = near & aggro & seen
    apart = jmath.dist2(x[:, None], y[:, None], px[None, :], py[None, :])
    nearest = jnp.argmin(jnp.where(may, apart, jnp.iinfo(I32).max), axis=1).astype(I32)
    found = looks & may.any(axis=1)
    target = jnp.where(chases, hitter, jnp.where(found, nearest, target))
    answer = jnp.where(chases, k("ANSWER_CHASE"), answer)
    source = jnp.where(chases | found, none, jnp.where(runs, hitter, source))
    flight = jnp.maximum(1, jmath.div(w.settings["balance"]["NPC_FLEE_MS"], w.settings["tickMillis"]))
    wait = jnp.where(runs, jmath.neg(flight), wait)

    # Running on while the one it runs from can be answered; out of its leash with nothing to do, home
    runs_on = (target < 0) & _at(answerable, source)
    wait = jnp.where(~runs_on & (source >= 0), 0, wait)
    target = jnp.where(~runs_on & (target == none) & ~jmath.within(x, y, hx, hy, leash), home, target)
    chasing = ~runs_on & (target >= 0)
    homing = ~runs_on & (target == home)
    idle = ~runs_on & (target == none)

    # Home: walked to while a walk leads there, else put there; there, a stand
    arrived = jmath.within(x, y, hx, hy, k("NPC_ARRIVE"))
    walks_home = homing & ~arrived & walk.reachable(w, d, x, y, hx, hy)
    put_home = homing & ~arrived & ~walks_home
    rests = homing & ~walks_home
    move_dir = jnp.where(put_home, w("Directions.NONE"), st["moveDir"][m])

    # Idle: a stand runs down, a stroll runs down, and either ended begins the other
    standing, strolling = idle & (wait > 0), idle & (wait < 0)
    walks = jnp.minimum(st["speed"][m], w.settings["walkSpeedMax"])
    stroll = jnp.where(walks <= 0, 0, jmath.div(kind["wanderPx"] * 1000, jnp.maximum(walks, 1) * w.settings["tickMillis"]))
    turns = idle & (wait == 0)
    stands = turns & ((move_dir != w("Directions.NONE")) | (stroll <= 0))
    sets_off = turns & ~stands
    heading = draws.below(st["seed_low"], st["seed_high"], st["tick"], w("Draws.Site.NPC_HEADING"), m,
                          w("Directions.COUNT"))

    wait = jnp.where(chasing | walks_home, 0, wait)
    wait = jnp.where(rests | stands, pause(w, st, m, kind), wait)
    wait = jnp.where(runs_on | strolling, wait + 1, jnp.where(standing, wait - 1, wait))
    wait = jnp.where(sets_off, jmath.neg(jnp.minimum(stroll, jmath.SHORT_MOST)), wait)

    # The action: at its target a bite, a step back or a walk; a walk home; a flight; a stand or a stroll
    t, s = jnp.clip(target, 0, C - 1), jnp.clip(source, 0, C - 1)
    tx, ty = px[t], py[t]
    backed = walk.back_off(w, d, x, y, jnp.where(runs_on, px[s], tx) - x, jnp.where(runs_on, py[s], ty) - y)
    going = jnp.where(chasing, _closes_by(w, x, y, tx, ty, move_dir), move_dir)
    walked = walk.as_monster(w, d, x, y, going, jnp.where(chasing, tx, hx), jnp.where(chasing, ty, hy), tick_walk(w, st["speed"][m]))
    closing, stop = close_and_bite(w, d, st, m, x, y, tx, ty, backed, walked, move_dir)
    act = jnp.where(runs_on, backed, jnp.where(chasing, closing, jnp.where(walks_home, walked, stop)))
    act = jnp.where(strolling, A("NOOP"), jnp.where(sets_off, A("MOVE_FIRST") + heading, act))

    out = dict(st)
    remembered = jnp.where(runs_on, source, jnp.where(rests, none, target))
    for name, value in (("npcTarget", remembered), ("npcAnswer", jnp.where(runs_on, k("ANSWER_FLEE"), answer)),
                        ("npcWait", wait)):
        steps.put(w, out, name, st[name].at[m].set(jnp.where(acting, value, st[name][m])))
    placing = jnp.zeros((C,), bool).at[m].set(acting & put_home)
    for name, value in (("posX", steps.fixed(w, hx)), ("posY", steps.fixed(w, hy)), ("moveDir", w("Directions.NONE")),
                        ("kbRemaining", 0)):
        steps.put(w, out, name, jnp.where(placing, st[name].at[m].set(value), st[name]))
    out = steps.placed(w, d, out, placing)
    actions = jnp.full((C,), A("NOOP"), I32) if actions is None else jnp.asarray(actions, I32)
    return out, actions.at[m].set(jnp.where(deciding, jnp.where(acting, act, A("NOOP")), actions[m])), found
