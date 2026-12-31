"""What each agent perceives: its observation and the critic's state, as pairs of whole numbers,
and the one division that makes them the floats a learner reads.

An observation is the agent's own block, then one block for each of the first characters - 1 other
characters present (described: the scenario's characters, monsters included), in slot order, then the terrain round it and the share of the round left.
What an agent perceives of another is decided by the observability's channels, and nothing else:
each channel is a condition (a range, a clear line, a cone, a player's screen, the mini map's
marks, allies only, invisibility respected) and the reveal groups it grants, and an agent knows a
group where any channel grants it. A named mode is its channels; no mode has code of its own. A
moving cast is perceived where the cast is. The full bots are told by a mode of their own, the
export's (bot_sight), through the same reveal: a mode to perceive by is a Sight.

What is made for an observer is made for all of them at once: `who`, a static tuple of slots, says whose
rows, in its order (everyone: every agent's). It has no default, so a caller says who reads.
"""
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from jax import lax

from . import core, gates, jmath, maps, objectives, obsfields, pairs, places, pool, screen, shop, sight, step, view
from .core import Refused, Static

I32 = jnp.int32


def unported(scenario, ported=None):
    """What of a scenario the observation does not write as the game does, said, or None: a mode
    outside core.PORTED's (its objectives, the flags, the capture places and Monster Attack's counts,
    would read as zeros where the game shows them), monsters where PORTED's settings lack them
    (each a block of the game's observation, none of this one's), or an action layout outside
    PORTED's environment (the macro layout's observation adds its own numbers, and its mask is
    another). The one rule split refuses by and a test of what a learner is handed passes a trace
    over by."""
    ported = core.PORTED if ported is None else ported
    mode = scenario.get("modeName")
    if mode not in ported["world"]["modes"]:
        return "the objectives of %s are not ported" % mode
    if scenario.get("monsters", 0) > 0 and "monsters" not in ported["world"]["settings"]:
        return "monsters are not ported"
    layout = scenario["actionSpace"]["layout"]
    if layout not in ported["environment"]["actions"]:
        return "the %s action layout is not ported" % layout
    return None


def at_seed(o, od, seed_low, seed_high):
    """The observation's data on the map an episode of this seed plays (maps.at_seed of its world's):
    what every encoding of the episode's states reads. With one map it is od itself."""
    if maps.count(o.world) == 1:
        return od
    return dict(od, world=maps.at_seed(o.world, od["world"], seed_low, seed_high))


def _channels(mode):
    """An observation mode's channels, (static, data), as the export writes them: each one's code
    (allies only, invisibility respected, a clear line, the screen, the mini map, a cone's edge
    count and whether it is wide) and its range, its reveals and its cone's edges [count, 4]."""
    channels, data = [], []
    for c in mode["channels"]:
        edges = np.asarray(c.get("fovEdges") or [], np.int32).reshape(-1, 4)
        channels.append({"alliesOnly": bool(c["alliesOnly"]), "respectInvisibility": bool(c["respectInvisibility"]),
                         "requireLineOfSight": bool(c["requireLineOfSight"]), "screen": bool(c["screen"]),
                         "minimap": bool(c["minimap"]), "edges": int(edges.shape[0]), "wide": bool(c["fovWide"])})
        data.append({"range": jnp.int32(c["sightRangePx"]), "reveals": jnp.int32(c["reveals"]),
                     "edges": jnp.asarray(edges)})
    return channels, tuple(data)


def _marches(mode):
    """Whether a mode perceives a thing at a place by a clear line to it: only where a channel asks for one."""
    return not mode["full"] and any(c["requireLineOfSight"] for c in mode["channels"])


def split(export, ported=None):
    """The observation's (static, data), each holding the world's (core.Export.split) as world.

    static: full, the terrain's radius, the clock, each channel's code (_channels), the layout's
    sizes, whether a cast is perceived by a clear line. data: each channel's range, reveals and
    cone; the round's and the episode's ticks are the world's scenario data,
    and the terrain the world's map (maps.py). A range of 0 is none, a round of no length shows a full clock: values,
    so that observabilities of one structure share a program.
    bots, static and data: the sight the full bots are told by, where a slot of the scenario holds
    one, else None: what is told of them is made by it, and by nothing where nobody asks. learners_as_bots
    says that the learners' channels are the same, so that one reveal answers both.
    """
    sc = export.scenario
    why = unported(sc, ported) or view.faults(export.meta["view"])
    if why is not None:
        raise Refused("%s: %s" % (export.path, why))
    w, wd = export.split()
    o = sc["observability"]
    channels, channel_data = _channels(o)
    layout = export.meta["layout"]
    full = bool(o["full"])
    theirs, bots, bot_data = export.meta["bot_sight"], None, None
    if any(core.is_full_bot(f) for r in sc["roles"] if isinstance(r, dict) and "policy" in r and "sha256" not in r
           for f in core.bot_forms(str(r["policy"]))):
        seen, bot_data = _channels(theirs)
        bots = {"full": bool(theirs["full"]), "channels": seen, "cast_sight": _marches(theirs)}
    static = Static(
        world=w, full=full, terrain=int(o["terrain"]), clock=bool(o["clock"]), channels=channels,
        flag_fields=len(layout["obsLayout"]["FLAG_FIELDS"]), capture_fields=len(layout["obsLayout"]["CAPTURE_FIELDS"]),
        score_fields=len(layout["obsLayout"]["SCORE_FIELDS"]), ma_fields=len(layout["obsLayout"]["MA_FIELDS"]),
        shop_fields=len(layout["obsLayout"]["SHOP_FIELDS"]),
        obs_pairs=int(layout["obsPairs"]),
        critic_pairs=int(layout["criticPairs"]),
        cast_sight=_marches(o), bots=bots,
        learners_as_bots=bots is not None and (o["full"], o["channels"]) == (theirs["full"], theirs["channels"]))
    data = {"world": wd, "channels": channel_data}
    if bots is not None:
        data["bots"] = bot_data
    return static, data


# ---- The pool's casts ----

def casts(o, od, st):
    """What the pool says of each character's casts (CastScan): which of its 32 spells run, and its
    first two moving casts in pool order, each where it is and how it moves, in integers.

    Returns (spells [capacity, 32] bool, place) with place a dict of [capacity, 2] arrays: in (bool),
    x, y, vx, vy, vd, row, tier. Narrow by design, as its bytes are a decision's weight: a
    character's running spells are one 32-bit mask, an OR over its pool rows, and a cast place is
    the index of the character's c-th moving row, its numbers one gather of the rows' table.
    """
    k, ab = o, core.table(o.world, "abilities")
    cap = o.world.capacity
    rows = core.rows(o.world, "abilities")
    number = st["abNumber"]
    src = st["abSrc"]
    known = (number >= 0) & (number < rows)
    n = jnp.clip(number, 0, rows - 1)
    live = (st["abActive"] != 0) & known & (src >= 0) & (src < cap) & (ab["present"][n] != 0)
    i = jnp.clip(src, 0, cap - 1)
    d = {c: v[n] for c, v in ab.items()}
    # The place a spell has among the 32 a character can show, or -1 (places.py, the one rule)
    spell = places.spell_of(k, d, st["type"][i], st["category"][i])
    spells_n = k("ObsLayout.SPELLS")
    who = jnp.arange(cap)[:, None] == src[None, :]                                # [character, row]
    bit = jnp.where(live & (spell >= 0), jmath.shl(jnp.int32(1), jnp.clip(spell, 0, spells_n - 1)), 0)
    running = lax.reduce(jnp.where(who, bit[None, :], 0), jnp.int32(0), lax.bitwise_or, (1,))   # [character]
    spells = (jmath.srl(running[:, None], jnp.arange(spells_n)[None, :]) & 1) != 0
    # A shot, a falling boulder or a sweep: its own place, the first two of a character's in pool order
    template = d["template"]
    universal = template == k("AbilityDef.TEMPLATE_UNIVERSAL")
    point = (template == k("AbilityDef.TEMPLATE_POINT")) & (d["delayMs"] > 0)
    direct = template == k("AbilityDef.TEMPLATE_DIRECT")
    moving = live & (universal | point | direct)
    mine = who & moving[None, :]                                                  # [character, row]
    before = jnp.cumsum(mine.astype(I32), axis=1) - mine.astype(I32)              # moving rows before this one
    # Where each row is and how it moves
    fp = k("SimConfig.FP_SHIFT")
    dirn = st["abPhase"]
    has_dir = (dirn >= 0) & (dirn <= k("Directions.NONE"))
    dx_table = jnp.asarray(k("Directions.DX"), I32)
    dy_table = jnp.asarray(k("Directions.DY"), I32)
    ux = jnp.where(has_dir, dx_table[jnp.clip(dirn, 0, dx_table.shape[0] - 1)], 0)
    uy = jnp.where(has_dir, dy_table[jnp.clip(dirn, 0, dy_table.shape[0] - 1)], 0)
    parts = jnp.maximum(1, d["invPartition"])
    reach = jnp.maximum(1, jmath.div(d["invHeight"], parts))
    done = parts - st["abStacks"]
    from_x, from_y = pool.sweep_from(k, st, d, pairs.pixel(k, st["posX"])[i], pairs.pixel(k, st["posY"])[i])
    step = jmath.mul(ux, reach), jmath.mul(uy, reach)
    x = jnp.where(universal, jmath.sra(st["abPosX"], fp), jnp.where(point, st["abTargetX"], from_x + jmath.mul(step[0], done)))
    y = jnp.where(universal, jmath.sra(st["abPosY"], fp), jnp.where(point, st["abTargetY"], from_y + jmath.mul(step[1], done)))
    speed = d["speedPxPerSec100"]
    vx = jnp.where(universal, jmath.mul(st["abDirX"], speed), jnp.where(point, 0, jmath.mul(step[0], 1000)))
    vy = jnp.where(universal, jmath.mul(st["abDirY"], speed), jnp.where(point, 0, jmath.mul(step[1], 1000)))
    vd = jnp.where(universal, jmath.mul(k("World.UNIT"), jmath.HUNDRED), jnp.where(point, 1, jnp.maximum(1, d["invIntervalMs"])))
    row = places.row_of(k, spell)
    tier = places.tier_of(k, spell)
    names = ("x", "y", "vx", "vy", "vd", "row", "tier")
    table = jnp.stack([x, y, vx, vy, vd, row, tier], axis=1)                      # [row, 7]
    at = [mine & (before == c) for c in range(k("ObsLayout.CAST_PLACES"))]        # each [character, row]
    held = jnp.stack([a.any(axis=1) for a in at], axis=1)                         # [character, place]
    got = table[jnp.stack([jnp.argmax(a, axis=1) for a in at], axis=1)]           # [character, place, 7]
    place = {name: jnp.where(held, got[..., j], 0) for j, name in enumerate(names)}
    place["in"] = held
    return spells, place


# ---- Who an agent describes, and what it perceives ----

def described(w):
    """How many other characters an observer describes, and an action may aim at: the scenario's
    characters but itself, monsters included, as the game hands its observation encoder the
    scenario's characters (SagaEnv). The one count of the observation's blocks and the mask's
    targets."""
    return w.characters - 1


def everyone(w):
    """Every agent's slot in order, as observers."""
    return tuple(range(w.agents))


def index(who):
    """The observers as an array of slots, beside another index."""
    return jnp.arange(len(who)) if who == tuple(range(len(who))) else jnp.asarray(who, I32)


def rows_of(who):
    """The observers as the index of their rows in an array with a row a slot, x[rows_of(who)]. Slots that stand
    a constant step apart, in rising order, are a slice (the first ones, every second one, a single one), any
    others are gathered: said here alone, so no caller has a case of its own."""
    first, step = who[0] if who else 0, who[1] - who[0] if len(who) > 1 else 1
    if step > 0 and who == tuple(range(first, first + step * len(who), step)):
        return slice(first, first + step * len(who), step)
    return index(who)


def others(o, st, who):
    """Each observer's blocks: the first described(w) present characters but itself, in slot order, -1
    where fewer are present. [observers, described]."""
    cap, n = o.world.capacity, len(who)
    slots = jnp.arange(cap)
    shown = (st["present"] != 0)[None, :] & (slots[None, :] != index(who)[:, None])   # [observer, slot]
    rank = jnp.cumsum(shown.astype(I32), axis=1) - 1
    out = []
    for b in range(described(o.world)):
        hit = shown & (rank == b)
        out.append(jnp.where(hit.any(axis=1), jnp.argmax(hit, axis=1), -1))
    return jnp.stack(out, axis=1) if out else jnp.zeros((n, 0), I32)


def admits(channel, data, facing, dx, dy):
    """Whether the channel's cone admits the direction (dx, dy) from an observer facing `facing`:
    channel its static part, data its arrays."""
    count = channel["edges"]
    if count == 0:
        return jnp.ones(jnp.broadcast_shapes(jnp.shape(facing), jnp.shape(dx)), bool)
    f = jnp.clip(facing, 0, count - 1)
    e = data["edges"][f]
    ax, ay, bx, by = e[..., 0], e[..., 1], e[..., 2], e[..., 3]
    to_a = jmath.sub(jmath.mul(bx, dy), jmath.mul(by, dx))
    from_a = jmath.sub(jmath.mul(dx, ay), jmath.mul(dy, ax))
    if channel["wide"]:
        inside = ~((to_a < 0) & (from_a < 0))
    else:
        ahead = jmath.add(jmath.mul(ax + bx, dx), jmath.mul(ay + by, dy))
        inside = (to_a >= 0) & (from_a >= 0) & (ahead >= 0)
    return inside | (facing < 0) | (facing >= count) | ((dx == 0) & (dy == 0))


class Sight(NamedTuple):
    """An observation mode as an observer perceives by it: the static channels and their data, whether
    it shows everything, and whether it marches a line to a cast or a flag."""
    full: bool
    channels: tuple
    data: tuple
    cast_sight: bool


def sight_of_mode(mode):
    """A Sight from an observation mode as an export writes one (its scenario's "observability")."""
    channels, data = _channels(mode)
    return Sight(bool(mode["full"]), channels, data, _marches(mode))


def learners_sight(o, od):
    """The sight the observation is made by: the scenario's own."""
    return Sight(o.full, o.channels, od["channels"], o.cast_sight)


def bots_sight(o, od):
    """The sight the full bots are told by: the export's, whatever the learners are told."""
    return Sight(o.bots["full"], o.bots["channels"], od["bots"], o.bots["cast_sight"])


def reveal_at(o, od, by_sight, st, observer, kind, bx, by, ally, alive, visible, clear):
    """What the observer perceives by a sight of something at pixel (bx, by), a character, a flag or
    a cast by its kind (screen.py's), as a mask: the union of what each channel admitting it grants,
    the groups and beside them that a view tells its place (ObsLayout.VIEW), with existence where
    anything is. ally whether it is the observer's team's; alive and visible a character's, true of
    a flag, a hidden carrier's too, and of a cast; clear whether the line from the observer to it is
    (only read where a channel asks for one)."""
    k, w = o, o.world
    shape = jnp.broadcast_shapes(jnp.shape(observer), jnp.shape(bx), jnp.shape(ally), jnp.shape(visible))
    if by_sight.full:
        return jnp.full(shape, k("ObsLayout.WHOLE"), I32)
    ax, ay = pairs.pixel(k, st["posX"])[observer], pairs.pixel(k, st["posY"])[observer]
    dx, dy = jmath.sub(bx, ax), jmath.sub(by, ay)
    mask = jnp.zeros(shape, I32)
    for c, cd in zip(by_sight.channels, by_sight.data):
        ok = jnp.ones(shape, bool)
        if c["alliesOnly"]:
            ok = ok & ally
        if c["respectInvisibility"]:
            ok = ok & visible
        if c["minimap"]:
            ok = ok & screen.on_map(kind, alive, visible)
        if c["screen"]:
            cols, rows = maps.size(w, od["world"])
            ok = ok & screen.shows(w, jmath.shl(cols, w.shift), jmath.shl(rows, w.shift), ax, ay, bx, by)
        ok = ok & ((cd["range"] <= 0) | jmath.within(ax, ay, bx, by, cd["range"]))    # a range of 0 is none
        ok = ok & admits(c, cd, st["facing"][observer], dx, dy)
        if c["requireLineOfSight"]:
            ok = ok & clear
        mask = jnp.where(ok, mask | cd["reveals"], mask)
    return jnp.where(mask == k("ObsLayout.NONE"), k("ObsLayout.NONE"), mask | k("ObsLayout.EXISTENCE"))


def allies(st, a, b):
    """Whether two characters are on one team: team 0 is nobody's."""
    return (st["team"][a] == st["team"][b]) & (st["team"][b] != 0)


def reveal(o, od, by_sight, st, sees):
    """What every character perceives of every other by a sight: [observer, target] reveal masks.
    Itself whole, an absent character not at all."""
    k = o
    cap = o.world.capacity
    me, t = jnp.arange(cap)[:, None], jnp.arange(cap)[None, :]
    px, py = pairs.pixel(k, st["posX"]), pairs.pixel(k, st["posY"])
    r = reveal_at(o, od, by_sight, st, me, screen.CHARACTER, px[t], py[t], allies(st, me, t),
                  st["alive"][t] != 0, st["visible"][t] != 0, sees)
    r = jnp.where(st["present"][t] == 0, k("ObsLayout.NONE"), r)
    return jnp.where(me == t, k("ObsLayout.WHOLE"), r)


# ---- A state's facts, made once ----

class Facts(NamedTuple):
    """What a state hands on to every part that reads it, made once a state by facts() and taken as
    an argument everywhere else (check_jaxenv's FACTS): who sees whom ([capacity, capacity]), what
    each character perceives of each by the scenario's sight ([capacity, capacity] reveal masks), each
    character's casts (spells [capacity, 32], place); and by the sight the full bots are told by the
    same masks and which team's flag each perceives (bool [capacity, teams]), None where no slot holds
    such a bot, the flags outside capture the flag too."""
    sees: jnp.ndarray
    every: jnp.ndarray
    spells: jnp.ndarray
    place: dict
    bots: jnp.ndarray = None
    bot_flags: jnp.ndarray = None


def facts(o, od, st):
    """The state's facts, each computed once: the observation, the critic and the mask take them."""
    sees = gates.sight_of(o.world, od["world"], st)
    spells, place = casts(o, od, st)
    every = reveal(o, od, learners_sight(o, od), st, sees)
    bots = None if o.bots is None else every if o.learners_as_bots else reveal(o, od, bots_sight(o, od), st, sees)
    return Facts(sees=sees, every=every, spells=spells, place=place, bots=bots, bot_flags=_bot_flags(o, od, st))


def _bot_flags(o, od, st):
    """Which team's flag each character perceives by the full bots' sight (Facts.bot_flags)."""
    if o.bots is None or o.world.scenario["modeName"] != "ctf":
        return None
    who, by_sight = jnp.arange(o.world.capacity), bots_sight(o, od)
    return jnp.stack([jnp.zeros((o.world.capacity,), bool)]
                     + [observed_flag(o, od, by_sight, st, who, t)[0] for t in range(1, st["flagState"].shape[0])], axis=1)


# ---- The observation ----

def _cast_elements(o, st, observer, caster, place, c, r):
    """The eight numbers of cast place c of caster as observer perceives it with reveal mask r."""
    k = o
    on = place["in"][caster, c] & (caster >= 0)
    where = on & ((r & k("ObsLayout.POSITION")) != 0)
    what = on & ((r & k("ObsLayout.STATUS")) != 0)
    ax, ay = pairs.pixel(k, st["posX"])[observer], pairs.pixel(k, st["posY"])[observer]
    vel = jmath.mul(place["vd"][caster, c], k("ObsLayout.VELOCITY_SCALE"))
    return pairs.gated(on, [
        pairs.flag(where),
        pairs.flag(what),
        *pairs.gated(where, [pairs.put(jmath.sub(place["x"][caster, c], ax), k("ObsLayout.POSITION_SCALE")),
                             pairs.put(jmath.sub(place["y"][caster, c], ay), k("ObsLayout.POSITION_SCALE"))]),
        *pairs.gated(what, [pairs.put(place["vx"][caster, c], vel),
                            pairs.put(place["vy"][caster, c], vel),
                            pairs.put(place["row"][caster, c], k("ObsLayout.SPELL_ROWS")),
                            pairs.put(place["tier"][caster, c], k("ObsLayout.SPELL_PLACES"))]),
    ])


def observation(o, od, st, f, who):
    """The observers' observations as pairs: (num, den), each [observers, obsPairs]. f is the state's
    facts (facts)."""
    k = o
    n, cap = len(who), o.world.capacity
    me = index(who)
    spells, place, every = f.spells, f.place, f.every
    carrying = objectives.carried(o, st) != 0
    out = []
    # The agent's own block
    out += [(a[rows_of(who)], b[rows_of(who)]) for a, b in obsfields.own(k, st)]
    out += [pairs.flag(spells[me, s]) for s in range(k("ObsLayout.SPELLS"))]
    for c in range(k("ObsLayout.CAST_PLACES")):
        out += _cast_elements(o, st, me, me, place, c, jnp.full((n,), k("ObsLayout.WHOLE"), I32))
    out.append(pairs.flag(carrying[rows_of(who)]))
    # The objectives: capture the flag's flags, domination's capture places, every team mode's scores
    # and limit, Monster Attack's counts, each zeros where its mode is not the round's; then the shops
    out += flags(o, od, st, me)
    out += captures(o, od, st, me)
    out += [(jnp.broadcast_to(a, (n,)), jnp.broadcast_to(b, (n,))) for a, b in scores(o, od, st, me)]
    out += [(jnp.broadcast_to(a, (n,)), jnp.broadcast_to(b, (n,))) for a, b in ma_counts(o, od, st)]
    out.append(shops(o, od, st, me))
    # Each other character's block: the known flags, the fields (generated), its spells, its casts
    ids = others(o, st, who)                                                     # [observers, blocks]
    t = jnp.clip(ids, 0, cap - 1)
    obs_ = jnp.broadcast_to(me[:, None], ids.shape)
    r = jnp.where(ids < 0, k("ObsLayout.NONE"), every[obs_, t])
    block = [pairs.flag((r & k("ObsLayout." + g)) != 0) for g in obsfields.KNOWN]
    for num, den in obsfields.other(k, st, f.sees, carrying, every):
        num, den = jnp.broadcast_to(num, (cap, cap))[obs_, t], jnp.broadcast_to(den, (cap, cap))[obs_, t]
        block.append((jnp.where(ids < 0, 0, num), jnp.where(ids < 0, 1, den)))
    status = (r & k("ObsLayout.STATUS")) != 0
    block += [pairs.flag(status & spells[t, s]) for s in range(k("ObsLayout.SPELLS"))]
    for c in range(k("ObsLayout.CAST_PLACES")):
        cx, cy = place["x"][t, c], place["y"][t, c]
        there = jnp.ones(ids.shape, bool)
        clear = cast_sight(o, od, st, obs_, cx, cy) if o.cast_sight else there
        rc = reveal_at(o, od, learners_sight(o, od), st, obs_, screen.CAST, cx, cy, allies(st, obs_, t), there, there, clear)
        block += _cast_elements(o, st, obs_, jnp.where(ids < 0, -1, t), place, c, rc)
    num_b, den_b = pairs.stack(block)                                             # [observers, blocks, per block]
    own_num, own_den = pairs.lay(out, (n,))
    parts_num = [own_num, num_b.reshape(n, -1)]
    parts_den = [own_den, den_b.reshape(n, -1)]
    # The terrain round the agent's own block, walk flags then sight flags, rows from the top left
    if o.terrain > 0:
        tn, td = terrain(o, od, st, who)
        parts_num.append(tn)
        parts_den.append(td)
    if o.clock:
        cn, cd = clock(o, od, st)
        parts_num.append(jnp.broadcast_to(cn, (n, 1)))
        parts_den.append(jnp.broadcast_to(cd, (n, 1)))
    num, den = jnp.concatenate(parts_num, axis=1), jnp.concatenate(parts_den, axis=1)
    return num, den


def observed_flag(o, od, by_sight, st, me, t):
    """Where the observers me perceive team t's flag by a sight (ObsEncoder.observedFlagAt), in capture the flag:
    (seen [observers], x, y, in the round). POSITION at the flag's place, tested there as a cast's
    place is, an ally's where it is the observer's team's or its carrier is of the observer's team.
    The one rule the observation's flags, the macro layout's flag landmarks and a full bot's view read."""
    k, w, wd = o, o.world, od["world"]
    n = me.shape[0]
    x, y, live = objectives.place(w, wd, st)
    mine = st["team"][me]
    s = st["flagState"][t]
    carrier = jnp.clip(st["flagCarrier"][t], 0, st["present"].shape[0] - 1)
    ally = jnp.where(s == k("World.FLAG_CARRIED"), (st["team"][carrier] == mine) & (mine != 0), mine == t)
    there = jnp.ones((n,), bool)
    clear = cast_sight(o, od, st, me, x[t], y[t]) if by_sight.cast_sight else there
    r = reveal_at(o, od, by_sight, st, me, screen.FLAG, x[t], y[t], ally, there, there, clear)
    return (r & k("ObsLayout.POSITION")) != 0, x[t], y[t], live[t]


def flags(o, od, st, me):
    """Capture the flag's flags (ObsEncoder.flags) for the observers me: for each team 1 to
    FLAG_PLACES, where its flag is (known, dx, dy: POSITION at the flag's place, tested there as a
    cast's place is, an ally's where it is the observer's team's or its carrier is of the observer's
    team), its state (home, carried, dropped, away) and whether it is the observer's team's; zeros
    for a flag not in the round, and in every other mode."""
    k = o
    n = me.shape[0]
    fields = k("ObsLayout.FLAG_PLACES") * o.flag_fields
    if o.world.scenario["modeName"] != "ctf":
        return [pairs.zero((n,)) for _ in range(fields)]
    ax, ay = pairs.pixel(k, st["posX"])[me], pairs.pixel(k, st["posY"])[me]
    mine = st["team"][me]
    out = []
    for t in range(1, k("ObsLayout.FLAG_PLACES") + 1):
        s = st["flagState"][t]
        where, x, y, live = observed_flag(o, od, learners_sight(o, od), st, me, t)
        out += pairs.gated(live, [
            pairs.flag(where),
            *pairs.gated(where, [pairs.put(jmath.sub(x, ax), k("ObsLayout.POSITION_SCALE")),
                                 pairs.put(jmath.sub(y, ay), k("ObsLayout.POSITION_SCALE"))]),
            *[pairs.flag(jnp.broadcast_to(s == state, (n,))) for state in range(4)],
            pairs.flag(mine == t),
        ])
    return out


def map_point(k, st, me, x, y):
    """A point the map has, as the minimap marks it (ObsEncoder.mapPoint): known, and where it is
    from each observer of me. x and y broadcast against me, so many points are one question."""
    dx, dy = jmath.sub(x, pairs.pixel(k, st["posX"])[me]), jmath.sub(y, pairs.pixel(k, st["posY"])[me])
    scale = k("ObsLayout.POSITION_SCALE")
    return [pairs.flag(jnp.ones(dx.shape, bool)), pairs.put(dx, scale), pairs.put(dy, scale)]


def shops(o, od, st, me):
    """The shops (ObsEncoder.shops) for the observers me, in every mode: for each of the map's first
    SHOP_PLACES, that the map has it and where it is; zeros for a place the map lacks. One pair
    [observers, numbers]."""
    places = o("ObsLayout.SHOP_PLACES")
    if "shop" not in o.world.points:
        return pairs.zero(me.shape + (places * o.shop_fields,))
    point = maps.shop_points(o.world, od["world"], places)
    return pairs.beside(pairs.gated(point["present"] != 0, map_point(o, st, me[:, None], point["x"], point["y"])))


def captures(o, od, st, me):
    """Domination's capture places (ObsEncoder.captures) for the observers me: for each of the map's
    first CAPTURE_PLACES capture points, that the map has it, where it is from the observer, whether
    the observer's team or another holds it and counts on it, and the count over CAPTURE_MILLIS;
    zeros for a place the map lacks, and in every other mode. A capture point is a spawn row the
    compiler lists first (SimMapData.captures), so place k is the state's k."""
    k = o
    n = me.shape[0]
    places = k("ObsLayout.CAPTURE_PLACES")
    if o.world.scenario["modeName"] != "dom":
        return [pairs.zero((n,)) for _ in range(places * o.capture_fields)]
    point = maps.capture_points(o.world, od["world"], st["capOwner"].shape[0])
    mine = st["team"][me]
    milli = o.world.settings["balance"]["CAPTURE_MILLIS"]
    out = []
    for c in range(places):
        owner, counting = st["capOwner"][c], st["capTeam"][c]
        out += pairs.gated(point["present"][c] != 0, map_point(k, st, me, point["x"][c], point["y"][c]) + [
            pairs.flag((owner > 0) & (owner == mine)),
            pairs.flag((owner > 0) & (owner != mine)),
            pairs.flag((counting > 0) & (counting == mine)),
            pairs.flag((counting > 0) & (counting != mine)),
            pairs.put(jnp.broadcast_to(st["capProgress"][c], (n,)), milli),
        ])
    return out


def scores(o, od, st, me):
    """Every team mode's score (ObsEncoder.scores) for the observers me: each team's points as the
    mode counts them (step.score_of) over SCORE_SCALE and whether it is the observer's team,
    then the round's score limit over the same; zeros in a deathmatch, which has no teams."""
    k = o
    places, scale = k("ObsLayout.SCORE_PLACES"), k("ObsLayout.SCORE_SCALE")
    if o.world.scenario["modeName"] == "dm":
        return [pairs.zero(me.shape) for _ in range(places * o.score_fields + 1)]
    out = []
    for t in range(1, places + 1):
        out += [pairs.put(step.score_of(o.world, st, t), scale), pairs.flag(st["team"][me] == t)]
    out.append(pairs.put(od["world"]["scenario"]["scoreLimit"], scale))
    return out


def ma_counts(o, od, st):
    """Monster Attack's counts (ObsEncoder's and the critic's alike, ObsLayout.MA_FIELDS): every
    team's players' deaths, the lives a player, the players present, each over COUNT_SCALE; zeros in
    every other mode. Not gated: the team shares its budget."""
    if o.world.scenario["modeName"] != "ma":
        return [pairs.zero() for _ in range(o.ma_fields)]
    scale = o("ObsLayout.COUNT_SCALE")
    return [pairs.put(step.player_deaths(st), scale), pairs.put(od["world"]["scenario"]["lives"], scale),
            pairs.put(step.players_present(st), scale)]


def cast_sight(o, od, st, observer, x, y):
    """The line of sight from each observer's pixel to a cast's place."""
    k = o
    ax, ay = pairs.pixel(k, st["posX"])[observer], pairs.pixel(k, st["posY"])[observer]
    return sight.line_of_sight(o.world, od["world"], ax, ay, x, y)


def terrain(o, od, st, who):
    """The walk then the sight flags of the cells within the radius of each observer's own: [observers, 2 (2r + 1)^2]."""
    k = o
    n, r = len(who), o.terrain
    bx = maps.block(o.world, pairs.pixel(k, st["posX"])[rows_of(who)])
    by = maps.block(o.world, pairs.pixel(k, st["posY"])[rows_of(who)])
    off = jnp.arange(-r, r + 1)
    x = bx[:, None, None] + off[None, None, :]
    y = by[:, None, None] + off[None, :, None]
    flags = maps.flags(o.world, od["world"], ("walk", "view"), x, y)
    num = jnp.concatenate([f.reshape(n, -1).astype(I32) for f in flags], axis=1)
    return num, jnp.ones_like(num)


def clock(o, od, st):
    """The share of the round left: 1 at its start, 0 at its end, 1 throughout a round with no length."""
    length = od["world"]["scenario"]["roundTicks"]
    timed = length > 0
    left = jnp.clip(jmath.sub(length, st["tick"]), 0, jnp.maximum(length, 0))
    return pairs.put(jnp.where(timed, left, 1), jnp.where(timed, length, 1))


# ---- The critic's state ----

def critic(o, od, st, f):
    """The critic's state as pairs: (num, den), each [criticPairs]. f is the state's facts (facts).
    Each character's elements are stacked as one [characters, per character] array and laid out
    character after character, as one reshape."""
    k = o
    chars = o.world.characters
    spells, place = f.spells, f.place
    per = list(obsfields.state(k, st))                                           # each [capacity]
    per += [pairs.flag(spells[:, s]) for s in range(k("ObsLayout.SPELLS"))]
    for c in range(k("ObsLayout.CAST_PLACES")):
        on = place["in"][:, c]
        vel = jmath.mul(place["vd"][:, c], k("ObsLayout.VELOCITY_SCALE"))
        per += pairs.gated(on, [
            pairs.flag(on),
            pairs.put(place["x"][:, c], k("ObsLayout.POSITION_SCALE")),
            pairs.put(place["y"][:, c], k("ObsLayout.POSITION_SCALE")),
            pairs.put(place["vx"][:, c], vel),
            pairs.put(place["vy"][:, c], vel),
            pairs.put(place["row"][:, c], k("ObsLayout.SPELL_ROWS")),
            pairs.put(place["tier"][:, c], k("ObsLayout.SPELL_PLACES")),
        ])
    num, den = pairs.lay(per, (o.world.capacity,))                               # [capacity, per character]
    # The objectives (SagaEnv.statePairs), ungated and absolute: each flag's state and place, each
    # capture place, each team's points then the limit, Monster Attack's counts, each zeros where its
    # mode is not the round's; then the shops, in every mode
    rest = critic_flags(o, od, st) + critic_captures(o, od, st)
    places, scale = k("ObsLayout.SCORE_PLACES"), k("ObsLayout.SCORE_SCALE")
    if o.world.scenario["modeName"] == "dm":
        rest += [pairs.zero() for _ in range(places + 1)]
    else:
        rest += [pairs.put(step.score_of(o.world, st, t), scale) for t in range(1, places + 1)]
        rest.append(pairs.put(od["world"]["scenario"]["scoreLimit"], scale))
    rest += ma_counts(o, od, st)
    rest.append(critic_shops(o, od))
    rest.append(pairs.put(st["tick"], od["world"]["scenario"]["episodeTicks"]))
    rest.append(pairs.put(st["tick"], k("SagaEnv.STATE_TICKS")))
    rest_num, rest_den = pairs.lay(rest, ())
    return (jnp.concatenate([num[:chars].reshape(-1), rest_num]),
            jnp.concatenate([den[:chars].reshape(-1), rest_den]))


def critic_flags(o, od, st):
    """Each team's flag for the critic (SagaEnv.statePairs): its state, then its place, absolute;
    zeros for a flag not in the round, and in every other mode."""
    k = o
    places = k("ObsLayout.FLAG_PLACES")
    if o.world.scenario["modeName"] != "ctf":
        return [pairs.zero() for _ in range(places * k("ObsLayout.STATE_FLAG_FIELDS"))]
    x, y, live = objectives.place(o.world, od["world"], st)
    out = []
    for t in range(1, places + 1):
        out += [pairs.flag(live[t] & (st["flagState"][t] == state)) for state in range(4)]
        out += pairs.gated(live[t], [pairs.put(x[t], k("ObsLayout.POSITION_SCALE")),
                                     pairs.put(y[t], k("ObsLayout.POSITION_SCALE"))])
    return out


def critic_point(k, x, y):
    """A point the map has, for the critic (SagaEnv.mapPoint): known, x, y."""
    return [pairs.flag(jnp.ones(x.shape, bool)), pairs.put(x, k("ObsLayout.POSITION_SCALE")), pairs.put(y, k("ObsLayout.POSITION_SCALE"))]


def critic_shops(o, od):
    """Each shop for the critic (SagaEnv.statePairs), absolute, in every mode: known, x, y; zeros for
    a place the map lacks. One pair [numbers]."""
    places = o("ObsLayout.SHOP_PLACES")
    if "shop" not in o.world.points:
        return pairs.zero((places * o("ObsLayout.STATE_SHOP_FIELDS"),))
    point = maps.shop_points(o.world, od["world"], places)
    return pairs.beside(pairs.gated(point["present"] != 0, critic_point(o, point["x"], point["y"])))


def critic_captures(o, od, st):
    """Each capture place for the critic (SagaEnv.statePairs), absolute: known, x, y, the holder's and
    the counting team's numbers, the count; zeros for a place the map lacks, and in every other mode."""
    k = o
    places = k("ObsLayout.CAPTURE_PLACES")
    if o.world.scenario["modeName"] != "dom":
        return [pairs.zero() for _ in range(places * k("ObsLayout.STATE_CAPTURE_FIELDS"))]
    point = maps.capture_points(o.world, od["world"], st["capOwner"].shape[0])
    milli = o.world.settings["balance"]["CAPTURE_MILLIS"]
    out = []
    for c in range(places):
        out += pairs.gated(point["present"][c] != 0, [
            *critic_point(k, point["x"][c], point["y"][c]),
            pairs.whole(jnp.maximum(0, st["capOwner"][c].astype(I32))),
            pairs.whole(jnp.maximum(0, st["capTeam"][c].astype(I32))),
            pairs.put(st["capProgress"][c], milli),
        ])
    return out


def floats(num, den):
    """The floats a learner reads: each numerator over its denominator, both made floats, divided once."""
    return jmath.fdiv(num, den)


# ---- The action mask ----
#
# Its moves are judged on the state after phases 0 and 1 of the next step (step.before_actions, the
# door the step passes too), where they meet the world: a cooldown or a lock that runs out this tick,
# a character that respawns, is free to act. Its orders (a slot, a cast, the economy) are judged on
# the state as it stands.

def actions(k, targets):
    """The action space's size for an agent with `targets` others: the combat actions, then the
    economy's blocks (learn, place, clear, spend, buy, use an item)."""
    return step.economy_first(k, targets) + k("Actions.ECONOMY")


def mask(o, od, st, f, who):
    """The observers' masks, [observers, actions] as 0 or 1: the moves of the state after phase 1; the
    slots, the casts, the items, the purchases and progression's blocks of the state as it stands,
    which the order block meets. f is the state's facts (facts)."""
    advanced, _, _ = step.before_actions(o.world, od["world"], st, None, f.sees)
    out = mask_moves(o, advanced, who) | mask_slots(o, od, st, who)
    for part in _economy_parts(o, od, st, f, who):
        out = out | part()
    return out


def mask_economy(o, od, st, f, who):
    """The mask's blocks past the moves and the slots, of the state as it stands, [observers, actions] in
    the primitive layout: the casts and the items (mask_orders), the purchases and progression's. The
    macro layout reads its economy's range of it (macro.base), so a block added to _economy_parts
    reaches both layouts."""
    parts = _economy_parts(o, od, st, f, who)
    out = parts[0]()
    for part in parts[1:]:
        out = out | part()
    return out


def _economy_parts(o, od, st, f, who):
    """The one list of the mask's blocks past the moves and the slots, in the order mask joins them:
    each a function, called where it is joined, so a program traces each block where it is used."""
    return (lambda: mask_orders(o, od, st, f, who), lambda: mask_buy(o, od, st, who), lambda: mask_progression(o, od, st, who))


def own_mask(o, progression):
    """Whether a trained policy of this progression chooses among another mask than the
    environment's, a static fact: its encoder opens progression's blocks by its file's flag, not the
    scenario's (NeuralPolicy.bind's ObsEncoder). The one statement of it: mask_as recomputes by it,
    and the comparisons judge a choice near another on the trace's mask only where it is false."""
    return (not progression) != (not o.world.scenario["progression"])


def mask_as(o, od, st, given, who, progression):
    """The mask `given` (mask's, of state st and these observers) as an encoder of its own progression reads it
    (own_mask). The blocks are recomputed where the two differ, a static choice; where they agree it
    is `given`."""
    if not own_mask(o, progression):
        return given
    # Progression's four blocks lie together, learning first, before the purchases (Actions.ECON_*)
    first = step.economy_first(o, described(o.world))
    blocks = jnp.zeros(given.shape[-1], bool).at[first + o("Actions.ECON_LEARN"):first + o("Actions.ECON_BUY")].set(True)
    return jnp.where(blocks, mask_progression(o, od, st, who, progression), given)


def mask_orders(o, od, st, f, who):
    """The casts and the items an observer present may order, [observers, actions] as 0 or 1.

    The selected slot's ability: one aimed at a character on each target the agent perceives
    where it is (its block's, the observation's rule, so an aim never probes what is unseen), else
    untargeted; each castable (gates.castable) with a pool row free. A bag slot's item where usable
    (gates.usable), a timed one with a pool row free."""
    k, w = o, o.world
    n, cap = len(who), w.capacity
    total = actions(k, described(o.world))
    me = index(who)
    present = st["present"][rows_of(who)] != 0
    selected = st["hotbar"][me, jnp.clip(st["selectedSlot"][rows_of(who)], 0, st["hotbar"].shape[1] - 1)]
    aimed = gates.needs_target(w, selected)
    free = pool.free_rows(w, st).any()
    ids = others(o, st, who)                                                     # [observers, described]
    t = jnp.clip(ids, 0, cap - 1)
    seen = (ids >= 0) & ((f.every[me[:, None], t] & k("ObsLayout.POSITION")) != 0)
    on_target = present[:, None] & aimed[:, None] & seen & free & gates.castable(w, od["world"], st, f.sees, me[:, None], selected[:, None], t)
    untargeted = present & ~aimed & free & gates.castable(w, od["world"], st, f.sees, me, selected, -1)
    bag = st["bag"][rows_of(who), :k("Actions.BAG_SLOTS")]
    items = present[:, None] & gates.usable(w, od["world"], st)[rows_of(who), :k("Actions.BAG_SLOTS")] & (~gates.timed(w, bag) | free)
    out = jnp.zeros((n, total), I32)
    out = out.at[:, k("Actions.USE_UNTARGETED")].set(untargeted.astype(I32))
    first = k("Actions.USE_ON_TARGET_FIRST")
    out = out.at[:, first:first + described(o.world)].set(on_target.astype(I32))
    item = step.economy_first(k, described(o.world)) + k("Actions.ECON_ITEM")
    return out.at[:, item:item + bag.shape[1]].set(items.astype(I32))


def to_world_action(o, st, me, a):
    """An agent's action as the world takes it: a cast on target k becomes the world's index of
    the k-th present other (its slot, less one past the agent's own), NOOP where block k is empty
    or past the world's targets; an economy action moves by the difference between the two
    layouts' target counts. The primitive layout; me the agent's slot, a its action."""
    k = o
    mine, theirs = described(o.world), step.action_targets(o.world)
    first = k("Actions.USE_ON_TARGET_FIRST")
    ids = others(o, st, everyone(o.world))[me]                                   # [described]; me may be data
    t = jnp.clip(a - first, 0, max(mine - 1, 0))
    slot = ids[t] if mine > 0 else jnp.int32(-1)
    index = jnp.where(slot < me, slot, slot - 1)
    target = jnp.where((slot >= 0) & (index < theirs), first + index, k("Actions.NOOP"))
    on_target = (a >= first) & (a < first + mine)
    return jnp.where(a < first, a, jnp.where(on_target, target, a - mine + theirs)).astype(I32)


def mask_moves(o, advanced, who):
    """The no-op always; moving and stopping for an observer present, alive, neither stunned nor
    thrown, of the state after phase 1. [observers, actions] as 0 or 1."""
    k = o
    total = actions(k, described(o.world))
    st = advanced
    free = (st["present"] != 0) & (st["alive"] != 0) & ~((st["lockTicks"] > 0) | (st["kbRemaining"] > 0))
    idx = jnp.arange(total)
    moves = (idx >= k("Actions.MOVE_FIRST")) & (idx <= k("Actions.STOP"))
    out = (idx == k("Actions.NOOP"))[None, :] | (moves[None, :] & free[rows_of(who), None])
    return out.astype(I32)


def mask_slots(o, od, st, who):
    """A slot may be selected where it holds an ability the game can execute, for an observer present.
    [observers, actions] as 0 or 1, the slot block alone."""
    k, n = o, len(who)
    total = actions(k, described(o.world))
    ab = core.table(o.world, "abilities")
    bar = st["hotbar"][rows_of(who)]                                                  # [observers, slots]
    rows = core.rows(o.world, "abilities")
    held = (bar >= 0) & (bar < rows)
    executable = held & (ab["present"][jnp.clip(bar, 0, rows - 1)] != 0) & (ab["supported"][jnp.clip(bar, 0, rows - 1)] != 0)
    executable = executable & (st["present"][rows_of(who)] != 0)[:, None]
    first = k("Actions.SLOT_FIRST")
    out = jnp.zeros((n, total), I32)
    return out.at[:, first:first + bar.shape[1]].set(executable.astype(I32))


def mask_buy(o, od, st, who):
    """The purchases an observer may order, [observers, actions] as 0 or 1, the buy block alone: each
    row of the item table (and the block's rows past it, which hold no item) where the purchase
    would not be refused (shop.refusal, World.canBuy's rule)."""
    k, n = o, len(who)
    w = o.world
    total = actions(k, described(o.world))
    slots = k("Actions.BUY_SLOTS")
    cap = st["present"].shape[0]
    ok = shop.refusal(w, od["world"], st, jnp.broadcast_to(jnp.arange(slots, dtype=I32), (cap, slots)))
    first = step.economy_first(k, described(o.world)) + k("Actions.ECON_BUY")
    out = jnp.zeros((n, total), I32)
    return out.at[:, first:first + slots].set((ok[rows_of(who)] == w("World.BUY_OK")).astype(I32))


def mask_progression(o, od, st, who, progression=None):
    """The economy's blocks of learning, placing, clearing and spending, [observers, actions] as 0 or 1
    (ObsEncoder.economy): a row's learn where its next may be learned now (gates.can_learn, the
    order's own rule), a row's place where one of it is learned, a slot's clear where it holds an
    ability, and every spend where a skill point is held. Closed where the scenario has no
    progression, a static choice, as the game's encoder closes them; progression, where given, is an
    encoder's own flag in its place (mask_as)."""
    k, n = o, len(who)
    w = o.world
    total = actions(k, described(o.world))
    if not (w.scenario["progression"] if progression is None else progression):
        return jnp.zeros((n, total), I32)
    first = step.economy_first(k, described(o.world))
    rows, stats = k("Actions.LEARN_ROWS"), k("Actions.STATS")
    slots = st["hotbar"].shape[1]
    out = jnp.zeros((n, total), I32)
    for at, size, ok in ((k("Actions.ECON_LEARN"), rows, gates.can_learn(w, st)[rows_of(who)]),
                         (k("Actions.ECON_PLACE"), rows, gates.deepest_learned(w, st)[rows_of(who)] >= 0),
                         (k("Actions.ECON_CLEAR"), slots, st["hotbar"][rows_of(who)] >= 0),
                         (k("Actions.ECON_SPEND"), stats, jnp.broadcast_to((st["skillPoints"][rows_of(who)] > 0)[:, None], (n, stats)))):
        out = out.at[:, first + at:first + at + size].set(ok.astype(I32))
    return out
