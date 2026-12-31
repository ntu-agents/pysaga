"""The bot that plays the whole game: it learns the abilities of its build, spends its points, casts
what is worth most, heals, buys and uses healing items, and goes to the enemies it is shown. A build is data
(the export's Builds, by its name), so every build is this one part.

One decision, the first that applies: the cast worth most, where it can be cast when the order lands;
an item used or bought; an ability learned or a point spent; the slot of the next cast selected while
the present one cools down; and else one step. Of two stances the one a character fights in is its
build's: away from the nearest enemy while a shot cools down and in again as it comes back, or
closing in to strike, however many the enemies are.

A pull is cast at a target that has kept its distance a while (keeps), and one that comes by itself
is waited for: a cast between two strikes costs one. A run is cast toward an enemy far off. A throw is
worth its own damage and what the first walls it meets add (view.Own.crash).

It states no rule of the game. What may be learned, bought or used and what a hit takes off are the
core's answers about its own slot (view.Own), whom a cast reaches is goals.casts_from, and whom it
is told of, a player's screen and the marks on the mini map, is its view's (view.observed). With
nobody to go to it goes home and rests there (goals.rest). Its numbers are the export's (FullBot). As every part of bots.py
it computes each way it may go and chooses by jnp.where, and draws nothing.

play:BUILD is full:BUILD that goes for its mode's points and flags (goal), casting all the while; it
fights only an enemy that is upon it, and none while it carries a flag. In the other modes the two are
one, and nothing of a goal is compiled.

A protected enemy, one just returned whom nobody's attack reaches (View.guarded), is no target and
counts for nothing in what a cast is worth. Its own first attack would still land, so the bot keeps
out of its way while there is nobody else to fight, and where one that shoots has it nearer than its
target (shuns).

An order it has given is not shown by the state until it lands: its tick and the slot it selects are
words of its record, and until then it gives no other, but the cast that slot was selected for.
"""
from typing import NamedTuple

import jax.numpy as jnp

from . import core, gates, goals, jmath, maps, pool, step, view, walk

I32 = jnp.int32
_FAR = jnp.iinfo(jnp.int32).max
#: At rest it is nobody's bodyguard: no master crowds it
NOBODY = -1

#: Its record's words: the tick of its last order (-1 none), the slot that order selected (-1 it was
#: another), its target a decision ago (-1 none) and where that one stood, since when it has kept its
#: distance (-1 it has not), until when its run runs, which the state does not say of a cast that
#: stacks, and the point it walks to (-1 none); then its rest's.
WORDS = ("full.landsAt", "full.selected", "full.at", "full.stoodX", "full.stoodY", "full.kept", "full.runsTo",
         "full.walksTo") + goals.WORDS["rest"]
_LANDS, _SELECTED, _AT, _STOOD_X, _STOOD_Y, _KEPT, _RUNS_TO, _WALKS_TO = (
    goals.word(WORDS, "full." + n) for n in ("landsAt", "selected", "at", "stoodX", "stoodY", "kept", "runsTo", "walksTo"))
_REST = goals.word(WORDS, goals.WORDS["rest"][0])

#: The ways its decision goes, in the order act tells them.
BRANCHES = ("dead", "dead grows", "cast", "cast's slot", "item used", "item bought", "learn", "spend", "slot ahead",
            "kept from a protected",
            "to a shop", "walk into reach", "hold", "away", "shut in", "close in",
            "to a point", "carry home", "own flag lying", "take", "own flag carried off", "at its goal") + goals.RESTS


class _Kinds(NamedTuple):
    """What abilities are to the bot."""
    hurt: jnp.ndarray           # a shot's damage ops, together
    heal: jnp.ndarray           # the whole points it restores one character, over all its turns
    spares: jnp.ndarray         # what it spares its holder as a buff, in hundredths
    busy: jnp.ndarray           # ms it keeps its caster from attacking


def _pulses(w, t):
    """How many times an area pulses: with its delay and then an interval apart, at least once."""
    return jnp.maximum(1, jmath.ceil_div(t["durationMs"], pool.step_interval(w, t)))


def hits_from(w, ability, ms):
    """How many hits an area lands on one who is within it from ms after its cast on:
    ability [slots], ms [slots, any]. One that comes between two pulses is hit as it comes and at every
    pulse after that, and none is after the last; an area that hits each target once lands one or none."""
    _, t = gates.ability_row(w, ability)
    interval, pulses = pool.step_interval(w, t)[:, None], _pulses(w, t)[:, None]
    late = jnp.maximum(0, ms - t["delayMs"][:, None])
    hits = jnp.where(late > (pulses - 1) * interval, 0, pulses - jmath.div(late, interval))
    return jnp.where(t["multi"][:, None] != 0, hits, jnp.minimum(hits, 1))


def _kinds(w, ability):
    """_Kinds of the abilities numbered, each a present row of the table (a caller asks of no other)."""
    _, t = gates.ability_row(w, ability)
    n = jnp.clip(ability, 0, core.rows(w, "abilities") - 1)
    ops = {c: v[n] for c, v in core.table(w, "ability_ops").items()}
    kind, amount = ops["opKind"], ops["opA100"]                                   # [..., most]
    there = jnp.arange(kind.shape[-1]) < ops["count"][..., None]
    of = lambda name: there & (kind == w("AbilityOps." + name))
    # An area that stands holds its caster as long as it lasts
    area = jnp.where(t["fix"] != 0, t["lasts"], 0)
    turns = jnp.where(t["multi"] != 0, _pulses(w, t), 1)
    return _Kinds(
        hurt=jnp.where(of("DAMAGE"), amount, 0).sum(-1),
        heal=jnp.where(of("HEAL"), jmath.div(amount, jmath.HUNDRED), 0).sum(-1) * turns,
        spares=t["rFactor100"] + t["hFactor100"],
        busy=jnp.maximum(jnp.maximum(t["disableMs"], t["lockTimeMs"]), area))


def _first(ok):
    """The first index `ok` holds, and whether it holds one."""
    k = jnp.argmax(ok)
    return k.astype(I32), ok[k]


def _most(v, ok):
    """The first index of the greatest v among those `ok` holds, and whether there is one."""
    k = jnp.argmax(jnp.where(ok, v, jnp.iinfo(I32).min))
    return k.astype(I32), ok[k]


# --- growth and items -------------------------------------------------------------------------------

def grow(w, v, self, build):
    """The build's next step learned, or a skill point spent on what that step still lacks, else on the
    build's stats in turns: (the economy's action from its first, -1 for nothing to do; whether it is
    a learn). How far the build has come is read off the rows learned."""
    o, type_ = v.own, v.type[self]
    # A class's steps, each the row and how deep it takes it; a shorter class's padded by steps of depth 0, never open
    most = max(len(r) for r in build["rows"])
    rows = [list(r) + [0] * (most - len(r)) for r in build["rows"]]
    deep = [[r[:k + 1].count(row) for k, row in enumerate(r)] + [0] * (most - len(r)) for r in build["rows"]]
    row_of, depth_of = jnp.asarray(rows, I32)[type_], jnp.asarray(deep, I32)[type_]
    k, open_ = _first(depth_of > o.row_depth[row_of])
    row = row_of[k]
    learns = open_ & o.can_learn[row]
    known, next_ = gates.ability_row(w, jnp.where(open_, o.next_in_row[row], -1))

    longest = max(len(s) for s in build["stats"])
    turns = jnp.asarray([list(s) + [0] * (longest - len(s)) for s in build["stats"]], I32)[type_]
    count = jnp.asarray([len(s) for s in build["stats"]], I32)[type_]
    b = w.settings["balance"]
    spent = b["INITIAL_SK_POINTS"] + (o.level - b["INITIAL_LEVEL"]) * b["SK_POINTS_PER_LEVEL"] - v.skill_points[self]
    stat = jnp.where(known & (o.strength < next_["minStrength"]), w("Builds.POWER"),
                     jnp.where(known & (o.intelligence < next_["minIntelligence"]), w("Builds.FOCUS"),
                               turns[jmath.floor_mod(spent, count)]))
    spends = v.skill_points[self] > 0
    return jnp.where(learns, w("Actions.ECON_LEARN") + row, jnp.where(spends, w("Actions.ECON_SPEND") + stat, -1)).astype(I32), learns


def _heals(w):
    """Which rows of the item table restore health."""
    items = core.table(w, "items")
    return (items["present"] != 0) & (items["kind"] == w("items.kind.HEAL"))


def _flasks(w, v):
    """Which places of its bag hold a healing item, and each place's row held into the table."""
    bag, rows = v.own.bag, core.rows(w, "items")
    n = jnp.clip(bag, 0, rows - 1)
    return (bag >= 0) & (bag < rows) & _heals(w)[n], n


def item(w, v, self):
    """A healing item used none of which would be lost, or the best to be had where it stands bought:
    (the economy's action from its first, -1 for neither; whether it is a use)."""
    items = core.table(w, "items")
    held, n = _flasks(w, v)
    lacks = v.max_health[self] - v.health[self]
    s, uses = _first(held & (items["value"][n] <= lacks) & v.own.usable)
    rows = min(core.rows(w, "items"), w("Actions.BUY_SLOTS"))
    k, sold = _most(items["value"][:rows], _heals(w)[:rows] & v.own.may_buy[:rows])
    buys = (held.sum() < w("FullBot.FLASKS")) & sold
    return jnp.where(uses, w("Actions.ECON_ITEM") + s, jnp.where(buys, w("Actions.ECON_BUY") + k, -1)).astype(I32), uses


def shop(w, d, v, self):
    """The nearest shop within SHOPFAR whose best healing item it can pay and has room for: whether
    there is one, and where (x, y)."""
    if not w.sells:
        return jnp.zeros((), bool), jnp.int32(0), jnp.int32(0)
    items, p = core.table(w, "items"), maps.points(w, d, "shop")
    stocked = (maps.stock(w, d) != 0) & _heals(w)[None, :]                          # [shops, item rows]
    best = jnp.argmax(jnp.where(stocked, items["value"][None, :], jnp.iinfo(I32).min), axis=1)
    pays = stocked.any(axis=1) & (items["cost"][best] <= v.own.coins)
    far = jmath.distance(v.x[self], v.y[self], p["x"], p["y"])
    ok = (p["present"] != 0) & pays & (far < w("FullBot.SHOPFAR")) & (_flasks(w, v)[0].sum() < w("FullBot.FLASKS"))
    k = jnp.argmin(jnp.where(ok, far, _FAR))
    return ok[k], p["x"][k], p["y"][k]


# --- casts ------------------------------------------------------------------------------------------

class _Now(NamedTuple):
    """What one decision found."""
    target: jnp.ndarray         # the nearest enemy it may hit whose place it is told and a walk reaches, or -1
    shunned: jnp.ndarray        # the nearest protected one a walk reaches, or -1
    far: jnp.ndarray            # bool: whether it keeps its distance
    main: jnp.ndarray           # the ability it fights with
    place: jnp.ndarray          # that ability's place among view.Own.hit's
    since: jnp.ndarray          # the tick since when its target has kept its distance, or -1
    kept: jnp.ndarray           # bool: whether it has for long enough to be pulled


def _aimed(v, self):
    """At whom an attack is worth aiming: an enemy, and none of the protected."""
    return goals.prey(v, self) & ~v.guarded


def keeps(w, v, self, rec, target):
    """Since when its target has kept its distance (a tick, or -1), and whether for KEPTMS: it neither
    came nearer nor stood within NEAR in that time. Read off where the target stood a decision ago."""
    x, y, i = rec[_STOOD_X], rec[_STOOD_Y], jnp.maximum(target, 0)
    same = (target >= 0) & (target == rec[_AT])
    # Whole pixels below 2^14 (core.SIDE_MOST), so the products' sum stays below 2^29
    nearer = (v.x[i] - x) * (v.x[self] - v.x[i]) + (v.y[i] - y) * (v.y[self] - v.y[i])
    stood = (v.x[i] == x) & (v.y[i] == y)
    apart = same & jnp.where(stood, view.distance(v, self, i) > w("FullBot.NEAR"), nearer <= 0)
    since = jnp.where(apart, jnp.where(rec[_KEPT] < 0, v.tick, rec[_KEPT]), -1).astype(I32)
    return since, apart & (v.tick - since >= jmath.div(w("FullBot.KEPTMS"), w.settings["tickMillis"]))


def _now(w, d, v, self, rec, build):
    """_Now: its main attack is the shot on its bar that hurts most, where its build keeps its
    distance and it has one; else the strike there that adds most, or the plain one every character
    knows."""
    bar = v.hotbar[self]
    known, row = gates.ability_row(w, bar)
    hurt = _kinds(w, bar).hurt
    s, shoots = _most(hurt, known & (row["supported"] != 0) & (goals.attack_kind(w, bar) == w("Goals.TARGETED")) & (hurt > 0))
    far = shoots & jnp.asarray(build["far"], bool)[v.type[self]]
    plain = core.table(w, "abilities")["dmgAddFactor100"][0]
    k, better = _most(row["dmgAddFactor100"], known & (row["template"] == w("AbilityDef.TEMPLATE_WEAPON"))
                      & (row["dmgAddFactor100"] > plain))
    place = jnp.where(far, s, jnp.where(better, k, bar.shape[0])).astype(I32)
    leads = goals.leads(w, d, v, self)
    shunned = goals.nearest(v, self, goals.prey(v, self) & v.guarded & leads)
    target = goals.nearest(v, self, _aimed(v, self) & leads)
    since, kept = keeps(w, v, self, rec, target)
    return _Now(target, shunned, far, jnp.where(far, bar[s], jnp.where(better, bar[k], 0)).astype(I32), place, since, kept)


def meets(w, v, self, i, ability):
    """Whether a shot of the ability at i would meet it if i goes on as it goes now: true of one that
    follows its target or does not fly. One that flies straight goes along the line to where i stood, so i
    must be within its box of that line once it has flown as far: half the box's smaller side. Asked of one
    within the row's reach (goals.in_shot), which bounds the flight and with it how far i is carried on."""
    _, t = gates.ability_row(w, ability)
    straight = (t["template"] == w("AbilityDef.TEMPLATE_UNIVERSAL")) & (t["trailing"] == 0)
    x, y = v.x[self], v.y[self]
    far = jnp.minimum(jmath.csqrt(jmath.dist2(v.x[i], v.y[i], x, y)), t["maxDistance"])
    ticks = jmath.div(far * jmath.div(jmath.HUNDRED * w("FullBot.SECOND"), w.settings["tickMillis"]), jnp.maximum(1, t["speedPxPerSec100"]))
    off = (v.x[i] - x) * (view.y_in(w, v, i, ticks) - y) - (v.y[i] - y) * (view.x_in(w, v, i, ticks) - x)
    return ~straight | (jnp.abs(off) <= far * jmath.div(jnp.minimum(t["invWidth"], t["invHeight"]), 2))


def _contact(w, v, self, now):
    """Milliseconds until its main attack could first land on its target, both walking at each other;
    no end where it has none."""
    reach = jnp.where(now.far, gates.ability_row(w, now.main)[1]["maxDistance"], w("Steering.MELEEREACH"))
    gap = jnp.maximum(0, view.distance(v, self, jnp.maximum(now.target, 0)) - reach)
    return jnp.where(now.target >= 0, jmath.div(gap * w("FullBot.SECOND"), w("FullBot.CLOSING")), _FAR)


def area_reach(w, ability):
    """How far off an area meets an enemy: its radius, and for one that runs along with its caster what
    that one walks while it lasts."""
    _, t = gates.ability_row(w, ability)
    walks = jmath.div(t["lasts"] * jmath.div(w("FullBot.CLOSING"), 2), w("FullBot.SECOND"))
    return jnp.maximum(0, t["radius"] - w("Goals.MARGIN")) + jnp.where(goals.runs_along(w, ability), walks, 0)


def _in_area(w, v, self, bar, kept):
    """How many hits each area of the bar lands on each character: [slots, characters]. A character
    outside an area that stands comes at a walk, unless the bot's target keeps its distance; an area that
    runs along burns whom it can be carried to while it lasts."""
    every, at = jnp.arange(v.present.shape[0], dtype=I32), goals.blow_lead(w)
    apart = jmath.csqrt(jmath.dist2(view.x_in(w, v, every, at), view.y_in(w, v, every, at), view.x_in(w, v, self, at), view.y_in(w, v, self, at)))
    gap = jnp.maximum(0, apart[None, :] - area_reach(w, bar)[:, None])
    hits = hits_from(w, bar, jmath.div(gap * w("FullBot.SECOND"), jmath.div(w("FullBot.CLOSING"), 2)))
    return jnp.where((gap > 0) & (goals.runs_along(w, bar)[:, None] | kept), 0, hits)


def cast(w, v, self, rec, now):
    """The cast worth most of everything on its bar: (whether one is worth casting, its slot, its
    action).

    One measure for all: the damage it does, or heals, or spares as a buff, times STRIKEMS, less what
    the main attack would have done in the time the cast keeps it from attacking, counted from when
    that attack could first land. A hit counts for no more than its target's full health, and where
    that is not told for no more than anybody's, which keeps every worth within an int, as the game's
    range test holds of it.
    """
    f = lambda name: w("FullBot." + name)
    C, j = v.present.shape[0], jnp.maximum(now.target, 0)
    seen, every = now.target >= 0, jnp.arange(C, dtype=I32)
    bar = v.hotbar[self]
    H = bar.shape[0]
    known, row = gates.ability_row(w, bar)
    kinds = _kinds(w, bar)
    ok = known & (row["supported"] != 0) & ~v.own.buff

    most = w.settings["balance"]["MAX_SKILL"]                 # where a health is not told, the most anybody has
    counted = lambda hit, health: jnp.minimum(hit, jnp.minimum(health, most))
    hit = counted(v.own.hit[now.place, j], v.max_health[j])
    disable = gates.ability_row(w, now.main)[1]["disableMs"]
    rate = jnp.where(seen, jnp.where(now.far, jmath.div(hit * f("STRIKEMS"), jnp.maximum(1, disable)), hit), 0)
    contact = _contact(w, v, self, now)
    # A target that keeps its distance meets no strike either way, so a cast holds none back there
    cost = jnp.where(now.kept & ~now.far, 0, rate) * jnp.maximum(0, kinds.busy - contact)     # [slots]

    # Whom each cast reaches, and what it does to each: [slots, characters]
    kind, helps = goals.attack_kind(w, bar), goals.help_kind(w, bar)
    strike, targeted, area, sweep, none = (w("Goals." + k) for k in ("STRIKE", "TARGETED", "AREA", "SWEEP", "NONE"))
    at = lambda k: goals.casts_from(w, v, self, every[None, :], bar[:, None], k[:, None])
    thrown = goals.in_shot(w, v, self, every[None, :], bar[:, None]) & meets(w, v, self, every[None, :], bar[:, None])
    foes = _aimed(v, self)[None, :] & jnp.where((kind == targeted)[:, None], thrown, at(kind))
    harm = counted(v.own.hit[:H] + v.own.crash, v.health[None, :])
    clear = (row["view"][:, None] == 0) | v.sees[self][None, :]
    one = jnp.where(foes, harm * f("STRIKEMS") - jnp.where(now.far, 0, cost)[:, None], 0)
    within = jnp.where((kind == area)[:, None], _aimed(v, self)[None, :], foes)
    does = jnp.where((kind == area)[:, None], counted(harm * _in_area(w, v, self, bar, now.kept), v.health[None, :]), harm)
    all_ = jnp.where(within & clear, does, 0).sum(1) * f("STRIKEMS") - cost
    # An area's worth is the pull's where it pulls, else the hits': the order the game's switch asks in
    # (FullBot.best), so the first asked is written last
    gap = view.distance(v, self, j)
    # A pull costs a strike and brings whoever comes by himself no sooner
    all_ = jnp.where(goals.pulls(w, bar), now.kept & ~now.far & (gap <= row["radius"]), all_)
    # Toward the enemy it goes to, on its screen or marked on the map alone: it is there sooner
    quick = (kind == none) & goals.quickens(w, bar)
    run = seen & (gap >= f("RUNFROM")) & (v.tick >= rec[_RUNS_TO])
    struck = jnp.where(~now.far & seen & goals.in_reach(w, v, self, now.target), 1 + v.own.hit[:H, j], 0)

    # A heal: what those it reaches lack, each at most what it restores, and only where half of it is used
    heal = kinds.heal
    friend = v.present & v.alive & ~view.hostile(v, self, every)
    lacks = jnp.minimum(heal[:, None], (v.max_health - v.health)[None, :])
    reached = at(helps)
    healed = jnp.where(friend & (every != self) & reached & (lacks * 2 >= heal[:, None]), lacks * f("STRIKEMS") - cost[:, None], 0)
    round_ = jnp.where(friend & ((every == self) | reached), lacks, 0).sum(1)
    healed_round = jnp.where(round_ * 2 >= heal, round_ * f("STRIKEMS") - cost, 0)
    heals = (kind == none) & ~quick & (helps != none) & (heal > 0)

    # A buff: what it spares of the main attack's rate over the fight it lasts for
    fights = jnp.minimum(f("FIGHTMS"), jnp.maximum(0, row["lasts"] - jnp.maximum(contact, row["disableMs"])))
    buff = rate * jmath.div(fights * kinds.spares, jmath.HUNDRED) - cost
    buffs = (kind == none) & (helps == none) & (row["template"] == w("AbilityDef.TEMPLATE_STDEFFECT")) & seen

    # The worth of each slot's cast at a character, and of one at nobody
    aimed = jnp.where((kind == targeted)[:, None], one, jnp.where((heals & (helps == targeted))[:, None], healed, 0))
    ahead = jnp.where(kind == strike, struck, jnp.where((kind == area) | (kind == sweep), all_,
                      jnp.where(quick, run, jnp.where(heals & (helps != targeted), healed_round, jnp.where(buffs, buff, 0)))))
    i = jnp.argmax(aimed, axis=1).astype(I32)
    best = aimed[jnp.arange(H), i]
    # A slot's cast is of one of the two, so the greater is its own; the first slot of equals, then the first character
    worth = jnp.where(ok, jnp.maximum(best, ahead), 0)
    s = jnp.argmax(worth).astype(I32)
    at_one = (kind == targeted) | (heals & (helps == targeted))
    action = jnp.where(at_one[s], w("Actions.USE_ON_TARGET_FIRST") + goals.target_index(self, i[s]), w("Actions.USE_UNTARGETED"))
    return worth[s] > 0, s, action.astype(I32)


# --- where it stands ----------------------------------------------------------------------------------

def _looks(w):
    """How far a step away is looked ahead, static: LOOK, and halved while it is LOOKLEAST or more."""
    out = [w("FullBot.LOOK")]
    for _ in range(out[0]):
        shorter = len(range(1, out[-1], 2))                          # the half, its fraction cut off
        out += [shorter] if shorter >= w("FullBot.LOOKLEAST") else []
        if shorter < w("FullBot.LOOKLEAST"):
            break
    return out


def away(w, d, v, self):
    """The step of the eight that leaves the nearest enemy it is told of farthest, over ground that fires
    nothing, looked LOOK ahead and halved down to LOOKLEAST where the way is shut; and whether every
    way is shut (a stop)."""
    x, y, foes = v.x[self], v.y[self], goals.prey(v, self)
    count, shift = w("Directions.COUNT"), w("SimConfig.FP_SHIFT")
    ux, uy = (jnp.asarray(w("Directions." + n)[:count], I32) for n in ("DX", "DY"))
    open_, room = jnp.zeros((count,), bool), jnp.zeros((count,), I32)
    for look in _looks(w):
        length = jnp.where((ux != 0) & (uy != 0), jmath.sra(look * w.settings["diagNum"], shift), look)
        nx, ny = x + ux * length, y + uy * length
        ok = walk.clear_safe(w, d, x, y, nx, ny, length=look)
        near = jnp.where(foes[None, :], jmath.dist2(v.x[None, :], v.y[None, :], nx[:, None], ny[:, None]), _FAR).min(1)
        room = jnp.where(open_, room, near)                       # the farthest look that is clear counts
        open_ = open_ | ok
    k, any_ = _most(room, open_)
    return jnp.where(any_, w("Actions.MOVE_FIRST") + k, w("Actions.STOP")).astype(I32), ~any_


def shuns(w, v, self, now):
    """Whether a protected enemy is close enough to be kept from: with nobody to fight, or nearer than
    the target of one that shoots."""
    i, dist = now.shunned, lambda k: view.distance(v, self, jnp.maximum(k, 0))
    return (i >= 0) & (dist(i) <= w("FullBot.SHUNS")) & ((now.target < 0) | (now.far & (dist(i) < dist(now.target))))


def stand_off(w, v, self, now, toward, leaves):
    """Away while its shot cools down, and in again so that it stands in reach as the shot comes back;
    where the one turns into the other it stands (HOLDS). The action and its branch; toward is the
    walk to its target, leaves the step away (away)."""
    f = lambda name: w("FullBot." + name)
    ms = v.own.free_in * w.settings["tickMillis"]
    want = goals.shot_reach(w, now.main) + jmath.div(ms * jmath.div(f("CLOSING"), 2), f("SECOND"))
    dist = view.distance(v, self, jnp.maximum(now.target, 0))
    into, holds = (ms == 0) | (dist > want), dist > want - f("HOLDS")
    step_, shut = leaves
    way = lambda name: BRANCHES.index(name)
    return (jnp.where(into, toward, jnp.where(holds, w("Actions.STOP"), step_)).astype(I32),
            jnp.where(into, way("walk into reach"), jnp.where(holds, way("hold"), jnp.where(shut, way("shut in"), way("away")))))


def goal(w, d, v, self, kept):
    """Where its mode wants a character that plays for it (goals.point_walked_to by the point it kept,
    goals.flag_wanted, and where that has nothing its own flag at whoever carries it off, where it is told
    where that is): the point's number, None in a mode without points, x, y, whether anywhere, and the
    branch of going there; None in a mode with neither points nor flags."""
    way = lambda name: BRANCHES.index(name)
    if w.scenario["modeName"] == "dom":
        return goals.point_walked_to(w, d, v, self, kept) + (way("to a point"),)
    if w.scenario["modeName"] == "ctf":
        x, y, there, (carrying, lying, _) = goals.flag_wanted(w, v, self)
        mine = jnp.clip(v.team[self], 0, v.flag_state.shape[0] - 1)
        off = ~there & (v.flag_state[mine] == w("World.FLAG_CARRIED")) & v.flag_known[mine]
        return (None, jnp.where(off, v.flag_x[mine], x), jnp.where(off, v.flag_y[mine], y), there | off,
                jnp.where(off, way("own flag carried off"), jnp.where(carrying, way("carry home"),
                          jnp.where(lying, way("own flag lying"), way("take")))))
    return None


# --- the decision -----------------------------------------------------------------------------------

def act(w, d, v, self, rec, name, master):
    """full:BUILD's or play:BUILD's decision (bots.py's parts): the action, the record after it, and its branch."""
    form, build = name.split(":")[0], w("Builds." + name.split(":")[1])
    first = step.economy_first(w, step.action_targets(w))
    stop, slot_first = w("Actions.STOP"), w("Actions.SLOT_FIRST")
    way = lambda text: BRANCHES.index(text)
    alive = v.alive[self]

    flying = (rec[_LANDS] >= 0) & (v.tick <= rec[_LANDS])
    chosen = rec[_SELECTED]
    slot = jnp.where(flying & (chosen >= 0), chosen, v.own.slot)
    may = ~flying | (chosen >= 0)

    now = _now(w, d, v, self, rec, build)
    j, fights = jnp.maximum(now.target, 0), now.target >= 0
    worth, s, use = cast(w, v, self, rec, now)
    grown, learns = grow(w, v, self, build)
    thing, uses = item(w, v, self)
    free = v.own.free_in <= 0

    # Where it walks to: its goal, unless an enemy is upon it and it carries nothing; a shop near by
    # while no enemy is on its screen; and home
    shops, shop_x, shop_y = shop(w, d, v, self)
    shops = shops & ~(v.in_view & goals.prey(v, self)).any()
    home_x, home_y = v.spawn_x[self], v.spawn_y[self]
    to_x, to_y = jnp.where(shops, shop_x, home_x), jnp.where(shops, shop_y, home_y)
    wants, aims = jnp.zeros((), bool), goal(w, d, v, self, rec[_WALKS_TO]) if form == "play" else None
    if aims is not None:
        point, goal_x, goal_y, there_is, goal_way = aims
        asks = ~fights | (v.carried[self] != 0) | (view.distance(v, self, j) > w("FullBot.ENGAGED"))
        wants = there_is & asks
        to_x, to_y = jnp.where(wants, goal_x, to_x), jnp.where(wants, goal_y, to_y)
    goes = goals.go(w, d, v, self, to_x, to_y)

    # The step, each written over those before it: its rest, its fight, a shop, a protected one, its goal
    leaves = away(w, d, v, self)
    stood, stood_way = stand_off(w, v, self, now, goals.toward(w, d, v, self, now.target), leaves)
    fought = jnp.where(now.far, stood, goals.close_in(w, d, v, self, now.target))
    fought_way = jnp.where(now.far, stood_way, way("close in"))
    kept = shuns(w, v, self, now)
    rests = ~wants & ~kept & ~shops & ~fights
    moved, rested, rest_way = goals.rest(w, d, v, self, home_x, home_y, NOBODY, jnp.zeros((), bool), rests, rec, _REST, goes)
    moved_way = way(goals.RESTS[0]) + rest_way
    moved, moved_way = jnp.where(fights, fought, moved), jnp.where(fights, fought_way, moved_way)
    moved, moved_way = jnp.where(shops, goes, moved), jnp.where(shops, way("to a shop"), moved_way)
    moved, moved_way = jnp.where(kept, leaves[0], moved), jnp.where(kept, way("kept from a protected"), moved_way)
    if aims is not None:
        at_goal = jmath.within(v.x[self], v.y[self], to_x, to_y, w("FullBot.ATGOAL"))
        moved = jnp.where(wants, jnp.where(at_goal, stop, goes), moved)
        moved_way = jnp.where(wants, jnp.where(at_goal, way("at its goal"), goal_way), moved_way)

    # What it does, the first that applies: (whether, the action, the slot it selects or -1, the branch)
    select, econ = slot_first + s, jnp.where(thing >= 0, thing, grown)
    econ_way = jnp.where(thing >= 0, jnp.where(uses, way("item used"), way("item bought")),
                         jnp.where(learns, way("learn"), way("spend")))
    ways = ((~alive & may & (grown >= 0), first + grown, -1, way("dead grows")),
            (~alive, w("Actions.NOOP"), None, way("dead")),
            (may & free & worth & (s == slot), use, -1, way("cast")),
            (may & free & worth, select, s, way("cast's slot")),
            (may & (econ >= 0), first + econ, -1, econ_way),
            (may & worth & (s != slot), select, s, way("slot ahead")))
    action, branch, steps_ = moved, moved_way, jnp.ones((), bool)
    ordered, selected = rec[_LANDS], rec[_SELECTED]
    for holds, a, selects, b in reversed(ways):
        action, branch, steps_ = jnp.where(holds, a, action), jnp.where(holds, b, branch), steps_ & ~holds
        ordered = jnp.where(holds, rec[_LANDS] if selects is None else v.tick, ordered)
        selected = jnp.where(holds, rec[_SELECTED] if selects is None else selects, selected)

    # Its rest's words are written by a step alone, and what it keeps of its target by any decision alive
    out = jnp.where(steps_, rested, rec).at[_LANDS].set(ordered).at[_SELECTED].set(selected)
    stood_x, stood_y = jnp.where(fights, v.x[j], -1), jnp.where(fights, v.y[j], -1)
    for word, value in ((_AT, now.target), (_STOOD_X, stood_x), (_STOOD_Y, stood_y), (_KEPT, now.since)):
        out = out.at[word].set(jnp.where(alive, value, rec[word]))
    # The point it walks to: asked by a step that asks its goal, and given up by a decision while it is dead
    if aims is not None and point is not None:
        out = out.at[_WALKS_TO].set(jnp.where(~alive | (steps_ & asks), point, rec[_WALKS_TO]))
    # A run it casts now, until when it runs
    casts, slot_ability = alive & may & free & worth & (s == slot), v.hotbar[self][s]
    lasts = jmath.div(gates.ability_row(w, slot_ability)[1]["lasts"], w.settings["tickMillis"])
    out = out.at[_RUNS_TO].set(jnp.where(casts & goals.quickens(w, slot_ability), v.tick + lasts, rec[_RUNS_TO]))
    return action.astype(I32), out, branch.astype(I32)
