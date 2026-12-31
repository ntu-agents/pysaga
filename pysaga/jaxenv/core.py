"""The world's state in JAX, and the export it is built from.

A world is one record: a dict from each field's name to an array, in the shapes reader.layout
gives (a field per character is (capacity,), a strided one (capacity, stride), and so on), every
array a 32-bit int but the seed's two words (32-bit unsigned) and the hit flags (bools). A record
is a pytree, so a batch of worlds is the same dict with a leading axis, made by jax.vmap.

The export is the one source of everything a world needs beyond its state: the scenario, the
settings, the tables, the map and the starts. It is refused when it was made by a game whose
rules this package was not built for (its versions), or when its scenario reaches a mode, an
ability's template, an effect, an action or a setting the package does not implement (its
reach). Nothing outside these lists is ever approximated.
"""
import hashlib
import json
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import jmath, maps, reader

#: The export's own format this package reads (Export.FORMAT, its history there): 2 since S2b, 3 carries
#: each shop's stock (map/shop_stock) and the buy's refusal codes (World.BUY_*), 4 the replay's record
#: ("replay") where the host gave one, 5 what a view tells of each question ("view") and what the full
#: bots are told ("bot_sight"), a channel's screen and minimap among its fields.
FORMAT = 5

#: The game's versions this package was built for: a file of any other is refused. The bots and
#: the macro action space are among them since the package plays them (Bots.VERSION,
#: MacroActions.VERSION); a file written before the export carried the latter lacks it and is
#: refused so. The rest of a file's versions
#: (generator, content, classes, commit) are recorded and refuse nothing. check_jaxenv holds each to
#: the game's constant in the tree's sources (its GAME_VERSIONS).
BUILT_FOR = {"dynamics": 12, "schema": 5, "actions": 1, "observation": 7, "bots": 6, "macroActions": 1}

#: What the package implements, by the groups of an export's reach and each group's kinds. Each
#: stage lengthens it. The world's group is what its steps compute, the environment's what the
#: decision around them does; roles are what a slot is played by besides a learner (a built-in
#: bot, a sampled or lenient policy, ...), each gating only that slot's action and memory.
#: The world's compositions are the test corpus's crafted ticks the package steps, named so a new
#: one is compared before it is claimed; no export's reach names one.
PORTED = {"world": {"modes": ("dm", "tdm", "dom", "ctf", "ma"), "templates": ("POINT", "RADIUS", "WEAPON", "LOADING", "EFFECT", "STDEFFECT", "DIRECT",
                                                             "UNIVERSAL"),
                    "effects": ("LOCK", "TARGET_OFFENSIVE", "HEAL", "STRENGTH", "INTELLIGENCE", "MAX_HEALTH",
                                "MAX_STRENGTH", "MAX_INTELLIGENCE", "DRIFT", "BOUNCE", "TELEPORT", "VISIBILITY",
                                "TARGET_DEFENSIVE", "DAMAGE", "EQP_CATEGORY", "EQP_CATEGORY_RESET",
                                "RETALIATE_DAMAGE", "RETALIATE_OFF", "RETALIATE_LOCK", "SPEED", "REFLECT",
                                "EQP_HIT", "EQP_HIT_RESET"),
                    "items": ("HEAL", "STRENGTH", "INTELLIGENCE", "MAX_HEALTH", "MAX_STRENGTH", "MAX_INTELLIGENCE",
                              "FULL_HEAL", "EXPERIENCE", "DEC_KILLS", "TIMED"),
                    "settings": ("progression", "progression_orders", "shop", "monsters", "deathmatch_players", "classes"),
                    "compositions": ("dec_kills_with_a_kill", "timed_item_death_before_end", "timed_item_end_hit", "learn_then_cast",
                                     "learn_lent_refused", "learn_no_free_slot", "learn_other_element",
                                     "learn_while_dead", "spend_at_share_end", "set_bounce_teleport", "set_purchase",
                                     "set_reset_onto_smaller", "set_sight_at_edge",
                                     "dom_contested", "dom_owner_alone", "dom_take", "dom_pay_on_take",
                                     "dom_count_changes_team", "ctf_two_flags_in_reach", "ctf_carrier_invisible",
                                     "ctf_carrier_killed", "ctf_return_beats_take", "ctf_score_own_away",
                                     "ctf_away_last_tick", "ctf_take_by_team_order", "dom_monster_on_point",
                                     "ctf_monster_hand", "npc_nearest_tie", "npc_unanswered_hitter",
                                     "npc_leash_walks_home", "npc_home_unreachable", "npc_stroll_heading",
                                     "npc_mega_corner_hit", "npc_area_past_chunk", "ma_lowest_free_slot", "ma_corpse_freed",
                                     "ma_overrun_latch", "ma_two_hunters_pick", "ma_nobody_alive",
                                     "ma_bite_on_cooldown_end", "ma_spawn_into_left_slot",
                                     "sweep_caster_thrown", "hit_in_a_hold", "hold_lets_go", "guard_refuses_a_cast",
                                     "guard_stands_in_a_sweep", "guard_after_a_return", "guard_ends_at_a_flag")},
          "environment": {"actions": ("primitive", "macro"), "settings": ("map_set",)},
          "roles": ("sampling_policy", "policy_rate", "lenient_policy", "policy_progression", "macro_policy", "scripted_bot"),
          # The built-in bots by name (Bots.byName's), each a part of bots.py: the reach names a bot's
          # slot scripted_bot alone, so env.split refuses a bot not named here, by its name
          "bots": ("melee", "hold", "chase", "flee", "kite", "kite:", "capture", "defend", "flag", "guard:", "attack:",
                   "skillup:", "full:", "play:")}


class Refused(ValueError):
    """An export or a state the package does not take, and why; missing names what of the
    export's reach the package does not step ([(where, name)]), empty for any other refusal."""

    def __init__(self, why, missing=()):
        ValueError.__init__(self, why)
        self.missing = tuple(missing)


class Reserved(Refused, reader.Reserved):
    """An export refused for a place its format reserves (PLACES_RESERVED): a Refused and a
    reader.Reserved both, so a listing of the corpus sets it apart as it does a reserved column."""


#: The places the format reserves for what the work raised it for and has not yet written, each by
#: its path in the export's header and what it is for: an export that holds one is refused by name
#: until the package reads it (the work that reads it takes its line out), never read as absent.
PLACES_RESERVED = {}


def check_versions(meta, where):
    """Refuses a file whose format or versions are not the package's, or that holds a place its
    format reserves and the package does not read yet (PLACES_RESERVED)."""
    if meta.get("format") != FORMAT:
        raise Refused("%s is of format %r; this package reads format %d" % (where, meta.get("format"), FORMAT))
    for path, what in PLACES_RESERVED.items():
        node = meta
        for key in path:
            node = node.get(key) if isinstance(node, dict) else None
        if node is not None:
            raise Reserved("%s holds %s, reserved in format %d for %s, which this package does not read yet"
                          % (where, "/".join(path), FORMAT, what))
    versions = meta.get("versions") or {}
    differ = ["%s %r (built for %d)" % (k, versions.get(k), v) for k, v in BUILT_FOR.items() if versions.get(k) != v]
    if differ:
        raise Refused("%s was made by a game of other rules: %s" % (where, ", ".join(differ)))


def _named(ported, *path):
    """What `ported` names under path (a group, a kind), () where it names nothing: a list that
    holds every name (a test's) may be empty and still names all."""
    at = ported
    for key in path:
        at = at.get(key) if at is not None else None
    return () if at is None else at


def bot_form(name):
    """A built-in bot's name's form (the game's Bots.form): the name itself, or a name with an
    argument by its head ("kite:40:120" is "kite:"). ported's "bots" names forms; every check of a
    taken bot asks this."""
    colon = name.find(":")
    return name if colon < 0 else name[:colon + 1]


def bot_forms(name):
    """Every form a built-in bot's name plays, outermost first: its own, and for skillup:NAME the
    forms of the bot NAME too (Bots.made makes the inner bot by its name). What core.unported asks
    of a slot, so an inner bot the package does not take is refused with the outer, by name."""
    forms = [bot_form(name)]
    if forms[0] == "skillup:":
        forms += bot_forms(name[len("skillup:"):])
    return forms


def is_full_bot(form):
    """Whether a built-in bot of this form plays by a build, full:BUILD or play:BUILD (Bots.built): the
    bots that are told what a player's screen shows and no more."""
    return form in ("full:", "play:")


def bot_refusal(spec, agents, maps, names, constants):
    """Why a slot's built-in bot `spec` cannot play an export of `agents` slots on its maps (read_map's,
    named by names), or None: Bots.refusal, which the game's environment asked as the export was
    made, asked again of the file. guard:SLOT and attack:SLOT name one of the slots; capture and
    defend stand on a captureable point, so every map of the export must declare one; full:BUILD and play:BUILD name a
    build of the export's (constants, Builds beside the bot's own numbers, FullBot), which an export
    written before that bot lacks. The JAX side
    plays an exported set, never a map per episode, so every map is known here."""
    if spec is None or spec.startswith(("neural:", "sample:")):
        return None
    if spec.startswith("skillup:"):
        inner = spec[len("skillup:"):]
        if inner.startswith(("neural:", "sample:")):
            return "skillup: takes a built-in bot, not a trained policy ('%s')" % spec
        return bot_refusal(inner, agents, maps, names, constants)
    if spec.startswith(("guard:", "attack:")):
        number = spec[spec.index(":") + 1:]
        if not number.lstrip("-").isdigit():
            return "'%s' names no slot: %sSLOT takes a slot's number" % (spec, bot_form(spec))
        slot = int(number)
        if not 0 <= slot < agents:
            return "'%s' names slot %d, and this environment's slots are 0 to %d" % (spec, slot, agents - 1)
    if is_full_bot(bot_form(spec)):
        lacks = [owner for owner in ("Builds", "FullBot") if owner not in constants]
        if lacks:
            return "'%s' plays by the constants %s, which the export does not carry: write it again" % (spec, " and ".join(lacks))
        builds = [name for name, one in constants["Builds"].items() if isinstance(one, dict)]
        if spec[spec.index(":") + 1:] not in builds:
            return "'%s' names no build: %sBUILD takes %s" % (spec, bot_form(spec), ", ".join(builds))
    if spec in ("capture", "defend"):
        spawns = [m["points"].get("spawn") or {} for m in maps]
        # Bots.firstCapture: a present spawn point that is captureable, on each map
        held = [bool(np.any((np.asarray(sp.get("present", 0)) != 0) & (np.asarray(sp.get("captureable", 0)) != 0)))
                for sp in spawns]
        for has, name in zip(held, names):
            if not has:
                return "'%s' stands on a captureable point, and the map %s declares none" % (spec, name)
    return None


def unported(reach, ported=None, roles=None):
    """What a scenario reaches that the package does not implement: [(where, name)], in order.

    reach.world and reach.environment are {kind: [name]}; reach.roles is a list, a slot's roles
    each, named by the slot. A group or a kind the package does not know is refused whole. roles
    are the scenario's roles, a slot's each: the reach names a built-in bot's slot scripted_bot
    whatever the bot, so a bot the package does not take (ported's "bots") is named here, by the
    bot's name, its slot the where, taken where every form it plays is (bot_forms: skillup's inner
    bot's too).
    """
    ported = PORTED if ported is None else ported
    taken = ported.get("bots")
    taken = () if taken is None else taken   # a list that holds every name may be empty (a test's)
    out = [("slot %d" % i, str(r["policy"])) for i, r in enumerate(roles or ())
           if isinstance(r, dict) and "policy" in r and "sha256" not in r
           and any(f not in taken for f in bot_forms(str(r["policy"])))]
    for group, kinds in (reach or {}).items():
        have = ported.get(group)
        if have is None:
            out.append((group, "(the whole group)"))
        elif group == "roles":
            if not isinstance(kinds, list) or not all(isinstance(r, list) for r in kinds):
                out.append((group, "(not a list of each slot's roles)"))
                continue
            out += [("slot %d" % i, r) for i, roles in enumerate(kinds) for r in roles if r not in have]
        elif not isinstance(kinds, dict):
            out.append((group, "(not a group of kinds)"))
        else:
            for kind, names in kinds.items():
                known = have.get(kind)
                if known is None:
                    out.append(("%s %s" % (group, kind), "(the whole kind)"))
                else:
                    out += [("%s %s" % (group, kind), n) for n in names if n not in known]
    return out


def narrowed(jtype, value):
    """A value written to a field of this Java type, as the game's write keeps it."""
    if jtype == "byte":
        return jmath.to_byte(value)
    if jtype == "short":
        return jmath.to_short(value)
    if jtype == "int":
        return jnp.asarray(value, jnp.int32)
    if jtype == "word":
        return jnp.asarray(value, jnp.uint32)
    if jtype == "flag":
        return jnp.asarray(value, bool)
    raise Refused("no field is of type %s" % jtype)


#: The widest map side, in pixels. Java computes some products of two distances on the map in
#: long: line of sight's (a distance times a sample's number, a cell's far line times the steps),
#: a squared distance (dx^2 + dy^2), a view cone's (an edge of 2^14 times a distance). At 2^14 each
#: stays below 2^31 with room for an end past the edge; the format's largest map is 8192.
SIDE_MOST = 2 ** 14


def read_map(m, archive, where):
    """The map as the steps read it: its block grid, its block's shift, its terrain, its point
    lists, and its walking tables by name where the export holds them (map/walking: something walks).

    The grid is the block codes, rows first, read for the map's sides alone; the terrain is each of
    maps.TERRAIN's flags a block as the game answers it (the export's "terrain"), and an export
    naming other flags, or lacking an array, is refused, so no file of an older writer is read as if
    it held them. A point list is {column: array} by the list's own columns. A block that is no power
    of two, or a map wider than SIDE_MOST pixels, is refused.
    A set's map (the export's "maps") names its arrays' prefix, maps/<m>/; the one map's are
    map/grid and <kind>/<column>, as ever.
    """
    prefix = m.get("prefix") or ""
    block = int(m["block"])
    shift = block.bit_length() - 1
    if block < 1 or 2 ** shift != block:
        raise Refused("%s: a map block of %d pixels is no power of two" % (where, block))
    cols, rows = int(m["blockCols"]), int(m["blockRows"])
    if cols * block > SIDE_MOST or rows * block > SIDE_MOST:
        raise Refused("%s: a map of %d by %d pixels is past the %d a side whose products an int holds"
                      % (where, cols * block, rows * block, SIDE_MOST))
    grid = archive.array((prefix or "map/") + "grid")
    if grid.shape != (rows, cols):
        raise Refused("%s: map/grid holds %s, not the map's %d rows of %d" % (where, grid.shape, rows, cols))
    from . import maps
    named = m.get("terrain") or {}
    if sorted(named) != sorted(maps.TERRAIN):
        raise Refused("%s: the map's terrain names %s, not %s" % (where, sorted(named), list(maps.TERRAIN)))
    terrain = {}
    for name in maps.TERRAIN:
        terrain[name] = archive.array(named[name])
        if terrain[name].shape != (rows, cols):
            raise Refused("%s: the terrain's %s holds %s, not the map's %d rows of %d" % (where, name, terrain[name].shape, rows, cols))
    points = {}
    for name, table in (m.get("points") or {}).items():
        points[name] = {c: archive.array("%s%s/%s" % (prefix, name, c)) for c in table["columns"]}
        # A list's present rows come first, so padding keeps them a prefix: a reader indexes the first
        # n present rows by a number below n (objectives.spawner's homes)
        present = [int(v) != 0 for v in np.asarray(points[name].get("present", ())).tolist()]
        if present != sorted(present, reverse=True):
            raise Refused("%s: the map's %s points hold a row not present before a present one" % (where, name))
    shops = len(next(iter(points.get("shop", {}).values()), ()))
    stock_meta = m.get("shopStock") or {}
    if "array" not in stock_meta:
        raise Refused("%s: the export carries no shops' stock" % where)
    stock, item_rows = archive.array(stock_meta["array"]), int(stock_meta["rows"])
    if stock.shape != (shops, item_rows):
        raise Refused("%s: the shops' stock is not a flag for each of the %d shops and each item row"
                      % (where, shops))
    walking = {name: archive.array(array) for name, array in (m.get("walking") or {}).items()}
    # A walk's reach goes by the parts alone (walk.joined), so a block that walks and is in no part would
    # be reached by nobody, and nothing would say so
    part = walking.get("nav_part")
    if part is not None:
        if part.shape != (rows, cols):
            raise Refused("%s: the walking tables' parts hold %s, not the map's %d rows of %d" % (where, part.shape, rows, cols))
        wrong = int(((part >= 0) != (terrain["walk"] != 0)).sum())
        if wrong:
            raise Refused("%s: the walking tables' parts are not of the blocks that can be walked on, each and no other (%d blocks)" % (where, wrong))
    return {"grid": grid, "cols": cols, "rows": rows, "block": block, "shift": shift,
            "terrain": terrain, "points": points, "shop_stock": stock, "walking": walking}


class Record(NamedTuple):
    """A slot's memory record's layout: its words' names in the record's order and each word's first
    value, what a reset writes (Java's Memory.names and firsts)."""
    names: tuple
    first: tuple

    def offsets(self, declared, where):
        """The record read by the names the package declares for it, in the game's claim order: the
        offset of each, where the export's names are the declared ones word for word; refused at the
        first word that differs, by name, so a part the game made claim another word is never read
        at an old offset."""
        declared = tuple(declared)
        for k in range(max(len(declared), len(self.names))):
            have = self.names[k] if k < len(self.names) else None
            want = declared[k] if k < len(declared) else None
            if have != want:
                raise Refused("%s: word %d of the record is %s where the package declares %s"
                              % (where, k, "none" if have is None else repr(have), "none" if want is None else repr(want)))
        return {name: k for k, name in enumerate(declared)}


def read_walkers(walkers, agents, where):
    """Each walker's walking set as the game names it (the export's "walkers", Export.walkers): a
    list of {walker: monsters, layout or slot, slot: its index for a slot, walks: NONE, NAV or
    SAFE}. An export without it was written before the game said them, and is refused by name."""
    from . import maps
    if walkers is None:
        raise Refused("%s names no walker's walking set (\"walkers\"): it was written before the game said them; export it again" % where)
    ok = isinstance(walkers, list) and all(
        isinstance(w, dict) and w.get("walks") in maps.SETS
        and (w.get("walker") in ("monsters", "layout")
             or (w.get("walker") == "slot" and isinstance(w.get("slot"), int) and 0 <= w["slot"] < agents))
        for w in walkers)
    if not ok:
        raise Refused("%s: its walkers are not each a walker (monsters, layout or one of its %d slots) and a set of %s: %r"
                      % (where, agents, sorted(maps.SETS), walkers))
    return tuple(dict(w) for w in walkers)


def read_memory(layout, agents, where):
    """The memory record's layout (the export's "memory"): one entry a slot, a Record, or None for a
    slot that keeps none; None for an export that holds no such place. Reading it opens nothing: a
    slot whose bot or runner keeps a record is refused by its role (unported) until the work that
    plays it claims the role."""
    if layout is None:
        return None
    if not isinstance(layout, list) or len(layout) != agents:
        raise Refused("%s: its memory layout is not a list of its %d slots" % (where, agents))
    out = []
    for slot, entry in enumerate(layout):
        if entry is None:
            out.append(None)
            continue
        names = entry.get("names") if isinstance(entry, dict) else None
        first = entry.get("first") if isinstance(entry, dict) else None
        if (not isinstance(names, list) or not all(isinstance(n, str) for n in names) or len(set(names)) != len(names)
                or not isinstance(first, list) or len(first) != len(names)
                or not all(isinstance(v, int) and not isinstance(v, bool) and -2 ** 31 <= v < 2 ** 31 for v in first)):
            raise Refused("%s: slot %d's memory layout is not distinct word names, each with an int32 first value"
                          % (where, slot))
        out.append(Record(tuple(names), tuple(first)))
    return tuple(out)


def read_tables(tables, archive):
    """The content tables the export carries: {table: {column: array}}, a row a number."""
    return {name: {c: archive.array("%s/%s" % (name, c)) for c in t["columns"]}
            for name, t in tables.items() if isinstance(t, dict) and "columns" in t}


#: The scenario's values that set a shape or which code runs, so static; every other whole number of
#: the scenario (the round's, the episode's and the cutoff's ticks, the score limit, the lives, the
#: spawn separations) is data, d["scenario"] by the scenario's own names.
SCENARIO_STATIC = ("agents", "monsters", "mode", "modeName", "frameSkip", "spawnMode", "progression", "poolCapacity")


def push_falloff(tables, bounce):
    """The largest falloff of a push (an op of kind `bounce`) in the content tables, by its size: the
    steps of the push's root (jmath.scaled_root). Refused where one passes jmath.SCALED_ROOT_MOST,
    past which the root is not computed exactly in 32 bits, by name, when the export is split."""
    most = 0
    for table in ("ability_ops", "equipment_ops"):
        if table not in tables:
            raise Refused("the export carries no table %s, which a push's falloff is read from" % table)
        t = tables[table]
        for kinds, bs, count in zip(t["opKind"], t["opB"], t["count"]):
            most = max([most] + [abs(int(b)) for k, b in list(zip(kinds, bs))[:int(count)] if int(k) == bounce])
    if most > jmath.SCALED_ROOT_MOST:
        raise Refused("a push's falloff of %d: the package takes its root exactly for falloffs up to %d"
                      % (most, jmath.SCALED_ROOT_MOST))
    return most


def bound(w, name):
    """A bound of the game's loops by name (the export's "bounds", Bounds' list), from a static part
    or the bounds themselves: refused where the export has none, never a default, since a loop
    sized 0 would leave out what it bounds unsaid. The one door a bound is read by (check_jaxenv)."""
    bounds = w if isinstance(w, dict) else w.bounds
    if name not in bounds:
        raise Refused("the export carries no bound %s: it was written by a game of other rules" % name)
    return bounds[name]


#: The fewest of phase 6's hit pairs a turn of its loop (pool.merged) where a split names none
#: (Export.own_chunk, its one reader).
HIT_CHUNK_LEAST = 4

#: The first JAX whose persistent compilation cache serves this package's programs as it compiles
#: them. Before it, the CPU's executables read back from the cache can compute otherwise: the
#: program below gives 20 compiled and 0 served on JAX 0.5.3 and 0.6.0, and 20 both ways on 0.6.1,
#: 0.7.1, 0.8.3, 0.11.2 and 0.12.1 (the CPU, compiled in one process and served in a second). A
#: runtime that serves one program wrong is trusted with none, so below it the package refuses to
#: run with the cache set, whatever the program (refuse_untrusted_cache), where a static part is
#: made and where the environment's doors trace their programs; a program jitted from the package's
#: parts by hand passes neither, and the project's own tests of those run with no cache on such a JAX.
#:
#:     def f(n):
#:         body = lambda c: (c[0] + 1, c[1] + (jnp.arange(35)[None, :] == (c[0] * 4 + jnp.arange(4))[:, None]).sum())
#:         return jax.lax.while_loop(lambda c: c[0] < n, body, (jnp.int32(0), jnp.int32(0)))[1]
#:     jax.jit(f)(jnp.int32(5))
CACHE_SERVES_RIGHT_FROM = (0, 6, 1)


def jax_version():
    """This JAX's version as whole numbers, its leading numeric parts ("0.9.0.1" is (0, 9, 0, 1))."""
    parts = []
    for p in jax.__version__.split("."):
        if not p.isdigit():
            break
        parts.append(int(p))
    return tuple(parts)


def cache_trusted():
    """Whether this JAX's persistent compilation cache serves the package's programs as it compiles
    them (CACHE_SERVES_RIGHT_FROM): the one test of a version for the cache."""
    return jax_version() >= CACHE_SERVES_RIGHT_FROM


def cache_set():
    """The persistent compilation cache's folder where JAX will use one now, else None: every way
    of setting it (the variable, the configuration, the cache module's calls) lands in this one
    setting, read as it stands."""
    folder = jax.config.jax_compilation_cache_dir
    return folder if folder and jax.config.jax_enable_compilation_cache else None


def refuse_untrusted_cache():
    """Refuses to run with a persistent compilation cache set on a JAX that cache_trusted() does
    not trust. Asked where a static part is made (Export.split) and in the trace of every program
    of the environment's doors (env's start of a world), so a cache set after the split is refused
    before the first program is compiled or served."""
    if cache_set() and not cache_trusted():
        raise Refused("JAX %s serves some of this package's programs wrong from its persistent compilation cache "
                      "(%s): turn the cache off, or use JAX %s or later"
                      % (jax.__version__, cache_set(), ".".join(str(v) for v in CACHE_SERVES_RIGHT_FROM)))


def item_kinds(tables, names, stock, held):
    """The item kinds a world can hold, as (sold, bagged) sets of names: those a shop's stock sells
    and those a start's bag holds (held["bag"]), supported alone. Nothing else puts an item in a
    bag, so no other kind is ever used. The one reading of both: the reach's comparison
    (reach_faults) and the static choice of which item code runs (Export.split's item_kinds)."""
    items, kinds = tables.get("items"), names.get("items")
    stock = np.asarray(stock)
    rows = stock.shape[1] if stock.ndim == 2 else 0
    if not items or "kind" not in items or not kinds or not rows:
        return set(), set()
    ok = np.asarray(items.get("supported", np.ones(rows)), bool)[:rows]
    kind_of = lambda r: kinds[int(np.asarray(items["kind"])[r])]
    sold = {kind_of(r) for r in np.flatnonzero(stock.any(axis=0) & ok).tolist()}
    bagged = {kind_of(int(n)) for n in held.get("bag", ()) if 0 <= int(n) < rows and ok[int(n)]}
    return sold, bagged


def reach_faults(reach, tables, names, stock, held, listed=None):
    """Where an export's reach and the data the steps read disagree, as the reasons: the refusal
    (unported) asks the reach, while the steps compute from the stock, the bags, the bars and the
    weapons, so a start or a stock reaching what the reach does not name would pass it and be
    stepped. tables the content tables (the items' kind and supported columns, the abilities'
    template, the ops' kinds, where each has them), names the tables' names (the items' kind
    vocabulary under "items", the templates and op kinds under "template" and "opKind"), stock
    [shops, item rows], held {field: the values any start holds} of bag, hotbar and eqpItem, listed
    the abilities the export names its scenario can cast (Export.view_areas decides from them
    whether an area needs sight, so a bar's ability left out of them could be cast unseen).
    As Export.reach writes it:
      - a shop that sells an item puts "shop" in the world's settings, and the item kinds are those
        a shop sells and a start's bag holds, supported alone. A reach naming "shop" with no item
        sold is no fault: a shop that sells a weapon alone names it too, and the stock holds the
        items;
      - the templates and effects are those of the abilities on a start's bar (a row present) and
        of the weapons a start holds. Only that way is a fault: the reach names more where a shop
        sells a weapon or where it learns, and a reach that names more steps nothing unasked;
      - progression puts progression_orders in the world's settings too, its learners choosing them
        by the mask the scenario's progression opens, so the step, which computes the orders by
        progression_orders alone, never drops a learner's."""
    world = (reach or {}).get("world") or {}
    settings = world.get("settings") or ()
    items = tables.get("items")
    kinds = names.get("items")
    stock = np.asarray(stock)
    rows = stock.shape[1] if stock.ndim == 2 else 0
    ok = np.asarray(items.get("supported", np.ones(rows)), bool)[:rows] if items else np.ones(rows, bool)
    sold_rows = np.flatnonzero(stock.any(axis=0) & ok) if rows else np.zeros(0, int)
    out = []
    if "progression" in settings and "progression_orders" not in settings:
        out.append("the reach names the setting progression and not progression_orders, which its learners' orders are stepped by")
    if sold_rows.size and "shop" not in settings:
        out.append("a shop's stock sells items %s and the reach names no setting shop" % sold_rows.tolist())
    if items and "kind" in items and kinds:
        sold, bag = item_kinds(tables, names, stock, held)
        named = set(world.get("items") or ())
        if sold - named:
            out.append("a shop sells the item kinds %s, which the reach does not name" % sorted(sold - named))
        if named - sold - bag:
            out.append("the reach names the item kinds %s, which no shop sells and no start's bag holds" % sorted(named - sold - bag))
    def ops(table, which):
        t = tables.get(table) or {}
        if not {"opKind", "count"} <= set(t) or not names.get("opKind"):
            return set()
        kind, count = np.asarray(t["opKind"]), np.asarray(t["count"])
        return {names["opKind"][int(k)] for r in which for k in kind[r][:int(count[r])]}
    ab = tables.get("abilities") or {}
    present = np.asarray(ab.get("present", ()))
    cast = [int(n) for n in held.get("hotbar", ()) if 0 <= int(n) < present.size and present[int(n)] != 0]
    wielded = [int(n) for n in held.get("eqpItem", ()) if 0 <= int(n) < len((tables.get("equipment_ops") or {}).get("count", ()))]
    unlisted = sorted(set(cast) - {int(n) for n in (cast if listed is None else listed)})
    if unlisted:
        out.append("the abilities %s on a start's bar are not among those the export names" % unlisted)
    templates = ({names["template"][int(ab["template"][n])] for n in cast}
                 if "template" in ab and names.get("template") else set())
    effects = ops("ability_ops", cast) | ops("equipment_ops", wielded)
    for group, reached, of in (("templates", templates, "the abilities on a start's bar"),
                               ("effects", effects, "the abilities on a start's bar and the weapons it holds")):
        unnamed = reached - set(world.get(group) or ())
        if unnamed:
            out.append("the %s %s of %s, which the reach does not name" % (group, sorted(unnamed), of))
    return out


def sells(stock):
    """Whether a shop of a world sells anything, from its stock (map/shop_stock, a flag a shop and an
    item row), the facts the export's reach writes its setting "shop" from. Static, since it chooses
    which code runs: where none sells, every purchase is refused without a shop's reach worked out
    (shop.refusal), in the mask and in the order block alike."""
    return bool(np.asarray(stock).any())


#: Each optional part of a world: one a world's static part or data holds and another's lacks, so its
#: program is made with the part or without it. Each is named here once with its presence test, on
#: the host; a reader asks it through present, and every test that reads the package's worlds meets
#: each present and absent (tools/jax/corpus.py's Optional; notes/jax.md, *Optional parts*).
OPTIONAL = {
    # The safe walk's keys, written only where a walker walks safe and a map holds a pad (maps.pads)
    "safe tables": lambda w, d: maps.has(d, "safe_keys"),
    # A walker that walks safe on maps with no pad, whose walk is the monsters'
    "safe walk, no pads": lambda w, d: maps.has(d, "plain_part") and not maps.pads(d),
    # A counted point kind with no point on any map, which maps.kinds drops: the shops
    "shop points": lambda w, d: "shop" in w.points,
    # A field one mode alone writes (reader.BY_MODE): Monster Attack's overrun
    "overrun": lambda w, d: any(name in w.layout for name in reader.BY_MODE),
    # A set's pad for a table of maps.WALKING_ABSENT, where one map of the set lacks its own
    "absent table padded": lambda w, d: any(maps.padded_absent(w, d, name) for name in maps.WALKING_ABSENT),
}


def present(w, d, name):
    """Whether the world holds the optional part `name` (OPTIONAL), known statically."""
    return bool(OPTIONAL[name](w, d))


def met(w, d):
    """Each optional part, present or absent in this world: {name: bool}."""
    return {name: present(w, d, name) for name in OPTIONAL}


class Static:
    """What sets a compiled program, hashed and compared by its content.

    A value is static only if it sets a shape, a loop's length or which code runs, or is the
    build's own (a setting, a constant, the map block, a content table: the same in every export
    of one build); everything else is data, a pytree of arrays passed to the program as an
    argument. So exports that agree in
    their static parts share one compiled program, whatever their maps, kits and weights.

    A part's static holds the parts it builds on (an observation's holds the world's, .world);
    called with a name, "Owner.NAME", it gives the build's constant of that name. An array is
    refused here: an array is data.
    """

    def __init__(self, **fields):
        canon = {n: _canon(v, n) for n, v in fields.items()}
        object.__setattr__(self, "_fields", {n: _frozen(v) for n, v in fields.items()})
        object.__setattr__(self, "key", hashlib.sha256(json.dumps(canon, sort_keys=True).encode()).hexdigest())

    def __getattr__(self, name):
        try:
            return self.__dict__["_fields"][name]
        except KeyError:
            raise AttributeError("a static part holds no %s" % name) from None

    def __setattr__(self, name, value):
        raise AttributeError("a static part is never written")

    def __hash__(self):
        return hash(self.key)

    def __eq__(self, other):
        return isinstance(other, Static) and other.key == self.key

    def __call__(self, name):
        world = self if "constants" in self._fields else self._fields["world"]
        try:
            return world._fields["constants"][name]
        except KeyError:
            raise Refused("the export carries no constant %s" % name) from None


def _canon(v, where):
    """A static value as JSON: a part by its key; an array refused, for an array is data."""
    if isinstance(v, Static):
        return {"static": v.key}
    if isinstance(v, dict):
        return {str(k): _canon(x, where) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_canon(x, where) for x in v]
    if isinstance(v, (bool, int, str)) or v is None:
        return v
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    raise Refused("%s: a static value is a whole number, a text, a list or a part, never %s (an array or a weight is data)"
                  % (where, type(v).__name__))


def _frozen(v):
    """Lists made tuples, numbers made Python's, so a static part cannot change after it is made."""
    if isinstance(v, dict):
        return {k: _frozen(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return tuple(_frozen(x) for x in v)
    if isinstance(v, (np.integer, np.bool_)):
        return v.item()
    return v


def table(w, name):
    """A content table of the world's static part as arrays, {column: int32 [rows, ...]}: constants
    of the program, which the compiler folds."""
    return {c: jnp.asarray(v, jnp.int32) for c, v in w.tables[name].items()}


def rows(w, name):
    """A content table's rows."""
    return len(next(iter(w.tables[name].values())))


def start(w, d, entry, seed_low, seed_high):
    """The world's state at the start of an episode: the bank's entry and the world's seed.

    Entry 0's state with the fields that differ between entries taken from the entry, and the
    seed's two words written: every other field of a start is the same under any seed. w and d
    the world's static part and data (Export.split).
    """
    state = dict(d["start"])
    for name, values in d["bank"].items():
        state[name] = values[entry]
    state["seed_low"] = narrowed("word", seed_low)
    state["seed_high"] = narrowed("word", seed_high)
    return state


def read_monster_attack(meta, archive, path):
    """Monster Attack's spawner as the export writes it (Export.monsterAttack), or None where the
    world spawns nothing: the pool and its pressure, the kinds a draw picks from, the moments the
    spawner writes itself, and the spawned rows, {field: [kinds, 2] or [kinds, 2, stride]} a kind and
    Mega a row. Refused where the scenario spawns and the export carries none, or where the rows
    and the moments together are not every per-character field of the schema, so a field cannot be
    in neither (notes/jax-modes.md, *M2*)."""
    ma = meta.get("monster_attack")
    sc = meta["scenario"]
    if ma is None:
        if sc.get("modeName") == "ma" and sc.get("monsters", 0) > 0:
            raise Refused("%s: Monster Attack with monsters, and no spawner (monster_attack) written" % path)
        return None
    per = [r["name"] for r in meta["schema"] if r["kind"] in ("character", "strided")]
    rows = [str(n) for n in ma["rows"]]
    moments = tuple(str(n) for n in ma["moments"])
    from . import objectives
    if set(moments) != set(objectives.SPAWN_WRITES):
        raise Refused("%s: the export's spawn moments %s are not those the JAX spawner writes %s (objectives.SPAWN_WRITES)"
                      % (path, sorted(moments), sorted(objectives.SPAWN_WRITES)))
    if sorted(rows) != sorted(per) or not set(moments) <= set(rows):
        raise Refused("%s: the spawned rows name %s and the moments %s, where the schema's per-character fields are %s"
                      % (path, sorted(rows), list(moments), sorted(per)))
    kinds = len(ma["kinds"])
    out = {k: int(ma[k]) for k in ("first", "slots", "intervalMs", "intervalEndMs", "cap", "capEnd", "megaPercent")}
    out["kinds"] = kinds
    out["moments"] = moments
    out["rows"] = {}
    for name in rows:
        a = archive.array("npc_rows/" + name)
        if a.shape[:2] != (kinds, 2):
            raise Refused("%s: npc_rows/%s holds %s, not a row a kind and Mega (%d, 2)" % (path, name, a.shape, kinds))
        out["rows"][name] = np.asarray(a, np.int32).tolist()
    return out


def off_ground(m, x, y):
    """Whether each pixel (x, y), of any shape, lies where nothing walks on a map as read_map gives it:
    on a block that cannot be walked on, or past the map's edge."""
    walk, x, y = np.asarray(m["terrain"]["walk"]) != 0, np.asarray(x, np.int32), np.asarray(y, np.int32)
    bx, by = np.asarray(jmath.sra(x, m["shift"])), np.asarray(jmath.sra(y, m["shift"]))
    on = (bx >= 0) & (by >= 0) & (bx < m["cols"]) & (by < m["rows"])
    return ~(on & walk[np.clip(by, 0, m["rows"] - 1), np.clip(bx, 0, m["cols"] - 1)])


def ground_faults(maps, names, parts, starts, fixed_shift):
    """Where an export would place a character off the ground, a list, empty for none: a map's spawn
    points and monsters' homes, and every present character of the bank's starts, where it stands and
    where a death returns it, on the map its part of the bank plays (parts, (offset, count) a map).
    The game's rule is that no present character stands where nothing walks: its map's compiler holds
    every point to it and its moves keep it (notes/jax-bots.md, *A character stands on walkable
    ground*). The walk's reach is the game's answer under that rule alone (walk.joined), so an export
    that breaks it is refused and not answered."""
    faults = []
    for m, name, (offset, count) in zip(maps, names, parts):
        for kind in ("spawn", "monsters"):
            p = m["points"].get(kind) or {}
            if not p:
                continue
            for k in np.flatnonzero((np.asarray(p["present"]) != 0) & off_ground(m, p["x"], p["y"])):
                faults.append("map %s's %s point %d at (%d, %d) lies where nothing walks" % (name, kind, k, p["x"][k], p["y"][k]))
        for does, to, place in (("stands", "at", ("posX", "posY")), ("returns", "to", ("spawnX", "spawnY"))):
            x, y = (jmath.sra(starts[c][offset:offset + count], fixed_shift) for c in place)
            for entry, i in np.argwhere((starts["present"][offset:offset + count] != 0) & off_ground(m, x, y)):
                faults.append("start %d %s character %d %s (%d, %d) on map %s, where nothing walks" % (offset + entry, does, i, to, x[entry, i], y[entry, i], name))
    return faults


def read_policies(policies, archive):
    """The trained opponents the export carries: {sha256: (facts, {tensor: array})}.

    Each is what the game's reader made of the file: its tensors by the facts' list, and the
    normaliser's mean and spread where the facts say it is standardised. No file is parsed here.
    """
    out = {}
    for key, facts in policies.items():
        names = list(facts["tensors"]) + (["input_mean", "input_std"] if facts["normalised"] else [])
        out[key] = (facts, {n: archive.array("policy/%s/%s" % (key, n)) for n in names})
    return out


class Export:
    """An export read whole: its settings, scenario, schema, the record's layout, and its starts.

    `ported` is the reach the package implements; it is the package's own (PORTED) unless a
    test that steps nothing names another.
    """

    def __init__(self, path, ported=None):
        archive = reader.open_export(path)
        try:
            meta = archive.meta
            check_versions(meta, path)
            missing = unported(meta.get("reach"), ported, (meta.get("scenario") or {}).get("roles"))
            if missing:
                raise Refused("%s reaches what this package does not implement: %s" % (
                    path, ", ".join("%s %s" % gn for gn in missing)), missing)
            self.path = path
            self.meta = meta
            self.ported = PORTED if ported is None else ported
            self.versions = dict(meta.get("versions") or {})
            self.settings = meta["settings"]
            self.scenario = meta["scenario"]
            self.memory = read_memory(meta.get("memory"), int(self.scenario["agents"]), path)
            self.walkers = read_walkers(meta.get("walkers"), int(self.scenario["agents"]), path)
            self.schema = meta["schema"]
            self.capacity = int(self.settings["capacity"])
            self.pool = int(self.settings["poolCapacity"])
            self.layout = reader.layout(self.schema, self.capacity, self.pool)
            # A field one mode's step alone writes (reader.BY_MODE: Monster Attack's overrun) is left
            # out of the record of every other mode, so such a world compiles the program it did before
            for name, (modes, _) in reader.BY_MODE.items():
                if self.scenario.get("modeName") not in modes:
                    self.layout.pop(name, None)
            bank = meta["bank"]
            self.bank_size = int(bank["size"])
            # A start's entry is the seed modulo the bank's size, or a set's map and its part of the
            # bank by the seed (env.start_entry): a long divided by at most jmath.LONG_DIVISOR_MOST
            if not 1 <= self.bank_size <= jmath.LONG_DIVISOR_MOST:
                raise Refused("%s: a bank of %d starts, outside 1 to the %d a seed is divided by"
                              % (path, self.bank_size, jmath.LONG_DIVISOR_MOST))
            self.bank_finite = bool(bank["finite"])
            first = reader.state(self.schema, self.capacity, self.pool, archive, "start/", path)
            self.first = {k: jnp.asarray(v) for k, v in first.items() if k in self.layout}
            varying = [r for r in self.schema if r["name"] in set(bank["fields"])]
            if len(varying) != len(bank["fields"]):
                raise Refused("%s: the bank names a field the schema does not hold: %s" % (
                    path, sorted(set(bank["fields"]) - {r["name"] for r in self.schema})))
            entries = reader.state(varying, self.capacity, self.pool, archive, "bank/", path)
            for k, v in entries.items():
                if v.shape[:1] != (self.bank_size,):
                    raise Refused("%s: bank/%s holds %d entries, not the bank's %d" % (path, k, v.shape[0], self.bank_size))
            self.entries = {k: jnp.asarray(v) for k, v in entries.items()}
            self.placement = archive.array("bank/placement")
            if self.placement.shape != (self.bank_size,):
                raise Refused("%s: bank/placement holds %s, not the bank's %d" % (path, self.placement.shape, self.bank_size))
            # The map, or a set's maps in the set's order, and each map's part of the bank
            held = meta["maps"] if "maps" in meta else [meta["map"]]
            self.maps = [read_map(one, archive, path) for one in held]
            #: Each map's name, in the set's order, as the game names it (a host's map_info)
            self.map_names = [str(one["name"]) for one in held]
            for i, role in enumerate(self.scenario.get("roles") or ()):
                if isinstance(role, dict) and "policy" in role and "sha256" not in role:
                    why = bot_refusal(str(role["policy"]), int(self.scenario["agents"]), self.maps, self.map_names,
                                      meta.get("constants") or {})
                    if why is not None:
                        raise Refused("%s: slot %d's bot: %s" % (path, i, why))
            # The static part takes the block's shift from the first map (Export.split), so every
            # map of a set must hold the same; a map's terrain is the game's answers, no code to decode
            if not self.maps or len({one["block"] for one in self.maps}) != 1:
                raise Refused("%s: a set of maps of %s blocks: every map's block must be one size"
                              % (path, sorted({one["block"] for one in self.maps}) or "no"))
            self.bank_maps = None
            if "maps" in meta:
                parts = bank.get("maps") or []
                offsets = [int(p["offset"]) for p in parts]
                counts = [int(p["count"]) for p in parts]
                if len(parts) != len(self.maps) or any(n < 1 for n in counts) \
                        or offsets != [sum(counts[:k]) for k in range(len(counts))] or sum(counts) != self.bank_size:
                    raise Refused("%s: the bank's parts %s are not each of the %d maps' entries, in order, %d in all"
                                  % (path, list(zip(offsets, counts)), len(self.maps), self.bank_size))
                self.bank_maps = (offsets, counts)
            size = (self.bank_size, self.capacity)
            starts = {c: np.broadcast_to(np.asarray(entries.get(c, first[c]), np.int32), size)
                      for c in ("present", "posX", "posY", "spawnX", "spawnY")}
            faults = ground_faults(self.maps, self.map_names, list(zip(*self.bank_maps)) if self.bank_maps else [(0, self.bank_size)],
                                   starts, int(self.settings["fpShift"]))
            if faults:
                raise Refused("%s: %s%s" % (path, faults[0], "" if len(faults) == 1 else " (%d places so)" % len(faults)))
            stocks = [one["shop_stock"] for one in self.maps]
            self.constants = meta.get("constants") or {}
            self.tables = read_tables(meta.get("tables") or {}, archive)
            # A bag holds an item's number and the port reads the item's row by it: the rows must be the numbers
            numbers = [int(v) for v in self.tables.get("items", {}).get("number", ())]
            if numbers != list(range(len(numbers))):
                raise Refused("%s: the items' rows are not their numbers 0 to %d" % (path, len(numbers) - 1))
            for stock in stocks:
                if stock.shape[1] != len(numbers):
                    raise Refused("%s: the shops' stock names %d item rows, the item table holds %d"
                                  % (path, stock.shape[1], len(numbers)))
            stock = np.concatenate(stocks, axis=0)          # every map's shops: what the set sells
            held = {f: np.unique(np.concatenate([np.asarray(v[f]).ravel() for v in (first, entries) if f in v]
                                                or [np.zeros(0, np.int32)])) for f in ("bag", "hotbar", "eqpItem")}
            spec = meta.get("tables") or {}
            names = dict(spec.get("names") or {}, items=((spec.get("items") or {}).get("vocab") or {}).get("kind"))
            disagree = reach_faults(meta.get("reach"), self.tables, names, stock, held, meta.get("abilities"))
            sold, bagged = item_kinds(self.tables, names, stock, held)
            self.item_kinds = tuple(sorted(sold | bagged))
            if disagree:
                raise Refused("%s: its reach and the data the steps read disagree: %s" % (path, "; ".join(disagree)))
            self.policies = read_policies(meta.get("policies") or {}, archive)
            # Every view of the package is one whose orders take effect on the next step (view.of_world):
            # a world whose bots decide at a lag is another game to them, so it is refused
            lag = (self.constants.get("SagaEnv") or {}).get("VIEW_LAG", 0)
            if lag != 0:
                raise Refused("%s: its bots decide at a view lag of %d, and the package's views have none" % (path, lag))
            # A trained policy's choice with nothing available is index 0 (policy.choose's argmax of
            # nothing), the game's Actions.NOOP (NeuralPolicy.act starts from it): refused if they part
            noop = (self.constants.get("Actions") or {}).get("NOOP", 0)
            if self.policies and noop != 0:
                raise Refused("%s: Actions.NOOP is %d, where a trained policy's choice with no action available is "
                              "index 0 (policy.choose)" % (path, noop))
            self.monster_attack = read_monster_attack(meta, archive, path)
        finally:
            archive.close()

    def constant(self, owner, name):
        """A constant of the game's, by its class's simple name and its own: refused where the export has none."""
        try:
            return self.constants[owner][name]
        except KeyError:
            raise Refused("%s carries no constant %s.%s" % (self.path, owner, name)) from None

    def view_areas(self):
        """Whether an ability the scenario can cast (the export's list) is an area that needs sight:
        where none is, phase 6 asks no line of sight (pool.decide). Refused where the export names
        none, since then nothing says sight is not needed."""
        if "abilities" not in self.meta:
            raise Refused("%s names no abilities its scenario can cast" % self.path)
        ab = self.tables.get("abilities") or {}
        rows = len(ab.get("present", ()))
        radius = self.constant("AbilityDef", "TEMPLATE_RADIUS") if self.meta["abilities"] else None
        return any(0 <= n < rows and int(ab["present"][n]) != 0 and int(ab["view"][n]) != 0
                   and int(ab["template"][n]) == radius for n in self.meta["abilities"])

    def own_chunk(self):
        """Phase 6's hit pairs a turn of its loop (pool.merged) where a split names none: the
        smallest power of two not below the capacity, nor below HIT_CHUNK_LEAST (a duel's and a
        2v2's 4, a 5v5's 16). One turn then holds about what one area strike can hit, every
        character, so a fight's tick takes one turn or a few: a chunk far past a tick's hits reduces
        rows no hit fills on every turn, and one far below it adds turns (notes/jax-speed.md, *The
        default chunk by capacity*, measured on the workstation). Static, from the export alone; the
        split reads it, and in the package nothing else does (check_jaxenv's CHUNK_DOOR)."""
        return max(HIT_CHUNK_LEAST, 2 ** max(self.capacity - 1, 0).bit_length())

    def split(self, hit_chunk=None, own_records=None):
        """The world's (static, data): what sets its program, and its arrays.

        hit_chunk: phase 6's hits a chunk of its loop (pool.merged), own_chunk() where not given;
        "dense" makes every pair's records at once, the loop's other form, for tests and timing.
        own_records: "gathered" (where not given) reduces the rows' own records in the same loop,
        a chunk at a time; "dense" reduces them all at once, for timing.

        static: capacity, pool, agents, characters, the map's cols and rows (line of sight's walk),
        the map block's shift (NavGrid.BLOCK's), the record's layout, the
        content tables (read through table()), each point list's columns, the bounds by name, the
        bank's size, the settings, the item kinds a world can hold (item_kinds: which item code runs,
        none's where none is held), whether an area the scenario can cast needs sight (view_areas,
        from the abilities the export names), scenario (SCENARIO_STATIC's), and every constant by
        "Owner.NAME" (ObsLayout's from the layout).
        The build's own are static (the constants, the bounds, the block, the tables: the same
        in every export of one build), so the compiler folds them. data: map (maps.tables: the
        raw codes, the view and walk flags, the walking tables the walkers the package steps
        read (walked, maps.read_by), points {kind: {column}} as from the static points (maps.kinds:
        the shops' list of its own count and left out where there is none, every other kind's padded
        to the bound map_points with rows not present), the shops'
        stock [shops, item rows]; read through maps.py alone), scenario {name: int32} (its other whole numbers),
        start (entry 0's state), bank {field: [entries]} and placement. Every array is 32 bits.
        """
        from . import maps
        refuse_untrusted_cache()
        ms = self.maps
        constants = {"%s.%s" % (owner, name): v for owner, names in self.constants.items() for name, v in names.items()}
        for name, v in self.meta["layout"]["obsLayout"].items():
            constants["ObsLayout." + name] = v
        # The tables' names as constants, so a kind is read by its name, never by its code: the op
        # kinds (AbilityOps.NAME) and each table's named column (<table>.<column>.NAME)
        names = self.meta["tables"].get("names") or {}
        for k, name in enumerate(names.get("opKind") or []):
            constants["AbilityOps." + name] = k
        for table, spec in self.meta["tables"].items():
            for column, vocab in ((spec.get("vocab") or {}).items() if isinstance(spec, dict) else ()):
                for k, name in enumerate(vocab):
                    constants["%s.%s.%s" % (table, column, name)] = k
        constants["SimConfig.FP_SHIFT"] = self.settings["fpShift"]
        bounds = {b["name"]: b["value"] for b in self.meta.get("bounds") or []}
        most = bound(bounds, "map_points")
        for m in ms:
            for kind, cols in m["points"].items():
                n = next(iter(cols.values())).shape[0] if cols else 0
                if n > most:
                    raise Refused("%s: %d %s points, past the bound map_points (%d)" % (self.path, n, kind, most))
        points = maps.kinds(*ms)
        sc = self.scenario
        if sc.get("monsters", 0) > 0 and "npcs" not in self.tables:
            raise Refused("%s: a scenario with monsters, and no table of their kinds (npcs), which phase 0 decides by"
                          % self.path)
        view_areas = self.view_areas()
        push_falloff(self.tables, self.constant("AbilityOps", "BOUNCE"))
        scenario_data = {k: jnp.int32(v) for k, v in sc.items()
                         if k not in SCENARIO_STATIC and isinstance(v, int) and not isinstance(v, bool)}
        # A set of maps: the static maps (its count, set only for a set, so one map's static part is
        # as it was), the largest map's sides (line of sight's walk spans them), the sales of every map
        sets = {"maps": len(ms)} if len(ms) > 1 else {}
        # Monster Attack's spawner (read_monster_attack), set only where the world spawns, so another
        # world's static part is as it was; its rows are the build's own, as a table is
        if self.monster_attack is not None:
            sets["ma"] = self.monster_attack
        # Whether progression's orders can occur, the reach's world setting progression_orders, the
        # one fact the step computes them by: the export's (the learners' progression, a trained
        # opponent's, a bot that spends without the mask), since the game applies an order whatever
        # the scenario; set only there, so another world's static part is as it was
        if "progression_orders" in (((self.meta.get("reach") or {}).get("world") or {}).get("settings") or ()):
            sets["progression_orders"] = True
        static = Static(
            capacity=self.capacity, pool=self.pool, agents=int(self.scenario["agents"]),
            characters=int(self.scenario["agents"]) + int(self.scenario.get("monsters", 0)),
            cols=max(m["cols"] for m in ms), rows=max(m["rows"] for m in ms), shift=ms[0]["shift"],
            layout={n: [jtype, list(shape)] for n, (jtype, shape, _) in self.layout.items()},
            tables={t: {c: np.asarray(v, np.int32).tolist() for c, v in cols.items()} for t, cols in self.tables.items()},
            points=points, bounds=bounds, bank=self.bank_size, settings=self.settings, view_areas=view_areas,
            hit_chunk=None if hit_chunk == "dense" else int(hit_chunk or self.own_chunk()),
            own_gathered=own_records != "dense",
            sells=sells(np.concatenate([m["shop_stock"] for m in ms], axis=0)),
            item_kinds=self.item_kinds, view=self.meta["view"], scenario={k: sc[k] for k in SCENARIO_STATIC if k in sc}, constants=constants,
            **sets)
        walks = maps.read_by(self.walked())
        the_map = maps.tables(ms[0], most, walks) if len(ms) == 1 else maps.stacked(ms, most, walks)
        data = {
            "map": the_map,
            "scenario": scenario_data,
            "start": dict(self.first),
            "bank": dict(self.entries),
            "placement": jnp.asarray(self.placement, jnp.int32),
        }
        if self.bank_maps is not None:
            # Each map's offset and count in the bank, which a reset's two-level choice reads (env.start_of)
            data["bank_offset"] = jnp.asarray(self.bank_maps[0], jnp.int32)
            data["bank_count"] = jnp.asarray(self.bank_maps[1], jnp.int32)
        return static, data

    def walked(self):
        """The walking sets of the walkers this export's package steps, each the game's own (walkers):
        the monsters where the world's settings name them, the agents' layout where the environment's
        actions name it, a slot where its reach's roles are all claimed and, a built-in bot, its name
        is among the bots; as `ported` (the package's PORTED, or a test's) says. A walker the package
        does not step loads nothing, so an export the game wrote tables into for it compiles the
        program it was; the game says the set, so no part of the package states one."""
        p, roles = self.ported, self.scenario["roles"]
        reach_roles = ((self.meta.get("reach") or {}).get("roles")) or [[] for _ in roles]
        out = []
        for w in self.walkers:
            if w["walker"] == "monsters":
                stepped = "monsters" in _named(p, "world", "settings")
            elif w["walker"] == "layout":
                stepped = self.scenario["actionSpace"]["layout"] in _named(p, "environment", "actions")
            else:
                role = roles[w["slot"]]
                bot = isinstance(role, dict) and "policy" in role and "sha256" not in role
                stepped = (all(r in _named(p, "roles") for r in reach_roles[w["slot"]])
                           and (not bot or bot_form(str(role["policy"])) in _named(p, "bots")))
            if stepped:
                out.append(w["walks"])
        return tuple(out)

    def start(self, entry, seed_low, seed_high):
        """start() on this export's world, for a host that holds the export (a test). The world is
        split once, on the host, even where start is traced (jax.jit(e.start)): the split is the
        host's (the reach's boxes are built from its concrete arrays), and a world kept from inside
        a trace would hold its tracers."""
        if "_world" not in self.__dict__:
            with jax.ensure_compile_time_eval():
                self._world = self.split()
        return start(*self._world, entry, seed_low, seed_high)

    def write(self, state, name, value):
        """The state with one field written, narrowed to its Java type as the game's write is."""
        jtype, shape, _ = self.layout[name]
        out = dict(state)
        out[name] = narrowed(jtype, value)
        return out
