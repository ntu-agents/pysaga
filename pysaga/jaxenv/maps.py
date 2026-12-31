"""The map's tables, and the one reader of them.

A world's map is data under its key "map" (core.Export.split, made by tables): the terrain, each
block's flags as the game answers them and the export writes them (TERRAIN: walk, it can be walked
on; view, it can be seen through; trigger, a bounce or a teleport acts on whoever arrives), the point
lists by kind and the shops' stock. No block code is decoded here: the game is the one owner of what
a code means. Every read of them is this module's (check_jaxenv refuses a read of "map" anywhere
else), and so is the map's edge: a block beyond it cannot be walked on, seen through or trigger
anything, in both games.

A table is added by one maker registered with @table and one reader below; a point kind needs
neither, as every list the export holds is carried (points), and its reader is one function over
points. Every reader reaches a table through _at alone. A set of maps (core.Export.split, static
maps > 1) holds each table as every map's, padded to the set's largest with the table's pad (what
the map's edge answers: not walked on, not seen, no trigger, no point present, nothing stocked) and
stacked, map first (stacked); a world's view of the data names its map's index (on), and _at
gathers it with the cell in one indexing, table[m, y, x], never table[m] first, which makes a copy
of the map a world. With one map there is no index, and the program is the one map's.

The world's own map's sides are size's, and every test of a block on the map and every clamp onto it
are on_map's and held's, which read them; the set's largest sides (most, the static part's cols and
rows) are a table's shape and a loop's bound alone. check_jaxenv refuses a read of the static part's
cols or rows past this module and core.py, where the static part is made.
"""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

import numpy as np

from . import jmath

I32 = jnp.int32

#: Each table's maker by name, in the order made: make(m, most) from the export's map m (core.read_map)
#: and the bound map_points (which every point list but a shop's is padded to, COUNTED), on the host;
#: a maker whose part the map lacks gives None, and the table is left out.
MAKERS = {}

#: Each table's pad by name: what a cell or a row past a map's own size holds in a set of maps,
#: the answer the map's edge gives to every reader.
PADS = {}


def table(name, pad=0):
    """Registers a table's maker under its name, and the pad a set of maps fills past a map's own size."""
    def register(make):
        MAKERS[name] = make
        PADS[name] = pad
        return make
    return register


#: The terrain's flags, each a table of its own, as the export names them (Export's terrain, read by
#: core.read_map, which refuses an export with others): NavGrid's own answer at each block's middle,
#: which depends on the block alone (SimSafeRouteTest), never decoded again from a block's code
TERRAIN = ("walk", "view", "trigger")


def _terrain(name):
    def make(m, most):
        return jnp.asarray(np.asarray(m["terrain"][name]) != 0)
    make.__doc__ = "Whether each block %s, as the export wrote it." % {
        "walk": "can be walked on (the step's rule, and the terrain an agent perceives)",
        "view": "can be seen through", "trigger": "acts on whoever arrives (a bounce or a teleport)"}[name]
    return make


for _name in TERRAIN:
    table(_name)(_terrain(_name))


#: The point kinds whose list is of the map's own count, a kind with none left out of the static
#: points and of the data: the shops alone. Every other kind's list is padded to the bound map_points
#: with rows not present, and is there with no point present where the map has none, so maps with and
#: without flags, bounce tiles or teleports share one static part and compile one program. The reason
#: is the measured cost of a row (notes/jax-maps.md, *B narrowed to the shops*): a shop's row
#: multiplies work that costs, a line of sight a tick and in every mask (its live reach 3.7 times as
#: fast on the GPU at its own count), while no other kind's count moved a scenario's speed and each
#: count of its own compiled programs of its own (decision_test's 48 programs became 92).
COUNTED = ("shop",)


def _count(cols):
    return np.asarray(next(iter(cols.values()))).shape[0] if cols else 0


def kinds(*ms):
    """The point kinds of a world's static part, each with its column names: every kind an export's
    map lists, but a kind of COUNTED with no point on any map; for a set of maps, each kind any map
    holds with every column any map gives it, in the order first given."""
    out = {}
    for m in ms:
        for kind, cols in (m.get("points") or {}).items():
            if cols and (kind not in COUNTED or _count(cols)):
                out.setdefault(kind, [])
                out[kind] += [c for c in cols if c not in out[kind]]
    return out


@table("points")
def _points(m, most):
    """Every point list of kinds(m) as columns: a kind of COUNTED of the map's own count, any other
    padded to the bound `most` with rows not present."""
    if "points" not in m:
        return None
    rows = lambda kind, v: v if kind in COUNTED else np.pad(v, (0, most - v.shape[0]))
    return {kind: {c: jnp.asarray(rows(kind, np.asarray(m["points"][kind][c], np.int32))) for c in cols}
            for kind, cols in kinds(m).items()}


#: The point kinds that act on whoever steps onto their block, each with its sign in points_by_block.
FIRED = {"bounce": 1, "teleport": -1}


@table("points_by_block")
def _points_by_block(m, most):
    """The bounce or teleport point on each block, a signed byte: 0 for none, the point's row in its
    kind's list plus 1, positive for a bounce and negative for a teleport (FIRED). point_on alone
    reads it, so the form is known to these two functions and nowhere else.

    The game walks a kind's list and takes the first point whose block is the pixel's (World.pointAt).
    One answer a block is the same because a block never holds two points: the map's compiler refuses
    a second point of any type on a cell (MapCompiler, "another point stands on"), and a cell is a
    block. So two points on one block are refused here, never chosen between, since a table that
    chose would hide that the game's rule had changed. Refused as well: a point off the map, a row
    past what the byte holds (the bound map_points at its present most fits it exactly), and lists
    that do not lie where the terrain's trigger flags do, the export's other account of the same
    tiles. By a ValueError, as pads'."""
    if "points" not in m:
        return None
    trigger = np.asarray(m["terrain"]["trigger"]) != 0
    out, last = np.zeros(trigger.shape, np.int8), int(np.iinfo(np.int8).max)
    for kind, sign in FIRED.items():
        p = m["points"].get(kind)
        if not p:
            continue
        xs, ys = (np.asarray(jmath.sra(np.asarray(p[c], np.int32), m["shift"])) for c in ("x", "y"))
        for k in np.flatnonzero(p["present"]):
            bx, by = int(xs[k]), int(ys[k])
            where = "the map's %s point %d on block (%d, %d)" % (kind, k, bx, by)
            if k + 1 > last:
                raise ValueError("%s: a row past the %d a block's byte holds" % (where, last))
            if not (0 <= by < out.shape[0] and 0 <= bx < out.shape[1]):
                raise ValueError("%s lies off the map's %d by %d blocks" % (where, out.shape[1], out.shape[0]))
            if out[by, bx]:
                raise ValueError("%s: another point stands there, and the game lets one alone stand on a block" % where)
            out[by, bx] = sign * (k + 1)
    for by, bx in np.argwhere((out != 0) != trigger):
        raise ValueError("block (%d, %d): the map's point lists and its trigger flags disagree on whether it acts on whoever arrives" % (bx, by))
    return jnp.asarray(out)


@table("stock")
def _stock(m, most):
    """The shops' stock, a flag a shop and an item row."""
    if "shop_stock" not in m:
        return None
    return jnp.asarray(np.asarray(m["shop_stock"], np.int32))


#: The walking tables, each written by the game's export from the game's own searches (NavField and
#: SafeRoute, WalkTables). nav_part[y, x], int16: the 4-connected part of walkable blocks a block is
#: in, -1 where it cannot be walked on; nav_index[y, x], int16: a walkable block's number, -1
#: elsewhere. The rest are indexed by those numbers, i_t the target's and i_b the walker's:
#: nav_near[i_t, i_b / 2], a byte for two walkers, the even one's in its low four bits: the
#: neighbours (N, E, S, W, a bit each) one block nearer t by NavField; safe_keys (int32, i_t * W +
#: i_b, ascending) and safe_masks (its four bits) for each pair where SafeRoute's differ from
#: nav_near's (maps.safe_near), on a map with a bounce or teleport tile (pads); through_reach[i_t, i_b / 8] whether t is reached from b through the
#: map's pads, a bit, on a map with a teleport; plain_part[y, x], int16: the 4-connected part of plain
#: ground (no trigger) a block is in, -1 elsewhere (NavGrid.plainParts, safe_route's). The export writes them by role (Export.walks): none
#: for learners and primitive policies, the nav three where something walks by NavField, all where
#: a role walks safe. A world's data holds those its stepped walkers read (read_by), and no other.
WALKING = ("nav_part", "nav_index", "nav_near", "safe_keys", "safe_masks", "through_reach", "plain_part")

#: The two sets of walking tables the game writes by (Export.walks): NAV, NavField's three, where
#: something walks by NavField alone; SAFE, all seven, where something walks safe or snaps through pads.
NAV = ("nav_part", "nav_index", "nav_near")
SAFE = WALKING

#: The sets by their names, as the game names each walker's (Export.Walks, the export's "walkers").
SETS = {"NONE": (), "NAV": NAV, "SAFE": SAFE}


def read_by(sets):
    """The walking tables a world's walkers read: the union of their sets (SETS' names, as the
    export says each walker's and core.Export.walked keeps those the package steps), in WALKING's
    order. The game is the one owner of which set a walker reads; no part of the package states one."""
    reads = {name for walks in sets for name in SETS[walks]}
    return tuple(name for name in WALKING if name in reads)


def _walking(name):
    def make(m, most):
        t = (m.get("walking") or {}).get(name)
        return None if t is None else jnp.asarray(np.asarray(t))
    make.__doc__ = "The walking table %s as the export wrote it, or None where it wrote none." % name
    return make


#: Each walking table's pad in a set of maps (stacked): no part and no number where a map is smaller,
#: and past every key where its list of keys is shorter, so each map's keys stay ascending.
WALKING_PADS = {"nav_part": -1, "nav_index": -1, "plain_part": -1, "safe_keys": np.iinfo(np.int32).max}

#: The walking tables a map may lack where another of its set has them, each by the point kinds a map
#: holds one of to have it, and taken as its pad alone where it has none. through_reach: on a map with
#: no teleport nothing is reached through a pad (all false), Java's answer (Goals.reaches asks
#: SafeRoute.reachable only where the map has a teleport). safe_keys and safe_masks: on a map with
#: neither tile the safe field is NavField's, so no pair differs (every key past the end).
WALKING_ABSENT = {"through_reach": ("teleport",), "safe_keys": ("bounce", "teleport"), "safe_masks": ("bounce", "teleport")}

for _name in WALKING:
    table(_name, WALKING_PADS.get(_name, 0))(_walking(_name))
del _name


#: The tables made on the host from a walking table, each by its source's name: held where its
#: source is (tables), so a world's data holds no table its walkers do not read.
DERIVED = {"safe_count": "safe_keys"}


@table("safe_count")
def _safe_count(m, most):
    """The map's count of walkable blocks, the W its safe_keys were made with (key it * W + ib): the
    rows of nav_near as the export wrote it. A set pads nav_near to its largest map, so each map's
    own count is a number of its own here, read by safe_near, never a shape or a count of the grid."""
    walking = m.get("walking") or {}
    if "safe_keys" not in walking:
        return None
    return jnp.asarray(np.asarray(walking["nav_near"]).shape[0], I32)


def tables(m, most, walks):
    """A map's tables, by every registered maker, on the host: every table but the walking ones and
    those DERIVED from them, and of those the names `walks` gives, by their source's name (read_by: what the world's stepped walkers read; a test of walk.py's
    gives WALKING). m: the export's map (core.read_map), or for a test any dict with its terrain."""
    source = lambda name: DERIVED.get(name, name)
    made = {name: make(m, most) for name, make in MAKERS.items() if source(name) not in WALKING or source(name) in walks}
    return {name: t for name, t in made.items() if t is not None}


def has(d, name):
    """Whether the world's map holds the table: known statically, from the data's structure. A
    walking table is held where a stepped walker of the world reads it (read_by) and the export wrote it
    (through_reach only on a map with a teleport, safe_keys and safe_masks on one with pads)."""
    return name in d["map"]


def pads(d):
    """Whether a map of the world holds a tile that moves whoever steps on it (a bounce or a teleport),
    known statically: whether it holds the safe walk's keys, which the export writes for no other map
    (WalkTables). On a world with none the walk round pads is the monsters', and nothing more is
    computed. Never asked of the point lists: those name every kind on every map (COUNTED). Refused
    where the world holds no safe table at all, plain_part being written wherever something walks
    safe, since the keys' absence would there say nothing of the map; by a ValueError, as stacked's,
    since core.py, whose Refused the package's refusals are, reads this module."""
    if not has(d, "plain_part"):
        raise ValueError("a walk round pads in a world that holds no safe walking table: none of its walkers is written as SAFE")
    return has(d, "safe_keys")


def padded_absent(w, d, name):
    """Whether a set of maps holds the table `name` of WALKING_ABSENT and some map of it lacks its
    own, so it is that map's pad there (stacked). On the host, from the set's points of the kinds the
    table is written for."""
    if name not in d["map"] or count(w) == 1:
        return False
    held = np.any([(np.asarray(d["map"]["points"][k]["present"]) != 0).any(axis=1) for k in WALKING_ABSENT[name]], axis=0)
    return bool(held.any()) and not bool(held.all())


def walking(d):
    """The walking tables the world's map holds, by name, in WALKING's order: only those held (has),
    since a world's data holds those its walkers read, and those of WALKING_ABSENT only on a map
    with the pads they are for. The one door to them outside this module (check-jaxenv refuses a raw read)."""
    return {name: d["map"][name] for name in WALKING if name in d["map"]}


def pad_to(d, more):
    """The world's data with each walking table it holds grown by `more` on every axis (each grows
    with a map's blocks), filled with the pad a set gives it (PADS): a smaller map's tables as a set
    of maps pads them to its largest (stacked). A table of WALKING_ABSENT the map lacks stays lacking,
    as a set takes it as its pad alone there. A test asks the readers' answers unchanged by it."""
    m = dict(d["map"])
    for name, t in walking(d).items():
        m[name] = jnp.pad(t, [(0, more)] * t.ndim, constant_values=PADS[name])
    return dict(d, map=m)


def _padded(arrays, pad):
    """Arrays of one rank, each padded with `pad` past its own size to the largest's, stacked: [K, ...]."""
    arrays = [np.asarray(a) for a in arrays]
    shape = tuple(max(a.shape[k] for a in arrays) for k in range(arrays[0].ndim))
    out = np.full((len(arrays),) + shape, pad, dtype=arrays[0].dtype)
    for m, a in enumerate(arrays):
        out[(m,) + tuple(slice(0, n) for n in a.shape)] = a
    return out


def _padded_points(made):
    """A set's point lists: every kind any map holds, every column any map gives it, each map's
    rows padded with 0 (present 0: no point) to the set's most of the kind, stacked [K, rows]."""
    kinds = {}
    for points in made:
        for kind, cols in (points or {}).items():
            kinds.setdefault(kind, set()).update(cols)
    out = {}
    for kind, names in kinds.items():
        out[kind] = {}
        for c in sorted(names):
            columns = [np.asarray((points or {}).get(kind, {}).get(c, np.zeros(0, np.int32)), np.int32) for points in made]
            out[kind][c] = jnp.asarray(_padded(columns, 0))
    return out


#: The set's table of each map's own sides, (cols, rows) a map: stacked's alone, read by size.
SIZE = "size"


def stacked(ms, most, walks):
    """A set's tables, on the host: each map's by every maker (tables, with the walking tables
    `walks` names), padded with the table's pad to the set's largest and stacked, map first. A table
    some maps make and others lack is refused, but one of WALKING_ABSENT, or DERIVED from one, which
    is its pad alone where a map lacks it."""
    made = [tables(m, most, walks) for m in ms]
    out = {}
    for name in MAKERS:
        held = [t.get(name) for t in made]
        if all(h is None for h in held):
            continue
        if name == "points":
            out[name] = _padded_points(held)
            continue
        if any(h is None for h in held) and DERIVED.get(name, name) in WALKING_ABSENT:
            some = next(np.asarray(h) for h in held if h is not None)
            held = [np.zeros((0,) * some.ndim, some.dtype) if h is None else h for h in held]
        if any(h is None for h in held):
            raise ValueError("the table %s is made for %d of the set's %d maps" % (name, sum(h is not None for h in held), len(held)))
        out[name] = jnp.asarray(_padded(held, PADS[name]))
    # Each map's own sides in blocks (cols, rows), which size reads: a world of a set stands on its
    # own map, whose edge is not the set's largest (w.cols, w.rows)
    out[SIZE] = jnp.asarray(np.array([np.asarray(m["terrain"]["walk"]).shape[::-1] for m in ms], np.int32))
    return out


def count(w):
    """The number of maps a world chooses among: a set's (static maps, set only for a set), else 1."""
    return getattr(w, "maps", 1)


def index_of(w, seed_low, seed_high):
    """The map of a set an episode of this seed (two words) plays: floorMod(seed, the set's count),
    the game's rule (MapSource.mapOf); 0 where the world has one map."""
    n = count(w)
    return jmath.floor_mod_long(seed_low, seed_high, n) if n > 1 else jnp.int32(0)


def at_seed(w, d, seed_low, seed_high):
    """The world's data on the map an episode of this seed plays (index_of, on): what every step of
    the episode reads. A state holds its episode's seed, so a state names its own map."""
    return on(w, d, index_of(w, seed_low, seed_high)) if count(w) > 1 else d


def on(w, d, m):
    """The world's data on map m of a set (its index, gathered by every reader with the cell), or d
    itself where the world has one map: the one place the index is put."""
    return dict(d, map_index=jnp.asarray(m, I32)) if count(w) > 1 else d


def _at(w, d, name, *index):
    """The world's table by name, at index where one is given: the one place a reader takes a table
    from. In a set of maps the world's map comes first in the same indexing (table[m, y, x]), so a
    grid is never taken whole a world; a table read whole (points, stock) is a map's few rows."""
    table = d["map"][name]
    if count(w) > 1:
        at = (d["map_index"],) + index
        return jax.tree_util.tree_map(lambda t: t[at], table)
    return table[index] if index else table


def most(w):
    """The largest sides in blocks of any map the world plays, (cols, rows), static: the shape a set
    pads its tables to and the bound of a loop across a map (a straight walk's samples, line of
    sight's crossings). Never the edge of the world's own map, which is size's."""
    return w.cols, w.rows


def size(w, d):
    """The sides in blocks of the world's own map, (cols, rows): the static part's where the world has
    one map, so its program is as it was; in a set, the map's own row of the size table, never the
    set's largest (most), which a smaller map would walk and aim past its edge by. Every test of
    whether a block is on the map and every clamp onto it is on_map's and held's, which read it."""
    if count(w) == 1:
        return most(w)
    sides = _at(w, d, SIZE)
    return sides[0], sides[1]


def block(w, p):
    """The block a pixel coordinate lies in: the pixel shifted down by the block's shift, so a
    negative pixel's block is negative (NavGrid.codeAt's shift, which floors). The one pixel-to-block
    rule every pixel reader takes; w any static part, whose shift every map of a set shares."""
    return jmath.sra(p, w.shift)


def on_map(w, d, bx, by):
    """Whether block (bx, by) is on the world's own map."""
    cols, rows = size(w, d)
    return (bx >= 0) & (by >= 0) & (bx < cols) & (by < rows)


def held(w, d, bx, by):
    """Block (bx, by) held onto the world's own map, each side clamped (NavField.to's and Goals'
    clamp of a target or a walker's block)."""
    cols, rows = size(w, d)
    return jnp.clip(bx, 0, cols - 1), jnp.clip(by, 0, rows - 1)


def _inside(w, bx, by):
    """Whether block (bx, by) indexes the tables, and the nearest cell that does: the set's largest
    shape (most), past the world's own map a table's pad, which answers as the edge does."""
    cols, rows = most(w)
    inside = (bx >= 0) & (by >= 0) & (bx < cols) & (by < rows)
    return inside, jnp.clip(by, 0, rows - 1), jnp.clip(bx, 0, cols - 1)


def nav_part(w, d, bx, by):
    """The walkable part block (bx, by) is in, -1 where it cannot be walked on or lies beyond the
    map's edge."""
    inside, cy, cx = _inside(w, bx, by)
    part = _at(w, d, "nav_part", cy, cx).astype(I32)
    return jnp.where(inside, part, -1)


def plain_part(w, d, bx, by):
    """The part of plain ground block (bx, by) is in (NavGrid.plainParts: walkable, no trigger, four
    neighbours), -1 where the block is not plain or lies beyond the map's edge."""
    inside, cy, cx = _inside(w, bx, by)
    part = _at(w, d, "plain_part", cy, cx).astype(I32)
    return jnp.where(inside, part, -1)


def nav_index(w, d, bx, by):
    """Block (bx, by)'s number among the walkable blocks, -1 where it has none (beyond the map's
    edge too)."""
    inside, cy, cx = _inside(w, bx, by)
    index = _at(w, d, "nav_index", cy, cx).astype(I32)
    return jnp.where(inside, index, -1)


def nav_near(w, d, it, ib):
    """The neighbours of walkable block number ib one block nearer walkable block number it, a bit
    each in NavField's order (N, E, S, W); 0 where either is no walkable block's number."""
    ok = (it >= 0) & (ib >= 0)
    t, b = jnp.maximum(it, 0), jnp.maximum(ib, 0)
    byte = _at(w, d, "nav_near", t, jmath.sra(b, 1)).astype(I32)
    return jnp.where(ok, jmath.sra(byte, jmath.shl(b & 1, 2)) & 15, 0)


def safe_near(w, d, it, ib):
    """The neighbours of walkable block number ib one block nearer walkable block number it by the
    field SafeRoute.next walks by (SafeRoute.nearMask), a bit each (N, E, S, W): the export's sparse
    safe_keys (it * W + ib, ascending; W the map's safe_count) and safe_masks where they hold the
    pair, nav_near's elsewhere, where the two agree: everywhere on a map with no pad, which holds no
    key (pads). The keys are searched by halving a static number
    of times, the bits of their count, so the program does not depend on the map; a key past every
    pair pads a set's shorter tables without changing an answer. 0 where either is no walkable
    block's number.

    The halving is one lax.scan (check_jaxenv's SCANS names this function), not a Python loop
    written out: each turn gathers from the one keys table at the index the turn before chose, and
    those turns written out, under a mapped axis of size one (a single slot's bot over many worlds),
    took XLA minutes and tens of gigabytes to compile on a map of 164k keys, where the scan takes
    under a second (notes/jax-bots.md, *safe_near's search as one loop*). That the written-out chain
    of gathers is what XLA cannot compile there is inferred from the cure, not read in XLA."""
    nav = nav_near(w, d, it, ib)
    if not pads(d):
        return nav
    n = _at(w, d, "safe_keys").shape[-1]
    if n == 0:
        return nav

    def keys(k):
        return _at(w, d, "safe_keys", k).astype(I32)
    # A plain product: below 2^30, as WalkTables refuses a map of more than Short.MAX_VALUE walkable
    # blocks, so it, ib < W <= 32767 (the game's key t * n + i is an int under the same bound)
    key = jnp.maximum(it, 0) * _at(w, d, "safe_count") + jnp.maximum(ib, 0)

    def turn(span, _):
        lo, hi = span
        mid = jmath.sra(lo + hi, 1)
        less = keys(jnp.minimum(mid, n - 1)) < key
        open_ = lo < hi
        return (jnp.where(open_ & less, mid + 1, lo), jnp.where(open_ & ~less, mid, hi)), None
    (lo, _), _ = lax.scan(turn, (jnp.zeros(key.shape, I32), jnp.full(key.shape, n, I32)), None, length=n.bit_length())
    at = jnp.minimum(lo, n - 1)
    found = (lo < n) & (keys(at) == key) & (it >= 0) & (ib >= 0)
    return jnp.where(found, _at(w, d, "safe_masks", at).astype(I32), nav)


def through_reach(w, d, it, ib):
    """Whether walkable block number it is reached from walkable block number ib through the map's
    teleport pads (SafeRoute.reachable), a bit of the table the export writes on a map with a
    teleport; False where either is no walkable block's number."""
    ok = (it >= 0) & (ib >= 0)
    b = jnp.maximum(ib, 0)
    byte = _at(w, d, "through_reach", jnp.maximum(it, 0), jmath.sra(b, 3)).astype(I32)
    return ok & ((jmath.sra(byte, b & 7) & 1) != 0)


def _cells(w, d, names, bx, by):
    """Whether block (bx, by) indexes the tables (_inside: the set's largest sides, most, never the
    world's own map's, size), and each named table's value at the nearest block that does: past the
    world's own map, the table's pad, which answers as the map's edge does."""
    inside, cy, cx = _inside(w, bx, by)
    return inside, [_at(w, d, name, cy, cx) for name in names]


def flags(w, d, names, bx, by):
    """Each named flag table (TERRAIN's) at block (bx, by), false beyond the map's edge."""
    inside, values = _cells(w, d, names, bx, by)
    return [inside & v for v in values]


def seen(w, d, bx, by):
    """Whether block (bx, by) can be seen through: nothing beyond the map's edge can."""
    return flags(w, d, ("view",), bx, by)[0]


class Stood(NamedTuple):
    """The points on a block (point_on), each its row in its kind's list, -1 for none."""
    bounce: jnp.ndarray
    teleport: jnp.ndarray


def point_on(w, d, bx, by):
    """The bounce point and the teleport point on block (bx, by), by name (Stood), each its row in its
    kind's list (points), -1 where the block holds none or lies beyond the map's edge: the one reader
    of points_by_block's form. The maker took each row from that list, so a row 0 or more is within it."""
    inside, (code,) = _cells(w, d, ("points_by_block",), bx, by)
    code = jnp.where(inside, code.astype(I32), 0)
    return Stood(**{kind: jnp.where(sign * code > 0, sign * code - 1, -1) for kind, sign in FIRED.items()})


def points(w, d, kind):
    """A kind's point list as columns (kinds: a shop's of its own count, any other's padded with rows
    not present). Every kind but a counted one is always there, since an export lists them all: whether
    a kind is among the world's (w.points) says something of a kind of COUNTED alone, and check_jaxenv
    refuses the question of another (POINT_LACKED)."""
    return _at(w, d, "points")[kind]


def _absent(rows, names):
    """Columns of `rows` points none of which is present, for a kind the export does not list."""
    return {n: jnp.zeros((rows,), I32) for n in names}


def mode_fact(w, name):
    """A fact of the world's mode, EVERY_POINT (Modes.everyPoint) or CAPTURES (Modes.captures): the
    game's own answer, which the export carries by mode number (constants.Modes), a static choice.
    No part of the package states which mode has which."""
    return bool(w("Modes." + name)[int(w.scenario["mode"])])


def starts_at(w, point_team, capture, team):
    """Whether a player of `team` may enter a round of the world's mode at a map's point of team
    point_team (-1 for none), capture saying whether the map makes it a capture point
    (Modes.startsAt): every point where every player uses every point (mode_fact EVERY_POINT), else
    a spawn of its own team that is no capture point."""
    shape = jnp.broadcast_shapes(jnp.shape(point_team), jnp.shape(capture), jnp.shape(team))
    if mode_fact(w, "EVERY_POINT"):
        return jnp.ones(shape, bool)
    return jnp.broadcast_to(~capture & (point_team > 0) & (point_team == team), shape)


def capture_points(w, d, rows):
    """Domination's capture points as the game counts them: the first `rows` spawn points (the state's
    capOwner length), each present where it is a capture point, its index the state's k
    (World.stepObjectives walks the spawn list so). Columns present, x, y; none present where the
    map has no spawn point."""
    spawn = points(w, d, "spawn")
    return _first(rows, (spawn["present"] != 0) & (spawn["captureable"] != 0), spawn)


def shop_points(w, d, rows):
    """The map's first `rows` shops, in the map's order, so place k is the game's shop k: columns
    present, x, y; none present past a map's last, nor where no map of the world has one."""
    if "shop" not in w.points:
        return _absent(rows, ("present", "x", "y"))
    shop = points(w, d, "shop")
    return _first(rows, shop["present"] != 0, shop)


def _first(rows, present, p):
    """The first `rows` points of a list with their places, padded with rows not present."""
    n = min(rows, present.shape[0])
    pad = lambda v: jnp.pad(v[:n], (0, rows - n))
    return {"present": pad(present).astype(I32), "x": pad(p["x"]), "y": pad(p["y"])}


def flag_bases(w, d, teams):
    """Each team's flag base, teams 0 to `teams` - 1: the first flag point of the team's in the map's
    order (World.flagBase). Columns present, x, y; none present for a team the map gives no flag."""
    flag = points(w, d, "flags")
    mine = (flag["present"][None, :] != 0) & (flag["team"][None, :] == jnp.arange(teams, dtype=I32)[:, None])
    first = jnp.argmax(mine, axis=1)
    return {"present": mine.any(axis=1).astype(I32), "x": flag["x"][first], "y": flag["y"][first]}


def homes(w, d):
    """The monsters' homes, in the map's order (World.populateNpcs fills the first n): columns present,
    x, y, leashPx and kind, none present where the map has none (kinds)."""
    return points(w, d, "monsters")


def stock(w, d):
    """The shops' stock: a flag a shop and an item row."""
    return _at(w, d, "stock")
