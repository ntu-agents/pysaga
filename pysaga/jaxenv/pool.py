"""The ability pool: its rows, which casts and timed items run in, and phase 6.

A row is a cast running. Phase 6 decides every row from the state as the phase found it: each row
writes only its own fields and emits what it does to the characters as effect records, and the
records are then merged into the characters by each kind's rule, a table the export carries. Every
rule is commutative and associative, so the rows decide all at once and the order in which the
game visits them changes nothing.

An effect record is nine numbers: its kind, its source (-1 for none), its target, its key, three
amounts, a count, and whether it stands. The key is one packed integer (key) whose largest wins
where one record wins whole, and whose smallest of an attacker's lands a weapon hit's stun. A row
hits each character at most once a tick, so a tick's hits are dense by row and character, and each
hit's records by the parts of a hit and the ops of a part.

A cast starts in the order block (start_cast), and an item is used there (use_item); both emit
records merged at once. The game's reports (what is shown) are not computed here: a comparison
holds the state, and the merge's bits name each clamp that bound.

What joins with the second part of stage 1 (S2b) is said where it joins: a shot, a channel, a buff
and its enchants and counters, a blink, a drift's walk, a teleport, a pull or a push. A scenario
that reaches any of them is refused before a step (core.PORTED).
"""
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np

from . import core, gates, items as items_, jmath, npcs, sight as sight_, step

I32 = jnp.int32

#: The largest key a record may carry (2^31 - 1): an attacker's gap key where it has none.
KEY_NONE = 2 ** 31 - 1


def free_rows(w, state):
    """Whether each pool row is free for a cast or a timed item: [pool]."""
    return state["abActive"] == 0


# --- the key and the records --------------------------------------------------------------------

def key(w, row, sub, target, part, enchant, op):
    """An effect's key: its row, the sub-step of the row's tick, the hit's target, the part of the
    hit, the enchant row and the op, packed high to low in the widths the export gives."""
    e = lambda name: w("Effects." + name)
    enchant_at = e("OPBITS")
    part_at = enchant_at + e("ROWBITS")
    target_at = part_at + e("PARTBITS")
    sub_at = target_at + e("TARGETBITS")
    row_at = sub_at + e("STEPBITS")
    return (jmath.shl(row, row_at) | jmath.shl(sub, sub_at) | jmath.shl(target, target_at)
            | jmath.shl(part, part_at) | jmath.shl(enchant, enchant_at) | jnp.asarray(op, I32))


FIELDS = ("kind", "src", "dst", "key", "a", "b", "c", "n")


def records(kind, src, dst, key_, a=0, b=0, c=0, n=1, ok=True, on=None, kinds=None):
    """A group of effect records, every field broadcast to one shape. `on` is the axis along which
    the targets are the characters in order (a hit's grid, a character's own), or None where each
    record names its own (dst); the merge reduces a group along it as it is made. Where the source
    varies along one axis alone (a row's caster, the axis of rows), the group says which
    (`src_on`), and a reduction by source compares characters along that axis alone. `kinds` are
    the kinds the group may hold, known from the content (a kind given as a number is its own), so
    the merge reduces a group for those alone; None for any."""
    src = jnp.asarray(src, I32)
    out = jnp.broadcast_arrays(*(jnp.asarray(x, I32) for x in (kind, src, dst, key_, a, b, c, n)),
                               jnp.asarray(ok, bool))
    group = dict(zip(FIELDS, out[:-1]))
    group["ok"] = out[-1]
    group["on"] = on
    lines = [k for k in range(src.ndim) if src.shape[k] > 1]
    group["src_on"] = lines[0] - src.ndim + out[0].ndim if len(lines) == 1 else None
    group["kinds"] = frozenset([kind]) if isinstance(kind, int) else (None if kinds is None else frozenset(kinds))
    return group


# --- a figure's body, and the pixels ---------------------------------------------------------

def _pixels(w, state):
    return step.pixel(w, state["posX"]), step.pixel(w, state["posY"])


def body(w, state):
    """How far each figure's body reaches from its feet: (left, right, up, down). A figure of size
    one is its feet alone."""
    g = jnp.where(state["npcMega"] != 0, w.settings["balance"]["MEGA_SIZE"], 1) - 1
    fw, fh = w("SimGeometry.FRAME_WIDTH"), w("SimGeometry.FRAME_HEIGHT")
    fx, fy = w("SimGeometry.FEET_X"), w("SimGeometry.FEET_Y")
    return g * fx, g * (fw - fx), g * fy, g * (fh - fy)


def body_in(w, state, x, y, bw, bh):
    """Whether each figure's body meets the box (x, y, bw, bh), half open: the box's shape in
    front, the figures last."""
    left, right, up, down = body(w, state)
    px, py = _pixels(w, state)
    x, y, bw, bh = (jnp.asarray(v)[..., None] for v in (x, y, bw, bh))
    return (px + right >= x) & (px - left < x + bw) & (py + down >= y) & (py - up < y + bh)


def body_within(w, state, sx, sy, r):
    """Whether each figure's body lies within radius r of (sx, sy), measured to its nearest point."""
    left, right, up, down = body(w, state)
    px, py = _pixels(w, state)
    sx, sy, r = (jnp.asarray(v)[..., None] for v in (sx, sy, r))
    nx = jnp.maximum(px - left, jnp.minimum(px + right, sx))
    ny = jnp.maximum(py - up, jnp.minimum(py + down, sy))
    return jmath.within(sx, sy, nx, ny, r)


# --- what one op does: damage, its throw, and the rest --------------------------------------

def damage(w, factor100, stat, src_category, dst_category, resistance100):
    """A hit's damage: the stat's share, a fifth more or less by the elements, less what the target
    resists, at most what a short holds."""
    b = w.settings["balance"]
    dmg = jnp.minimum(jmath.share(stat, factor100), jmath.SHORT_MOST)
    pos = jnp.asarray(w("Categories.POSITIVE"), I32)
    neg = jnp.asarray(w("Categories.NEGATIVE"), I32)
    sc = jnp.clip(src_category, 0, pos.shape[0] - 1)
    positive, negative = pos[sc] == dst_category, neg[sc] == dst_category
    dmg = jnp.where(positive | negative,
                    dmg + jmath.share(dmg, jnp.where(positive, b["CAT_FACTOR100"], -b["CAT_FACTOR100"])), dmg)
    resists = jnp.minimum(resistance100, b["MAX_RESISTANCE100"])
    dmg = jnp.where(resists > 0, jnp.maximum(dmg - jmath.share(dmg, resists), 0), dmg)
    return jmath.to_short(jnp.minimum(dmg, jmath.SHORT_MOST))


def simple_damage(w, factor100, strength, resistance100):
    """A counter's or a plain hit's damage: strength's share less what the target resists."""
    b = w.settings["balance"]
    dmg = jnp.minimum(jmath.share(strength, factor100), jmath.SHORT_MOST)
    resists = jnp.minimum(resistance100, b["MAX_RESISTANCE100"])
    return jmath.to_short(jnp.where(resists > 0, jnp.maximum(dmg - jmath.share(dmg, resists), 0), dmg))


def wielded(w, state, i):
    """What character i wields: the equipment table, i's row held into it, and whether it wields one."""
    eq = core.table(w, "equipment")
    eq_rows = core.rows(w, "equipment")
    item = state["eqpItem"][i]
    k = jnp.clip(item, 0, eq_rows - 1)
    return eq, k, (item >= 0) & (item < eq_rows) & (eq["present"][k] != 0)


def weapon_category(w, state, i):
    """The element of i's weapon: an enchant's where one is set, else the weapon's, else none."""
    eq, k, armed = wielded(w, state, i)
    own = jnp.where(armed, eq["category"][k], w("Categories.NEUTRAL"))
    return jnp.where(state["eqpCategory"][i] >= 0, state["eqpCategory"][i], own)


def attack_category(w, state, src, declared):
    """The element an attack counts as: its own, or its attacker's where it has none."""
    return jnp.where(declared == w("Categories.NEUTRAL"), state["category"][src], declared)


def emit_knock(w, state, src, dst, ox, oy, pixels, key_, ok, on=None):
    """A throw of dst away from (ox, oy), `pixels` long, as the record of its offset (a, b): the
    merge turns the winner's alone into a heading (`heading`), so no losing throw divides."""
    C = state["present"].shape[0]
    t = jnp.clip(dst, 0, C - 1)
    px, py = _pixels(w, state)
    dx, dy = px[t] - ox, py[t] - oy
    return records(w("Merge.KNOCK"), src, dst, key_, dx, dy, pixels, 1, ok & ((dx != 0) | (dy != 0)), on)


def heading(w, dx, dy, root=jmath.isqrt):
    """A heading from its offset: a unit vector in 1/65536, and 0 where the offset is. Its length by
    `root`: a throw's and a shot's is cut off to whole pixels, a drift's rounded to the nearest.

    A pixel's coordinate is below 2^14 (core.SIDE_MOST), so the heading's numerator stays below
    2^30 and the squares' sum below 2^29: no product needs the game's 64 bits.
    """
    length = root(dx * dx + dy * dy)
    shift = w("World.DIR_SHIFT")
    return jmath.div(jmath.shl(dx, shift), length), jmath.div(jmath.shl(dy, shift), length)


def thrown(w, basis, falloff, d2):
    """How far a throw of a basis and a falloff sends a target at a squared distance (World.thrownPx):
    the falloff times the distance taken from the basis, the product's fraction cut off: a root of
    the product's square, which the game takes in 64 bits (jmath.scaled_root, exact for the
    content's falloffs)."""
    return basis - jmath.scaled_root(falloff, d2, core.push_falloff(w.tables, w("AbilityOps.BOUNCE")))


def emit_damage(w, state, src, dst, amount, key_, n, ok, on=None):
    """Damage against a character present and alive, n times over."""
    C = state["present"].shape[0]
    t = jnp.clip(dst, 0, C - 1)
    stands = ok & (amount > 0) & (state["present"][t] != 0) & (state["alive"][t] != 0)
    return records(w("Merge.DAMAGE"), src, dst, key_, amount, 0, 0, n, stands, on)


def throws(w, kind, b):
    """Whether an op's damage throws its target: a damage op with a bounce. The content's tables
    ask it of their own ops (slot_ops), a hit of its op's."""
    O = lambda name: w("AbilityOps." + name)
    return ((kind == O("DAMAGE")) | (kind == O("SIMPLE_DAMAGE"))) & (b != 0)


def _defence(state, dst):
    """Whom a hit hurts, as the damage calculations read it: its element and its resistance, and
    nothing else of it. _defence_of_nobody holds the same fields."""
    t = jnp.clip(dst, 0, state["present"].shape[0] - 1)
    return state["category"][t], state["resistance"][t]


def _defence_of_nobody(w):
    """Those fields (_defence) of somebody of whom nothing is known: of no element, no resistance."""
    return {"category": w("Categories.NEUTRAL"), "resistance": 0}


def op_damage(w, state, category, kind, a100, src, dst):
    """An op's damage to dst: an ability's from the caster's intelligence and the elements, a
    simple one's from its strength. category is the op's ability's element."""
    s = jnp.clip(src, 0, state["present"].shape[0] - 1)
    element, resistance = _defence(state, dst)
    hurt = damage(w, a100, state["intelligence"][s], attack_category(w, state, s, category), element, resistance)
    plain = simple_damage(w, a100, state["strength"][s], resistance)
    return jnp.where(kind == w("AbilityOps.DAMAGE"), hurt, plain)


def strike_damage(w, state, ab, held, src, dst):
    """A weapon strike's damage to dst: the weapon's factor (held, wielded's answer for src) and the
    ability's own addition (ab its row) of the attacker's strength, whoever swings."""
    eq, k, armed = held
    factor = jnp.where(armed, eq["dFactor100"][k], jmath.HUNDRED) + ab["dmgAddFactor100"]
    return damage(w, factor, state["strength"][src], attack_category(w, state, src, weapon_category(w, state, src)),
                  *_defence(state, dst))


def hit_damage(w, state, src, ability, dst):
    """What one hit of src's ability would take off dst as both stand, by the calculations a hit runs
    (strike_damage, op_damage): nothing is cast, and whether it may start or would reach is not
    asked. One that hits several times is this a hit; what a throw's crash adds is not in it. 0 for
    an ability that damages nobody and for a number with none. dst -1 is somebody of whom nothing is
    known: of no element and no resistance, a row after the characters' own. Elementwise."""
    src, ability, dst = jnp.broadcast_arrays(*(jnp.asarray(v, I32) for v in (src, ability, dst)))
    nobody = dict(_defence_of_nobody(w), present=0)
    state = dict(state, **{f: jnp.append(state[f], jnp.asarray(v, state[f].dtype)) for f, v in nobody.items()})
    dst = jnp.where(dst < 0, w.capacity, dst)
    known, ab = gates.ability_row(w, ability)
    weapon = ab["template"] == w("AbilityDef.TEMPLATE_WEAPON")
    struck = jnp.where(weapon, strike_damage(w, state, ab, wielded(w, state, src), src, dst), 0)
    ops = core.table(w, "ability_ops")
    n = jnp.clip(ability, 0, core.rows(w, "abilities") - 1)
    slot, kind, a100 = ops["opSlot"][n], ops["opKind"][n], ops["opA100"][n]                    # [..., most]
    there = jnp.arange(kind.shape[-1]) < ops["count"][n][..., None]
    strikes = (slot == w("AbilityOps.SLOT_HIT")) | ((slot == w("AbilityOps.SLOT_ABILITY")) & ~weapon[..., None])
    hurts = (kind == w("AbilityOps.DAMAGE")) | (kind == w("AbilityOps.SIMPLE_DAMAGE"))
    each = op_damage(w, state, ab["category"][..., None], kind, a100, src[..., None], dst[..., None])
    return jnp.where(known, struck + jnp.where(there & strikes & hurts, each, 0).sum(axis=-1), 0)


def crash_damage(w, d, state, src, bar, walls):
    """What the first `walls` walls add to a throw of each character by each ability of a bar
    (World.crashDamage), as they stand and were nothing else to move them on the way: [asked, slots,
    capacity] of src [asked] and bar [asked, slots]; 0 for an ability that throws nobody.

    A throw's way is its caster's and its target's alone and its length is the ability's, so the
    way is walked once a target: straight runs from wall to wall (step.first_wall), and after each
    what every ability's throw has left."""
    b, rows = w.settings["balance"], core.rows(w, "abilities")
    known, _ = gates.ability_row(w, bar)
    ops = {c: v[jnp.clip(bar, 0, rows - 1)] for c, v in core.table(w, "ability_ops").items()}       # [asked, slots, most]
    # The places of a row's ops that throw in any row of the content, on the host: a program asks no other
    kinds, counts = (np.asarray(w.tables["ability_ops"][c]) for c in ("opKind", "count"))
    throwing = (kinds == w("AbilityOps.BOUNCE")) & (np.arange(kinds.shape[1]) < counts[:, None])
    # The steps within which a wall leaves the longest throw enough to crash, its whole pixels counted out
    longest = max([0] + np.asarray(w.tables["ability_ops"]["opA100"])[throwing].tolist())
    most = len(range(jmath.HUNDRED, longest + 1, jmath.HUNDRED)) - b["KB_CRASH_ABOVE"] + 1
    px, py = _pixels(w, state)
    from_x, from_y = px[src][:, None], py[src][:, None]
    out = jnp.zeros(bar.shape + px.shape, I32)
    if most <= 0:
        return out
    x, y = jnp.broadcast_arrays(px[None, :], py[None, :], from_x)[:2]                              # [asked, capacity]
    d2, (hx, hy) = jmath.dist2(from_x, from_y, x, y), heading(w, x - from_x, y - from_y)
    stepx, stepy = step.round_dir(w, hx), step.round_dir(w, hy)
    left = [jnp.where((known & (ops["opKind"][..., k] == w("AbilityOps.BOUNCE")) & (k < ops["count"]))[..., None],
                      thrown(w, jmath.div(ops["opA100"][..., k], jmath.HUNDRED)[..., None], ops["opB"][..., k][..., None], d2[:, None, :]), 0)
            for k in np.flatnonzero(throwing.any(axis=0)).tolist()]
    going = (d2 > 0) & step.walkable(w, d, x, y)
    for _ in range(walls):
        wall = step.first_wall(w, d, x, y, stepx, stepy, most)
        going = going & (wall <= most)
        ran = jnp.where(going, wall - 1, 0)
        left = [v - ran[:, None, :] for v in left]
        for v in left:
            out = out + jnp.where(going[:, None, :] & (v >= b["KB_CRASH_ABOVE"]), jmath.share(v, b["KB_CRASH_FACTOR100"]), 0)
        x, y = x + ran * stepx, y + ran * stepy
        turns = step.turns_x(w, d, x + stepx, y, stepx, stepy)
        stepx, stepy = jnp.where(turns, -stepx, stepx), jnp.where(turns, stepy, -stepy)
    return out


def emit_op(w, d, state, category, kind, a100, b, src, dst, ox, oy, key_, n, ok, on=None, ops=None):
    """What one op does to dst, as records: its own (a throw where its damage bounces is
    emit_throw's). A filter of targets and a weapon's look do nothing. (ox, oy) is where the op
    acts from: a drift's centre, a teleport's place. `ops` are the op kinds the content may give
    here, so the group names the kinds it may hold; None for any.
    """
    C = state["present"].shape[0]
    M = lambda name: w("Merge." + name)
    O = lambda name: w("AbilityOps." + name)
    t = jnp.clip(dst, 0, C - 1)
    ok = ok & (dst >= 0) & (state["present"][t] != 0)
    a = jmath.div(a100, jmath.HUNDRED)
    tick = w.settings["tickMillis"]
    alive = state["alive"][t] != 0
    harms = (kind == O("DAMAGE")) | (kind == O("SIMPLE_DAMAGE"))
    amount = op_damage(w, state, category, kind, a100, src, dst)
    px, py = _pixels(w, state)
    tx, ty, s = px[t], py[t], jnp.clip(src, 0, C - 1)

    # A drift's heading, away from (ox, oy) or toward it, from where the target stands: the
    # merge walks it a pixel at a time, its pixels a pulse times the pulses
    toward = b != 0
    ddx, ddy = jnp.where(toward, ox - tx, tx - ox), jnp.where(toward, oy - ty, ty - oy)
    dhx, dhy = heading(w, ddx, ddy, jmath.rsqrt)
    # A push away from its caster (from its origin where it has none)
    sx, sy = jnp.where(src < 0, ox, px[s]), jnp.where(src < 0, oy, py[s])
    push = thrown(w, a, b, jmath.dist2(sx, sy, tx, ty))
    bdx, bdy = tx - sx, ty - sy
    # A teleport's place, refused on a tile it cannot stand on or one that acts on arrival: a
    # refused one does not compete
    teleportable = step.walkable(w, d, ox, oy) & ~step.trigger(w, d, ox, oy)

    # Each other op kind's record: (op, the record's kind, a, b, c, whether it stands beyond ok)
    table = (
        (O("LOCK"), M("LOCK"), jnp.maximum(1, jmath.div(a, tick)), 0, a, True),
        (O("HEAL"), M("HEALTH"), a, 0, 0, (a < 0) | alive),
        (O("STRENGTH"), M("STRENGTH"), a, 0, 0, True),
        (O("INTELLIGENCE"), M("INTELLIGENCE"), a, 0, 0, True),
        (O("MAX_HEALTH"), M("MAX_HEALTH"), a, 0, 0, True),
        (O("MAX_STRENGTH"), M("MAX_STRENGTH"), a, 0, 0, True),
        (O("MAX_INTELLIGENCE"), M("MAX_INTELLIGENCE"), a, 0, 0, True),
        (O("SPEED"), M("SPEED"), a * w.settings["pxPerSpeedPoint"], 0, 0, True),
        (O("RESISTANCE"), M("RESISTANCE"), a100, 0, 0, True),
        (O("REFLECT"), M("REFLECT"), a, 0, 0, True),
        (O("RETALIATE_DAMAGE"), M("RETALIATE"), M("RETAL_DAMAGE"), a100, jnp.where(b != 0, 1, 0), True),
        (O("RETALIATE_LOCK"), M("RETALIATE"), M("RETAL_LOCK"), a100, 0, True),
        (O("RETALIATE_OFF"), M("RETALIATE"), M("RETAL_NONE"), 0, 0, True),
        (O("EQP_CATEGORY"), M("CATEGORY"), a, 0, 0, True),
        (O("EQP_CATEGORY_RESET"), M("CATEGORY"), -1, 0, 0, True),
        (O("VISIBILITY"), M("VISIBILITY"), jnp.where(a != 0, 1, 0), 0, 0, True),
        (O("DRIFT"), M("DRIFT"), dhx, dhy, a * n, (ddx != 0) | (ddy != 0)),
        (O("TELEPORT"), M("TELEPORT"), ox, oy, 0, teleportable),
        (O("BOUNCE"), M("KNOCK"), bdx, bdy, push, (push > 1) & ((bdx != 0) | (bdy != 0))),
    )
    mk = jnp.where(harms, M("DAMAGE"), -1)
    ma, mb, mc = amount, jnp.zeros_like(amount), jnp.zeros_like(amount)
    stands = harms & (amount > 0) & alive
    for op, merged, ra, rb, rc, cond in table:
        here = kind == op
        mk, ma, mb, mc = (jnp.where(here, v, old) for v, old in ((merged, mk), (ra, ma), (rb, mb), (rc, mc)))
        stands = jnp.where(here, cond, stands)
    kinds = None
    if ops is not None:
        kinds = {merged for op, merged, *_ in table if op in ops}
        kinds |= {M("DAMAGE")} if {O("DAMAGE"), O("SIMPLE_DAMAGE")} & set(ops) else set()
    n = jnp.where(kind == O("BOUNCE"), 1, n)
    return records(mk, src, dst, key_, ma, mb, mc, n, ok & stands & (mk >= 0), on, kinds)


def emit_throw(w, state, category, kind, a100, b, src, dst, ox, oy, key_, ok, on=None):
    """The throw of an op whose damage bounces: dst away from (ox, oy), as far as the damage."""
    C = state["present"].shape[0]
    t = jnp.clip(dst, 0, C - 1)
    amount = op_damage(w, state, category, kind, a100, src, dst)
    ok = ok & (dst >= 0) & (state["present"][t] != 0) & throws(w, kind, b) & (amount > 0)
    return emit_knock(w, state, src, dst, ox, oy, amount, key_, ok, on)


def slot_ops(w, table, slot=None, throwing=False):
    """The ops of one slot of each row of a content table (every op of a row where slot is None),
    in their order, the throwing ones alone where `throwing`: {kind, a100, b, index, there}, each
    [rows, most], most the largest count any row holds there. index is an op's place among its
    slot's, which its key carries. The content's own numbers, so no slot is wider than the content
    needs and no op that cannot throw carries a throw."""
    t = {c: np.asarray(v) for c, v in w.tables[table].items()}
    rows, width = t["opKind"].shape
    there = np.arange(width)[None, :] < t["count"][:, None]
    mine = there & (t["opSlot"] == slot) if slot is not None else there
    place = np.cumsum(mine, axis=1) - 1
    keep = mine & throws(w, t["opKind"], t["opB"]) if throwing else mine
    most = int(keep.sum(axis=1).max()) if rows else 0
    out = {c: np.zeros((rows, most), np.int32) for c in ("kind", "a100", "b", "index")}
    out["there"] = np.zeros((rows, most), bool)
    for r in range(rows):
        for q, j in enumerate(np.flatnonzero(keep[r])):
            out["kind"][r, q], out["a100"][r, q], out["b"][r, q] = t["opKind"][r, j], t["opA100"][r, j], t["opB"][r, j]
            out["index"][r, q], out["there"][r, q] = place[r, j], True
    return out


def emit_ops(w, d, state, ability, slot, src, dst, ox, oy, key_base, n, ok, on=None):
    """Every op of the ability's slot on dst, keyed from key_base by its place in the slot, an axis
    of ops last: the groups of their own records and of the throws of those that bounce."""
    rows = core.rows(w, "abilities")
    a = jnp.clip(ability, 0, rows - 1)
    known = (ability >= 0) & (ability < rows)
    _, row = gates.ability_row(w, ability)
    x = lambda v: jnp.asarray(v, I32)[..., None]
    groups = []
    for throwing in (False, True):
        t = slot_ops(w, "ability_ops", slot, throwing)
        if t["kind"].shape[1] == 0:
            continue
        ops = set(t["kind"][t["there"]].tolist())
        g = {c: jnp.asarray(v)[a] for c, v in t.items()}
        go = jnp.asarray(ok & known)[..., None] & g["there"]
        k = x(key_base) | g["index"]
        if throwing:
            groups.append(emit_throw(w, state, x(row["category"]), g["kind"], g["a100"], g["b"], x(src), x(dst),
                                     x(ox), x(oy), k, go, on))
        else:
            groups.append(emit_op(w, d, state, x(row["category"]), g["kind"], g["a100"], g["b"], x(src), x(dst),
                                  x(ox), x(oy), k, x(n), go, on, ops))
    return groups


def step_interval(w, ab):
    """The time between two steps of a sweep, a strike or an area's pulse."""
    sweep = (ab["template"] == w("AbilityDef.TEMPLATE_DIRECT")) | (ab["template"] == w("AbilityDef.TEMPLATE_WEAPON"))
    return jnp.maximum(1, jnp.where(sweep, ab["invIntervalMs"], ab["intervalMs"]))


# --- the order block: a cast and an item -----------------------------------------------------

def allocate(w, state, wants):
    """The rows a part's starts take, by rank: the order block's casts and timed items, and phase
    2's bites (step.act); the free rows as the part found them, the lowest to the lowest character;
    -1 where they ran out. [characters]"""
    free = free_rows(w, state)
    rank = jnp.cumsum(wants.astype(I32)) - 1                                    # [characters]
    free_rank = jnp.cumsum(free.astype(I32)) - 1                                 # [pool]
    match = free[None, :] & (free_rank[None, :] == rank[:, None])                # [characters, pool]
    return jnp.where(wants & match.any(axis=1), jnp.argmax(match, axis=1), -1).astype(I32)


def start_cast(w, d, state, cast, number, target, row):
    """Casts judged and given a row, started: (state, the records of their start, merged at once).

    cast, number, target and row are per character. Each row taken is written from its template;
    the caster's cooldown, its lock and its stop are written, and its first attack ends its protection; its start effects emitted, but a
    blink's that waits (blink_waits), and a buff's shares granted. A shot is aimed at its target
    and launched clear of its caster.
    """
    out = dict(state)
    P, C = state["abActive"].shape[0], state["present"].shape[0]
    T = lambda name: w("AbilityDef.TEMPLATE_" + name)
    tick = w.settings["tickMillis"]
    px, py = _pixels(w, state)
    started = cast & (row >= 0)

    own = started[:, None] & (row[:, None] == jnp.arange(P)[None, :])           # [characters, pool]
    taken = own.any(axis=0)
    who = jnp.argmax(own, axis=0).astype(I32)                                    # [pool]
    num, tgt = number[who], target[who]
    _, ab = gates.ability_row(w, num)
    tp = ab["template"]
    t = jnp.clip(tgt, 0, C - 1)

    point = (tp == T("POINT")) & (tgt >= 0)
    blink = (tp == T("EFFECT")) & (tgt >= 0)                 # its wait above its duration
    buff = tp == T("STDEFFECT")
    shot = tp == T("UNIVERSAL")
    A = lambda name: w("AbilityDef." + name)
    fp, dshift = w("SimConfig.FP_SHIFT"), w("World.DIR_SHIFT")
    hx, hy = heading(w, px[t] - px[who], py[t] - py[who])
    off = jnp.minimum(A("SPAWN_OFFSET_PX"), jmath.distance(px[who], py[who], px[t], py[t]))
    gave = _granted(state, who, ab["hFactor100"], ab["sFactor100"], ab["iFactor100"])
    direct = tp == T("DIRECT")
    sweep = (tp == T("WEAPON")) | direct
    parts = jnp.maximum(1, ab["invPartition"])
    channel = tp == T("LOADING")
    remaining = jnp.where(point, ab["delayMs"],
                jnp.where(channel, ab["loadTimeMs"],
                jnp.where(tp == T("WEAPON"), jnp.maximum(tick, ab["lockTimeMs"]),
                jnp.where(direct, parts * jnp.maximum(1, ab["invIntervalMs"]),
                jnp.where(tp == T("RADIUS"), jnp.maximum(1, ab["durationMs"]),
                jnp.where(tp == T("EFFECT"), ab["delayMs"] + ab["durationMs"],
                jnp.where(shot, launch_flight_ms(w, ab),
                          ab["durationMs"])))))))
    # A sweep, a strike and an area are seeded a tick short of their step, so step k lands k
    # steps after the cast; an area that charges first, that much later
    seeded = step_interval(w, ab) - tick - jnp.where(tp == T("RADIUS"), ab["delayMs"], 0)
    accum = jnp.where(sweep | (tp == T("RADIUS")), seeded,
                      jnp.where(tp == T("LOADING"), 0, jnp.maximum(ab["intervalMs"], 1)))
    writes = {
        "abActive": 1, "abNumber": num, "abSrc": who, "abDst": tgt,
        "abTargetX": jnp.where(point | blink | shot, px[t], jnp.where(direct, px[who], state["abTargetX"])),
        "abTargetY": jnp.where(point | blink | shot, py[t], jnp.where(direct, py[who], state["abTargetY"])),
        "abDirX": jnp.where(shot, hx, state["abDirX"]),
        "abDirY": jnp.where(shot, hy, state["abDirY"]),
        "abPosX": jnp.where(shot, step.fixed(w, px[who]) + jmath.sra(hx * off, dshift - fp), state["abPosX"]),
        "abPosY": jnp.where(shot, step.fixed(w, py[who]) + jmath.sra(hy * off, dshift - fp), state["abPosY"]),
        "abRemaining": remaining,
        "abStacks": jnp.where(sweep, parts, jnp.where(channel, 0, state["abStacks"])),
        "abPhase": jnp.where(sweep, step.cardinal(w, state["facing"][who]), jnp.where(channel, 0, state["abPhase"])),
        "abAccumMs": accum,
        "abFixHealth": state["health"][who],
        **{f: jnp.where(buff, v, state[f]) for f, v in gave.items()},
    }
    for name, value in writes.items():
        step.put(w, out, name, jnp.where(taken, value, state[name]))
    out["abHitMask"] = jnp.where(taken[:, None], False, state["abHitMask"])

    # The caster: its cooldown, the lock its cast roots it for, and the hold of a cast that stands. A monster
    # bites at its kind's pace (biteMs) where that is slower than the swing's own, in a world that
    # holds monsters (a static choice)
    _, mine = gates.ability_row(w, number)
    cooldown = jnp.where(started, mine["disableMs"], state["abCooldown"])
    if npcs.present(w):
        known, kind = npcs.kinds(w, state["kind"])
        cooldown = jnp.where(started & (state["kind"] != 0) & known, jnp.maximum(cooldown, kind["biteMs"]), cooldown)
    step.put(w, out, "abCooldown", cooldown)
    # Every cast's record, beside the cooldown it explains (World.castSet): the ability, where its
    # picture stands (a point cast's target, else the caster) and the tick
    aimed = (mine["template"] == T("POINT")) & (target >= 0)
    tc = jnp.clip(target, 0, C - 1)
    step.put(w, out, "lastCast", jnp.where(started, number, state["lastCast"]))
    step.put(w, out, "lastCastX", jnp.where(started, jnp.where(aimed, px[tc], px), state["lastCastX"]))
    step.put(w, out, "lastCastY", jnp.where(started, jnp.where(aimed, py[tc], py), state["lastCastY"]))
    step.put(w, out, "lastCastAt", jnp.where(started, state["tick"], state["lastCastAt"]))
    locked =started & (mine["lockTimeMs"] > 0)
    hold = jnp.maximum(1, jmath.div(mine["lockTimeMs"], tick))
    lock = jnp.where(locked, jnp.maximum(state["lockTicks"], hold), state["lockTicks"])
    lock = jnp.where(started & (mine["holds"] != 0), jnp.maximum(lock, w("World.FIXHOLD")), lock)
    step.put(w, out, "lockTicks", lock)
    step.put(w, out, "moveDir", jnp.where(locked, w("Directions.NONE"), state["moveDir"]))
    attacks = started & (mine["targeting"] == w("AbilityDef.TARGET_OFFENSIVE"))
    step.put(w, out, "guardTicks", jnp.where(attacks, 0, state["guardTicks"]))

    # The start effects on the caster, but a blink's that waits: decide starts them as its wait ends
    me = jnp.arange(C, dtype=I32)
    start = key(w, jnp.maximum(row, 0), w("Effects.START"), me, w("Effects.ABILITY"), 0, 0)
    now = started & ~blink_waits(w, mine)
    groups = emit_ops(w, d, out, number, w("AbilityOps.SLOT_START"), me, me, px, py, start, 1, now, on=0)

    # A buff's shares of its caster's maxima, kept on its row so its end takes back what was given
    r = jnp.clip(row, 0, P - 1)
    grant = key(w, r, w("Effects.START"), me, w("Effects.STRIKE"), 0, 0)
    gives = started & (mine["template"] == T("STDEFFECT"))
    groups.append(shares(w, me, out["abHValue"][r], out["abSValue"][r], out["abIValue"][r], mine["rFactor100"], 0,
                         grant, gives, on=0))
    return out, groups


def _granted(state, who, h100, s100, i100):
    """The shares of who's maxima a buff or a timed item grants, each a short as its row keeps them
    (World.grantShares): {abHValue, abSValue, abIValue}. The one grant of both, start_cast's and
    start_items', named in start_cast's row of the tables."""
    return {f: jmath.to_short(jmath.share(state[top][who], factor))
            for f, top, factor in (("abHValue", "maxHealth", h100), ("abSValue", "maxStrength", s100),
                                   ("abIValue", "maxIntelligence", i100))}


def start_items(w, d, state, timed, slot, row):
    """Timed items judged usable and given a row, started (World.startTimedItem): (state, the
    records of their start, merged at once with the block's).

    timed, slot and row are per character; where no row was free (row -1) nothing is used. Each row
    taken is marked ITEM_MARK less the item's number, its user its source and target, its duration
    to count down, and the shares of the user's maxima it grants (_granted, a buff's grant) and the
    speed it adds, which its end takes back (timed_rows). The bag slot is emptied.
    """
    out = dict(state)
    P, C = state["abActive"].shape[0], state["present"].shape[0]
    me = jnp.arange(C, dtype=I32)
    bag = state["bag"].shape[1]
    s = jnp.clip(slot, 0, bag - 1)
    number = state["bag"][me, s]
    items = core.table(w, "items")
    k = jnp.clip(number, 0, core.rows(w, "items") - 1)
    started = timed & (row >= 0)

    own = started[:, None] & (row[:, None] == jnp.arange(P)[None, :])           # [characters, pool]
    taken = own.any(axis=0)
    who = jnp.argmax(own, axis=0).astype(I32)                                    # [pool]
    it = lambda column: items[column][k[who]]
    gave = _granted(state, who, it("hFactor100"), it("sFactor100"), it("iFactor100"))
    # Speed in 2010's points, which UniversalItem took its share of, then pixels a second
    pp = w.settings["pxPerSpeedPoint"]
    speed = jmath.share(jmath.div(state["speed"], pp), items["mFactor100"][k]) * pp     # [characters]
    writes = {"abActive": 1, "abNumber": w("World.ITEM_MARK") - number[who], "abSrc": who, "abDst": who,
              "abRemaining": it("durationMs"), **gave, "abMValue": jmath.to_short(speed[who])}
    for name, value in writes.items():
        step.put(w, out, name, jnp.where(taken, value, state[name]))

    r = jnp.clip(row, 0, P - 1)
    grant = key(w, r, w("Effects.START"), me, w("Effects.STRIKE"), 0, 0)
    groups = [shares(w, me, out["abHValue"][r], out["abSValue"][r], out["abIValue"][r], 0, 0, grant, started, on=0),
              records(w("Merge.SPEED"), me, me, grant | 4, speed, 0, 0, 1, started & (speed != 0), on=0)]
    emptied = started[:, None] & (jnp.arange(bag)[None, :] == s[:, None])
    step.put(w, out, "bag", jnp.where(emptied, -1, state["bag"]))
    return out, groups


def timed_rows(w, state, active, number, s, here, living):
    """Phase 6's timed items (World.decideTimedItem), from the state as the phase found it: (which
    rows are one, their remaining time, which ended, which ended taking back what they gave (an item
    listed, its user here), their end's speed and after-damage records).

    A row marked ITEM_MARK or below counts down while its user lives. It ends when its time is out
    or its user is dead, taking back what it gave (decide widens a buff's take-back to it) and its
    speed, and then, its user alive, dealing its after-damage, a share of the maximum the take-back
    leaves, crediting nobody (source -1). A user gone ends it with nothing taken back. Its records
    are one group of two a row, the speed's and the damage's, among the rows' own.
    """
    rows = core.rows(w, "items")
    items = core.table(w, "items")
    n = w("World.ITEM_MARK") - number
    k = jnp.clip(n, 0, rows - 1)
    item = active & (number <= w("World.ITEM_MARK"))
    listed = (n >= 0) & (n < rows) & (items["present"][k] != 0)
    left = jnp.where(living, state["abRemaining"] - w.settings["tickMillis"], state["abRemaining"])
    ended = item & (~listed | ~here | ~living | (left <= 0))
    ends = ended & listed & here
    most = w.settings["balance"]["MAX_SKILL"]
    after = jmath.share(jnp.maximum(0, jnp.minimum(most, state["maxHealth"][s] - state["abHValue"])), items["dFactor100"][k])
    P = number.shape[0]
    strike = key(w, jnp.arange(P, dtype=I32), w("Effects.END"), s, w("Effects.STRIKE"), 0, 0)
    two = jnp.arange(2, dtype=I32)[None, :]
    kinds = (w("Merge.SPEED"), w("Merge.DAMAGE"))
    group = records(jnp.where(two == 0, kinds[0], kinds[1]), jnp.where(two == 0, s[:, None], -1), s[:, None],
                    strike[:, None] | (two + 4),
                    jnp.where(two == 0, -state["abMValue"][:, None], after[:, None]), 0, 0, 1,
                    jnp.where(two == 0, (ends & (state["abMValue"] != 0))[:, None],
                              (ends & living & (items["dFactor100"][k] > 0) & (after > 0))[:, None]),
                    kinds=kinds)
    return item, left, ended, ends, group


def shares(w, who, h, st, in_, r100, revoke, key_, ok, on=None):
    """Shares of a character's maxima granted (revoke 0) or taken back (revoke 1), and a resistance,
    as ops 0 to 3 of a key: one group, an axis of the four last. A share of 0 is no record."""
    kinds = tuple(w("Merge." + k) for k in ("MAX_HEALTH", "MAX_STRENGTH", "MAX_INTELLIGENCE", "RESISTANCE"))
    x = lambda v: jnp.asarray(v, I32)[..., None]
    a = jnp.stack(jnp.broadcast_arrays(*(jnp.asarray(v, I32) for v in (h, st, in_, r100))), axis=-1)
    op = jnp.arange(4, dtype=I32)
    return records(jnp.asarray(kinds, I32), x(who), x(who), x(key_) | op, a, jnp.where(op < 3, revoke, 0), 0, 1,
                   x(ok) & (a != 0), on, kinds)


def launch_flight_ms(w, ab):
    """A shot's flight at its launch: its row's own longest, or MAX_FLIGHT_MS (start_cast, and decide's
    first tick, which is the one whose remaining flight is still this)."""
    return jnp.where(ab["maxDurationMs"] > 0, ab["maxDurationMs"], w("AbilityDef.MAX_FLIGHT_MS"))


def blink_waits(w, ab):
    """A blink whose start effects wait its row's delayMs (the vine grows first)."""
    return (ab["template"] == w("AbilityDef.TEMPLATE_EFFECT")) & (ab["delayMs"] > 0)


def use_item(w, d, state, using, slot):
    """Items used from the bag where `using` holds, already judged usable: (state, records).

    An item's effect is its op's, on its user at once, or a full heal's, experience's or a death's
    (items.untimed, written at once), and its bag slot is emptied. A timed item starts in a row
    (start_items).
    """
    out = dict(state)
    C = state["present"].shape[0]
    me = jnp.arange(C, dtype=I32)
    s = jnp.clip(slot, 0, state["bag"].shape[1] - 1)
    number = state["bag"][me, s]
    items = core.table(w, "items")
    k = jnp.clip(number, 0, core.rows(w, "items") - 1)
    kind = items["kind"][k]
    op = jnp.full_like(kind, w("AbilityOps.NONE"))
    given = ("HEAL", "MAX_HEALTH", "STRENGTH", "MAX_STRENGTH", "INTELLIGENCE", "MAX_INTELLIGENCE")
    for name in given:
        op = jnp.where(kind == w("items.kind." + name), w("AbilityOps." + name), op)
    used = using & (op != w("AbilityOps.NONE"))
    out, written = items_.untimed(w, d, out, using, number)
    px, py = _pixels(w, state)
    groups = [emit_op(w, d, state, w("Categories.NEUTRAL"), op, items["value"][k] * jmath.HUNDRED, 0, me, me,
                      px, py, 0, 1, used, on=0, ops={w("AbilityOps." + name) for name in given})]
    spent = used if written is None else used | written
    emptied = spent[:, None] & (jnp.arange(state["bag"].shape[1])[None, :] == s[:, None])
    step.put(w, out, "bag", jnp.where(emptied, -1, state["bag"]))
    return out, groups


# --- phase 6: every row decides ----------------------------------------------------------------

def sweep_reach(ab):
    """How far a sweep's box advances a step: the ability's whole reach shared among its steps."""
    return jnp.maximum(1, jmath.div(ab["invHeight"], jnp.maximum(1, ab["invPartition"])))


def sweep_from(w, state, ab, x, y):
    """Where each row's sweep or strike starts, in pixels, x and y its caster's: a sweep goes out from
    where it was cast, wherever its caster was thrown since, a strike goes with its attacker. The one
    answer for a row's boxes, its hits' source (decide) and what an agent sees of it (encode.casts)."""
    direct = ab["template"] == w("AbilityDef.TEMPLATE_DIRECT")
    return jnp.where(direct, state["abTargetX"], x), jnp.where(direct, state["abTargetY"], y)


def per_ability(w, number, f):
    """A number f derives from the ability table's columns, worked out over the whole table, which
    is a constant the compiler folds, and read at each ability number: no division per row."""
    rows = core.rows(w, "abilities")
    return f(core.table(w, "abilities"))[jnp.clip(number, 0, rows - 1)]


def shot_steps(w):
    """Each ability's shot step a tick in 1/2^FP_SHIFT of a pixel, as the export gives it
    (World.shotStep). Refused where a step times a heading's unit could pass an int, which the game
    multiplies in a long."""
    steps = [abs(int(v)) for v in w.tables["abilities"]["shot_step"]]
    most = max(steps, default=0)
    if most * 2 ** w("World.DIR_SHIFT") >= 2 ** 31:
        raise core.Refused("a shot's step of %d times a heading's unit passes an int" % most)
    return jnp.asarray(w.tables["abilities"]["shot_step"], I32)


def contact(w, state, ab, number, live, pos_x, pos_y, flight):
    """What each shot `live` holds touches where it stands (World.contact): the first reflector by
    slot in its box turns it back at its sender and takes it over, then it hits every legal target
    in its box it has not hit. (flight after, the new hits [rows, characters], the contact's pixel,
    whether the flight is over: a hit ends a shot that does not walk through, and one that does
    when its target is hit.) flight is {dir_x, dir_y, src, dst, mask}, as the state names them."""
    C = state["present"].shape[0]
    A = lambda name: w("AbilityDef." + name)
    px, py = step.pixel(w, pos_x), step.pixel(w, pos_y)
    x = px - jmath.div(ab["invWidth"], 2)
    y = py + A("BOX_OFFSET_Y_PX") - jmath.div(ab["invHeight"], 2)
    inbox = body_in(w, state, x, y, ab["invWidth"], ab["invHeight"])                       # [rows, characters]
    ch = jnp.arange(C, dtype=I32)[None, :]
    alive = ((state["present"] != 0) & (state["alive"] != 0))[None, :]
    src, dst = flight["src"], flight["dst"]

    reflector = live[:, None] & (ch != src[:, None]) & alive & (state["reflect"] != 0)[None, :] & inbox
    turns = reflector.any(axis=1)
    by = jnp.argmax(reflector, axis=1).astype(I32)
    cx, cy = _pixels(w, state)
    sc = jnp.clip(src, 0, C - 1)
    back = ((src >= 0) & (state["present"][sc] != 0) & (state["alive"][sc] != 0)
            & ((cx[sc] != px) | (cy[sc] != py)))
    ax, ay = heading(w, cx[sc] - px, cy[sc] - py)
    dir_x = jnp.where(turns, jnp.where(back, ax, -flight["dir_x"]), flight["dir_x"])
    dir_y = jnp.where(turns, jnp.where(back, ay, -flight["dir_y"]), flight["dir_y"])
    dst = jnp.where(turns, src, dst)
    src = jnp.where(turns, by, src)

    legal = gates.legal_target(w, state, number[:, None], src[:, None], ch)
    touched = live[:, None] & (ch != src[:, None]) & alive & legal & inbox
    new = touched & ~flight["mask"]
    mask = flight["mask"] | touched
    dc = jnp.clip(dst, 0, C - 1)
    reached = (dst >= 0) & jnp.take_along_axis(mask, dc[:, None], axis=1)[:, 0]
    over = live & mask.any(axis=1) & ((ab["walkthrough"] == 0) | ((ab["dstIsEnd"] != 0) & reached))
    return {"dir_x": dir_x, "dir_y": dir_y, "src": src, "dst": dst, "mask": mask}, new, (px, py), over


def sweep_first(w, phase, cx, cy, width, reach, done, count, px, py, left, right, up, down):
    """Which of a sweep's `count` boxes, the `done`-th and those after it, first covers a body at
    (px, py) reaching left, right, up and down, or -1 for none: in closed form, by one division.

    A box is `width` across, centred on the caster (cx, cy), and `reach` along the way it faces,
    its k-th step reach * k on from the caster; both of the box's sides are half open as a body's
    test is. Facing east or south, step k covers [c + reach k, c + reach (k + 1)) along the way;
    facing west or north, [c - reach (k + 1), c - reach k).
    """
    _, _, cardinal = step.direction_tables(w)
    upright = (phase == cardinal["N"]) | (phase == cardinal["S"])
    forward = (phase == cardinal["E"]) | (phase == cardinal["S"])
    pick = lambda a, b: jnp.where(upright, a, b)
    c_on, c_across = pick(cy, cx), pick(cx, cy)
    p_on, p_across = pick(py, px), pick(px, py)
    back_on, ahead_on = pick(up, left), pick(down, right)
    back_across, ahead_across = pick(left, up), pick(right, down)

    edge = c_across - jmath.div(width, 2)
    across = (p_across + ahead_across >= edge) & (p_across - back_across < edge + width)

    # Box k meets the body where reach (done + k + 1) passes `near` and reach (done + k) is within
    # `far`: going forward, strictly past near and at most far; going back, at least near and
    # strictly within far
    near = jnp.where(forward, p_on - back_on - c_on, c_on - p_on - ahead_on)
    far = jnp.where(forward, p_on + ahead_on - c_on, c_on - p_on + back_on - 1)
    q = jmath.floor_div(jnp.where(forward, near, -near), reach)
    first = jnp.maximum(0, jnp.where(forward, q - done, -q - done - 1))
    covers = across & (first < count) & (reach * (done + first) <= far)
    return jnp.where(covers, first, -1)


def decide(w, d, state):
    """Phase 6's decisions, from the state as the phase found it: (state with each row's own fields
    written, the tick's record groups, which rows ended).

    A strike and a sweep step their boxes, a point counts down to its blow, an area pulses; each hit
    a target takes is one of the row's (its hit set), with the records of its parts. A row whose
    caster is gone or dead ends, but a shot, and a channel that still owes what it lent.
    """
    out = dict(state)
    P, C = state["abActive"].shape[0], state["present"].shape[0]
    T = lambda name: w("AbilityDef.TEMPLATE_" + name)
    E = lambda name: w("Effects." + name)
    tick = w.settings["tickMillis"]
    px, py = _pixels(w, state)
    rows = jnp.arange(P, dtype=I32)
    ch = jnp.arange(C, dtype=I32)[None, :]

    active = state["abActive"] != 0
    number = state["abNumber"]
    known, ab = gates.ability_row(w, number)
    tp = ab["template"]
    s = jnp.clip(state["abSrc"], 0, C - 1)
    here, living = state["present"][s] != 0, state["alive"][s] != 0
    remaining, accum, stacks = state["abRemaining"], state["abAccumMs"], state["abStacks"]
    fix = ab["fix"] != 0
    loaning = (tp == T("LOADING")) & (stacks > 0)
    ended = ~known | ~here | (~living & (tp != T("UNIVERSAL")) & ~loaning)

    # A strike and a sweep: the boxes due, and a strike's box kept while its swing lasts
    swing = ~ended & ((tp == T("WEAPON")) | (tp == T("DIRECT")))
    weapon = tp == T("WEAPON")
    interval = step_interval(w, ab)
    parts = jnp.maximum(1, ab["invPartition"])
    held = accum + tick
    boxes = jnp.maximum(0, jnp.minimum(jmath.floor_div(held, interval), stacks))
    swept = boxes > 0
    left = stacks - boxes
    lingers = weapon & ~swept & (left == 0) & (remaining > 0)
    sweeping = swing & (swept | lingers)
    done = jnp.where(swept, parts - stacks, parts - 1)
    count = jnp.where(swept, boxes, 1)
    swing_left = jnp.where(weapon, remaining - tick, remaining)
    swing_ended = jnp.where(weapon, (left <= 0) & (swing_left <= 0), left <= 0)

    # A channel (Java's own closed form): while it loads, the gains due, as many as the
    # accumulator holds and the load time leaves; a death or the load's end turns it to giving
    # back, the losses due as many as the accumulator holds and the stacks leave, at the fast
    # interval while its caster is dead. It ends when nothing is left to give back.
    channel = ~ended & (tp == T("LOADING"))
    loading = channel & (state["abPhase"] == 0)
    grows = loading & living
    l_interval = jnp.maximum(ab["loadIntervalMs"], 1)
    l_held = accum + tick
    gains = jnp.where(grows & (remaining > 0),
                      jnp.minimum(jmath.div(l_held, l_interval), jmath.ceil_div(remaining, l_interval)), 0)
    g_left = remaining - gains * l_interval
    turned = (loading & ~living) | (grows & (g_left <= 0))
    c_phase = jnp.where(turned, 1, state["abPhase"])
    c_accum = jnp.where(turned, 0, jnp.where(grows, l_held - gains * l_interval, accum))
    c_stacks = stacks + gains
    c_left = jnp.where(grows, g_left, remaining)
    giving = channel & (c_phase == 1)
    spent = giving & (c_stacks <= 0)
    paying = giving & ~spent
    a_iv = jnp.where(living, jnp.maximum(ab["antiIntervalMs"], 1), w.settings["balance"]["FASTLOAD_MS"])
    p_held = c_accum + tick
    losses = jnp.where(paying, jnp.minimum(jmath.div(p_held, a_iv), c_stacks), 0)
    c_accum = jnp.where(paying, p_held - losses * a_iv, c_accum)
    c_stacks = c_stacks - losses
    channel_ended = spent | (paying & (c_stacks <= 0))

    # A shot (World.decideShot): on its first tick a contact where it was launched, then its step,
    # its end at a wall, a second contact, a trailing shot's turn toward its target, and its time.
    # Two contacts written out, each a box over the characters: no loop
    A = lambda name: w("AbilityDef." + name)
    shot = ~ended & (tp == T("UNIVERSAL"))
    first = shot & (remaining == launch_flight_ms(w, ab))
    flight = {"dir_x": state["abDirX"], "dir_y": state["abDirY"], "src": state["abSrc"], "dst": state["abDst"],
              "mask": state["abHitMask"]}
    flight, hit1, at1, over1 = contact(w, state, ab, number, first, state["abPosX"], state["abPosY"], flight)
    flight1_src = flight["src"]
    flying = shot & ~over1
    steps = shot_steps(w)[jnp.clip(number, 0, core.rows(w, "abilities") - 1)]
    dshift = w("World.DIR_SHIFT")
    pos_x = jnp.where(flying, state["abPosX"] + jmath.sra(flight["dir_x"] * steps, dshift), state["abPosX"])
    pos_y = jnp.where(flying, state["abPosY"] + jmath.sra(flight["dir_y"] * steps, dshift), state["abPosY"])
    wall = flying & ~sight_.viewable(w, d, step.pixel(w, pos_x), step.pixel(w, pos_y))
    flight, hit2, at2, over2 = contact(w, state, ab, number, flying & ~wall, pos_x, pos_y, flight)
    on = flying & ~wall & ~over2
    aim_at = jnp.clip(flight["dst"], 0, C - 1)
    trails = (on & (ab["trailing"] != 0) & (flight["dst"] >= 0) & (state["present"][aim_at] != 0)
              & (state["alive"][aim_at] != 0))
    tx_, ty_ = heading(w, px[aim_at] - at2[0], py[aim_at] - at2[1])
    flight["dir_x"] = jnp.where(trails, tx_, flight["dir_x"])
    flight["dir_y"] = jnp.where(trails, ty_, flight["dir_y"])
    s_left = jnp.where(on, remaining - tick, remaining)
    shot_ended = over1 | wall | over2 | (on & (s_left <= 0))

    # The rest but a point (an area, a buff, a blink): a fixed area still charging keeps its
    # caster's health, and a fixed one ends where that health changed
    generic = ~ended & ~swing & (tp != T("LOADING")) & (tp != T("UNIVERSAL")) & (tp != T("POINT"))
    charging = generic & fix & (tp == T("RADIUS")) & (remaining >= jnp.maximum(1, ab["durationMs"]))
    fix_health = jnp.where(charging, state["health"][s], state["abFixHealth"])
    generic_ended = generic & ((remaining <= 0) | (fix & (state["health"][s] != fix_health)))
    ended = ended | (swing & swing_ended) | generic_ended

    # A point counts down to its blow; an area pulses as many times as are due
    acting = ~ended & (tp != T("LOADING")) & (tp != T("UNIVERSAL")) & ~swing
    counting = acting & (tp == T("POINT"))
    point_left = remaining - tick
    blow = counting & (point_left <= 0)
    area = acting & (tp == T("RADIUS"))
    a_interval = jnp.maximum(1, ab["intervalMs"])
    a_held = accum + tick
    pulses = jnp.where(remaining <= 0, 0, jnp.maximum(0, jnp.minimum(jmath.floor_div(a_held, a_interval),
                                                                     jmath.ceil_div(remaining, a_interval))))
    multi = ab["multi"] != 0
    pulsing = area & (pulses > 0)
    catching = area & ~pulsing & multi & (remaining > 0) & (remaining < jnp.maximum(1, ab["durationMs"]))
    a_left = jnp.where(pulsing, remaining - pulses * a_interval, remaining)
    # A buff and a blink count down; a blink that waits starts its effects as the wait ends
    timed = acting & ((tp == T("STDEFFECT")) | (tp == T("EFFECT")))
    t_left = remaining - tick
    blinks = timed & blink_waits(w, ab) & (remaining > ab["durationMs"]) & (t_left <= ab["durationMs"])
    ended = ended | blow | (area & (a_left <= 0)) | channel_ended | (timed & (t_left <= 0)) | shot_ended
    # A timed item's row is no ability's (gates.ability_row knows none), so it is ended in every
    # branch above and none of them reads the ability row its number clips to; its own countdown
    # and end are timed_rows', decided here after them all, where a world can hold a timed item at
    # all (core.item_kinds, a static choice: else no row is ever one)
    timed_items = "TIMED" in w.item_kinds
    if timed_items:
        item, item_left, item_ended, item_ends, item_group = timed_rows(w, state, active, number, s, here, living)
        ended = jnp.where(item, item_ended, ended)
    # A cast that stands holds its caster while its row lives, and renews nothing in the tick it ends
    holds = known & ~ended & (ab["holds"] != 0)

    # The row's own fields
    writes = {
        "abAccumMs": jnp.where(swing, held - boxes * interval,
                     jnp.where(channel, c_accum,
                               jnp.where(area, jnp.where(pulsing, a_held - pulses * a_interval, a_held), accum))),
        "abStacks": jnp.where(swing, left, jnp.where(channel, c_stacks, stacks)),
        "abRemaining": jnp.where(swing, swing_left,
                       jnp.where(channel, c_left,
                                 jnp.where(counting, point_left, jnp.where(area, a_left,
                                           jnp.where(timed, t_left, jnp.where(shot, s_left, remaining)))))),
        "abPosX": jnp.where(shot, pos_x, state["abPosX"]),
        "abPosY": jnp.where(shot, pos_y, state["abPosY"]),
        "abDirX": jnp.where(shot, flight["dir_x"], state["abDirX"]),
        "abDirY": jnp.where(shot, flight["dir_y"], state["abDirY"]),
        "abSrc": jnp.where(shot, flight["src"], state["abSrc"]),
        "abDst": jnp.where(shot, flight["dst"], state["abDst"]),
        "abPhase": jnp.where(channel, c_phase, state["abPhase"]),
        "abFixHealth": fix_health,
    }
    for name, value in writes.items():
        step.put(w, out, name, jnp.where(active, value, state[name]))
    if timed_items:
        step.put(w, out, "abRemaining", jnp.where(item, item_left, out["abRemaining"]))

    # Who each row may reach, and where it hits them: [rows, characters]
    alive_t = (state["present"] != 0) & (state["alive"] != 0)
    legal = alive_t[None, :] & gates.legal_target(w, state, number[:, None], s[:, None], ch)
    sx, sy = px[s], py[s]

    # A sweep's boxes, each target hit at the first that covers it
    left, right, up, down = body(w, state)
    c = lambda v: v[:, None]
    from_x, from_y = sweep_from(w, state, ab, sx, sy)
    first = sweep_first(w, c(state["abPhase"]), c(from_x), c(from_y), c(ab["invWidth"]), c(per_ability(w, number, sweep_reach)),
                        c(done), c(count), px, py, left, right, up, down)
    swing_hit = sweeping[:, None] & legal & (first >= 0)

    # An area's pulse: everyone in its radius, and in sight where it needs it
    inside = body_within(w, state, sx, sy, ab["radius"])
    # Who sees whom on the state as the phase found it, each row reading its caster's; none where
    # no area the scenario can cast needs sight (the export's abilities, core's view_areas)
    if w.view_areas:
        sight = gates.sight_of(w, d, state)                                     # [characters, characters]
        seen = jnp.where((ab["view"] != 0)[:, None], sight[s], True)
    else:
        seen = True
    area_hit = (pulsing | catching)[:, None] & legal & inside & seen

    # A point's blow: its box at the frozen point, or its target alone where it has no box
    tx, ty = state["abTargetX"], state["abTargetY"]
    boxed = (ab["invWidth"] > 0) & (ab["invHeight"] > 0)
    half_w = per_ability(w, number, lambda t: jmath.div(t["invWidth"], 2))
    half_h = per_ability(w, number, lambda t: jmath.div(t["invHeight"], 2))
    in_box = body_in(w, state, tx - half_w, ty - half_h, ab["invWidth"], ab["invHeight"])
    aimed = (state["abDst"][:, None] == ch) & (state["abDst"] >= 0)[:, None]
    point_hit = blow[:, None] & legal & jnp.where(boxed[:, None], in_box, aimed)

    wanted = active[:, None] & (swing_hit | area_hit | point_hit)
    cleared = jnp.where((active & pulsing & multi)[:, None], False, state["abHitMask"])
    hit = wanted & ~cleared
    out["abHitMask"] = jnp.where((active & shot)[:, None], flight["mask"], cleared | hit)

    repeat = area_hit & (multi & pulsing)[:, None]
    sub = jnp.where(swing_hit, first + 1, jnp.where(repeat, pulses[:, None], 1))
    times = jnp.where(repeat, pulses[:, None], 1)
    # Where a row's hits come from: a point's frozen place, a sweep's start, else its caster
    ox, oy = c(jnp.where(counting, tx, from_x)), c(jnp.where(counting, ty, from_y))
    # Every hit of the tick from three sources that share no pair: a strike's, an area's or a
    # point's (hit), a shot's first contact and its second (hit1, hit2: the second never takes a
    # target the first took, nor does a shot strike, pulse or blow). Each pair's fields [rows,
    # characters], from which hits() makes its records, all at once or a chunk at a time (merged)
    c1, c2 = active[:, None] & hit1, active[:, None] & hit2
    full = lambda v: jnp.broadcast_to(jnp.asarray(v, I32), (P, C))
    pairs = {"row": full(rows[:, None]), "ability": full(number[:, None]), "dst": full(ch),
             "src": full(jnp.where(hit, s[:, None], jnp.where(c1, flight1_src[:, None], flight["src"][:, None]))),
             "ox": full(jnp.where(hit, ox, jnp.where(c1, at1[0][:, None], at2[0][:, None]))),
             "oy": full(jnp.where(hit, oy, jnp.where(c1, at1[1][:, None], at2[1][:, None]))),
             "sub": full(jnp.where(hit, sub, jnp.where(c1, 1, 2))),
             "n": full(jnp.where(hit, times, 1)),
             "weapon": hit & weapon[:, None],
             "hit": hit | c1 | c2}
    groups = []

    # The hold of a cast that stands, on its caster, as a lock
    groups.append(records(w("Merge.LOCK"), s, s, key(w, rows, E("START"), s, E("STRIKE"), 0, 0),
                          w("World.FIXHOLD"), 0, 0, 1, active & holds))

    # A channel's gains and losses on its caster, each op one record of its count
    me_ = lambda sub: key(w, rows, sub, s, E("ABILITY"), 0, 0)
    groups += emit_ops(w, d, state, number, w("AbilityOps.SLOT_ABILITY"), s, s, sx, sy, me_(gains), gains,
                       active & channel & (gains > 0))
    groups += emit_ops(w, d, state, number, w("AbilityOps.SLOT_ANTI"), s, s, sx, sy, me_(gains + losses), losses,
                       active & channel & (losses > 0))

    # A blink's start effects on its caster as its wait ends
    groups += emit_ops(w, d, state, number, w("AbilityOps.SLOT_START"), s, s, sx, sy,
                       key(w, rows, E("START"), s, E("ABILITY"), 0, 0), 1, active & blinks)

    # A row's end: its end effects on its caster where the caster is still here, a blink's at its
    # target's place (where the target last stood when it is gone), and a buff's shares taken back
    finish = active & ended
    revokes = finish & known & here & (tp == T("STDEFFECT"))
    r100 = -ab["rFactor100"]
    if timed_items:
        revokes = revokes | item_ends            # Java's rule: nothing back for an unlisted item or a user gone
        r100 = jnp.where(item, 0, r100)
    groups.append(shares(w, s, -state["abHValue"], -state["abSValue"], -state["abIValue"], r100, 1,
                         key(w, rows, E("END"), s, E("STRIKE"), 0, 0), revokes))
    # A timed item's speed taken back and its after-damage, at its end
    if timed_items:
        groups.append(item_group)
    for f in ("abHValue", "abSValue", "abIValue"):
        step.put(w, out, f, jnp.where(revokes, 0, out[f]))
    end_key = key(w, rows, E("END"), s, E("ABILITY"), 0, 0)
    dst = state["abDst"]
    gone = (dst < 0) | (state["present"][jnp.clip(dst, 0, C - 1)] == 0)
    there = (tp == T("EFFECT"))
    ex = jnp.where(there, jnp.where(gone, tx, px[jnp.clip(dst, 0, C - 1)]), sx)
    ey = jnp.where(there, jnp.where(gone, ty, py[jnp.clip(dst, 0, C - 1)]), sy)
    groups += emit_ops(w, d, state, number, w("AbilityOps.SLOT_END"), s, s, ex, ey, end_key, 1, finish & known & here)
    return out, groups, pairs, finish


def hits(w, d, state, row, ability, src, dst, ox, oy, sub, n, hit, weapon, on):
    """The records of each hit, by its parts in the order they apply: a weapon's strike and its own
    ops, or the ability's own ops; then the hit's ops; the attacker's enchants and a melee victim's
    counter. Every argument broadcasts to one shape: decide's [rows, characters], with on=1 (the
    targets are the characters in order along it), or a chunk of pairs [H] with on=None. The one
    body of both forms (merged)."""
    E = lambda name: w("Effects." + name)
    groups = []
    _, ab = gates.ability_row(w, ability)

    # The ability's own ops, of any but a weapon's strike
    groups += emit_ops(w, d, state, ability, w("AbilityOps.SLOT_ABILITY"), src, dst, ox, oy,
                       key(w, row, sub, dst, E("ABILITY"), 0, 0), n, hit & ~weapon, on=on)

    # A weapon's strike: its damage from the attacker's strength, always throwing
    held = wielded(w, state, src)
    _, k, armed = held
    C = state["present"].shape[0]
    struck = strike_damage(w, state, ab, held, src, dst)
    strike = key(w, row, sub, dst, E("STRIKE"), 0, 0)
    strikes = hit & weapon
    groups.append(emit_damage(w, state, src, dst, struck, strike, 1, strikes, on=on))
    groups.append(emit_knock(w, state, src, dst, ox, oy, struck, strike, strikes & (struck > 0), on=on))

    # The weapon's own ops, keyed after its strike
    x = lambda v: jnp.asarray(v, I32)[..., None]
    for throwing in (False, True):
        tab = slot_ops(w, "equipment_ops", throwing=throwing)
        g = {c: jnp.asarray(v)[k] for c, v in tab.items()}
        groups += weapon_hit_ops(w, d, state, tab, g, (strikes & armed)[..., None] & g["there"], x(ab["category"]),
                                 src, dst, ox, oy, x(strike) | (g["index"] + 1), throwing, on)

    # The attacker's running enchants, each row as the phase found it (World.indexEnchants), its
    # ops keyed by the row
    enchanting = enchant_rows(w, state)[jnp.clip(src, 0, C - 1)]                 # [..., E]
    for e in range(enchanting.shape[-1]):
        er = enchanting[..., e]
        known_e, eab = gates.ability_row(w, state["abNumber"][jnp.clip(er, 0, state["abNumber"].shape[0] - 1)])
        for throwing in (False, True):
            tab = slot_ops(w, "ability_ops", w("AbilityOps.SLOT_WEAPONHIT"), throwing)
            a = jnp.clip(state["abNumber"][jnp.clip(er, 0, state["abNumber"].shape[0] - 1)], 0, tab["kind"].shape[0] - 1)
            g = {c: jnp.asarray(v)[a] for c, v in tab.items()}
            there = (strikes & (er >= 0) & known_e)[..., None] & g["there"]
            op_key = x(key(w, row, sub, dst, E("ENCHANT"), jnp.maximum(er, 0), 0)) | g["index"]
            groups += weapon_hit_ops(w, d, state, tab, g, there, x(eab["category"]), src, dst, ox, oy, op_key, throwing, on)

    # The hit's own ops
    groups += emit_ops(w, d, state, ability, w("AbilityOps.SLOT_HIT"), src, dst, ox, oy,
                       key(w, row, sub, dst, E("HIT"), 0, 0), n, hit, on=on)
    groups += counter(w, state, dst, src, key(w, row, sub, dst, E("HIT"), 0, E("RETALIATION")),
                      strikes & (state["present"][jnp.clip(src, 0, C - 1)] != 0))
    return groups


def weapon_hit_ops(w, d, state, tab, g, there, category, src, dst, ox, oy, op_key, throwing, on):
    """The ops a weapon hit carries, the weapon's own or an enchant's (World.weaponHitOp), an axis
    of ops last: a stun with its attacker's gap, a throw where one bounces, the rest as any op."""
    if tab["kind"].shape[1] == 0:
        return []
    C = state["present"].shape[0]
    x = lambda v: jnp.asarray(v, I32)[..., None]
    kind, a100, b = g["kind"], g["a100"], g["b"]
    if throwing:
        return [emit_throw(w, state, category, kind, a100, b, x(src), x(dst), x(ox), x(oy), op_key, there, on=on)]
    ops = set(tab["kind"][tab["there"]].tolist())
    stuns = there & (kind == w("AbilityOps.LOCK"))
    ms = jmath.div(a100, jmath.HUNDRED)
    tick = w.settings["tickMillis"]
    present = (state["present"][jnp.clip(dst, 0, C - 1)] != 0)[..., None]
    return [records(w("Merge.STUN"), x(src), x(dst), op_key, jnp.maximum(1, jmath.div(ms, tick)),
                    jmath.ceil_div(b, tick), ms, 1, stuns & present, on=on),
            emit_op(w, d, state, category, kind, a100, b, x(src), x(dst), x(ox), x(oy), op_key, 1,
                    there & ~stuns, on=on, ops=ops - {w("AbilityOps.LOCK")})]


def enchant_rows(w, state):
    """Each character's enchant rows as the phase found them (World.indexEnchants): [characters, E]
    pool rows in order, -1 past the last. E is the most one character runs (Bounds.enchantRows,
    which the game holds), so no hit reads more."""
    P, C = state["abActive"].shape[0], state["present"].shape[0]
    most = core.bound(w, "enchant_rows")
    enchants = jnp.asarray(slot_ops(w, "ability_ops", w("AbilityOps.SLOT_WEAPONHIT"))["there"].any(axis=1))
    number = state["abNumber"]
    known, _ = gates.ability_row(w, number)
    rowed = (state["abActive"] != 0) & known & enchants[jnp.clip(number, 0, enchants.shape[0] - 1)]
    mine = rowed[None, :] & (state["abSrc"][None, :] == jnp.arange(C, dtype=I32)[:, None])      # [characters, pool]
    rank = jnp.cumsum(mine, axis=1) - 1
    pool = jnp.arange(P, dtype=I32)
    return jnp.stack([jnp.max(jnp.where(mine & (rank == e), pool, -1), axis=1) for e in range(most)]
                     or [jnp.full(C, -1, I32)], axis=1)[:, :most]


def counter(w, state, victim, attacker, key_, ok):
    """A melee victim's standing counter, returned to whoever hit it (World.retaliate), as the
    phase found it: damage from the victim's strength, thrown where it bounces, or a stun. The
    records' sources are the victims, their targets the attackers."""
    C = state["present"].shape[0]
    v, a = jnp.clip(victim, 0, C - 1), jnp.clip(attacker, 0, C - 1)
    kind, amount100 = state["retalKind"][v], state["retalA"][v]
    ok = ok & (kind != w("Merge.RETAL_NONE"))
    hurt = simple_damage(w, amount100, state["strength"][v], state["resistance"][a])
    px, py = _pixels(w, state)
    damages = ok & (kind == w("Merge.RETAL_DAMAGE"))
    ms = jmath.div(amount100, jmath.HUNDRED)
    return [emit_damage(w, state, victim, attacker, hurt, key_, 1, damages),
            emit_knock(w, state, victim, attacker, px[v], py[v], hurt, key_, damages & (state["retalB"][v] != 0) & (hurt > 0)),
            records(w("Merge.LOCK"), victim, attacker, key_, jnp.maximum(1, jmath.div(ms, w.settings["tickMillis"])), 0, ms,
                    1, ok & (kind != w("Merge.RETAL_DAMAGE")))]


# --- the merge -------------------------------------------------------------------------------

#: Where each kind of record lands, by the rule the export gives it. A kind whose rule in the
#: export is not the one it is placed under here is refused (rules), so a rule changed in the game
#: is never merged by an old one.
PLACED = {
    "SUM": {"DAMAGE": None, "RESISTANCE": "resistance"},
    "LARGER": {"LOCK": "lockTicks"},
    "WINNER": {"KNOCK": (("kbDirX", "hx"), ("kbDirY", "hy"), ("kbRemaining", "c"), ("kbInterval", 1), ("kbSrc", "src")),
               "RETALIATE": (("retalKind", "a"), ("retalA", "b"), ("retalB", "c")),
               "CATEGORY": (("eqpCategory", "a"),),
               "VISIBILITY": (("visible", "a"),),
               "TELEPORT": None},
    "FIRST": {"STUN": "lockTicks"},
    "CURRENT": {"HEALTH": "health", "STRENGTH": "strength", "INTELLIGENCE": "intelligence"},
    "MAXIMUM": {"MAX_HEALTH": ("maxHealth", "HEALTH"), "MAX_STRENGTH": ("maxStrength", "STRENGTH"),
                "MAX_INTELLIGENCE": ("maxIntelligence", "INTELLIGENCE")},
    "FLOORED": {"SPEED": ("speed", "SPEED"), "REFLECT": ("reflect", "REFLECT")},
    "WALK": {"DRIFT": None},
    "REPORT": {"HIT": None, "REFLECTED": None, "COUNTER": None, "END": None},
}


def rules(w):
    """Each rule's kinds as the export's table gives them, held to PLACED: {rule: {kind: place}}.

    Refused where a kind of the table is placed under another rule here, or not at all."""
    table = w("Merge.RULE")
    placed = {kind: rule for rule, kinds in PLACED.items() for kind in kinds}
    if len(placed) != w("Merge.KINDS") or len(table) != w("Merge.KINDS"):
        raise core.Refused("the export's effects are %d kinds; this package places %d" % (w("Merge.KINDS"), len(placed)))
    for kind, rule in placed.items():
        if table[w("Merge." + kind)] != w("Merge." + rule):
            raise core.Refused("the export merges %s by another rule than %s, which this package applies" % (kind, rule))
    return PLACED


def _reduce(group, values, mask, by, how, identity, C):
    """Each character's reduction of a group's values where mask holds, by the record's target
    (by "dst") or source: [characters]. Along the group's own axis of characters where it has one,
    else by comparing each record's character with every character's: no gather into one buffer
    and no scatter, so each reduction fuses with the records' making."""
    v = jnp.where(mask, values, identity)
    axis = _line(group, by)
    if by == "dst" and axis is not None:
        return how(v, axis=_others(v, axis), initial=identity).astype(I32)
    who = group[by]
    if axis is not None:                         # the source's axis alone: the rest reduced first
        v = how(v, axis=_others(v, axis), initial=identity)
        who = who[tuple(slice(None) if k == axis else 0 for k in range(who.ndim))]
    v = jnp.where(who[..., None] == jnp.arange(C, dtype=I32), v[..., None], identity)
    return how(v, axis=tuple(range(v.ndim - 1)), initial=identity).astype(I32)


def _line(group, by):
    """The axis a group's targets (the characters in order) or sources (varying there alone) lie
    along, or None."""
    axis = group["on"] if by == "dst" else group["src_on"]
    return None if axis is None else (axis if axis >= 0 else axis + group[by].ndim)


def _others(v, axis):
    return tuple(k for k in range(v.ndim) if k != axis)


def _at(group, per, by, C):
    """A value per character read at each record's target (by "dst") or source."""
    axis = _line(group, by)
    nd = group[by].ndim
    if by == "dst" and axis is not None:
        return per.reshape(tuple(C if k == axis else 1 for k in range(nd)))
    if axis is not None:
        who = group[by][tuple(slice(None) if k == axis else 0 for k in range(nd))]
        return per[jnp.clip(who, 0, C - 1)].reshape(tuple(-1 if k == axis else 1 for k in range(nd)))
    return per[jnp.clip(group[by], 0, C - 1)]


def _kinded(w, name, mask):
    """A mask of records of one kind: the groups that cannot hold the kind are not reduced."""
    mask.name, mask.kind = name, w("Merge." + name)
    return mask


def merge(w, d, state, groups):
    """The records applied to the characters, each kind by its rule: (state, bits [characters]).

    A sum; a larger-of; one winner by the largest key taken whole; a weapon hit's stun by its
    attacker's smallest key; maxima and then current values, each clamped once; a floor at 0. A
    bit is set for each clamp that could have bound in some order of the records. The records are
    reduced to each character's accumulators (reduce) and the characters finished from them
    (finish), as the game's Merge runs and then finishes each character.
    """
    return finish(w, d, state, reduce(w, state, groups))


def _stun(w, name, C):
    """The records of a FIRST kind (a weapon hit's stun) that name an attacker."""
    M = lambda n: w("Merge." + n)
    return _kinded(w, name, lambda g: g["ok"] & (g["kind"] == M(name)) & (g["src"] >= 0) & (g["src"] < C))


def stun_gaps(w, state, groups):
    """Each FIRST kind's gap key by attacker: the smallest key of the tick's stuns that leave a gap
    ({name: [characters]}, KEY_NONE for none). The one place the key is found: reduce asks it of
    its own groups, or is handed it where a tick's records are reduced a chunk at a time (merged),
    since the smallest key needs them all."""
    C = state["present"].shape[0]
    groups = [g for g in groups if g["kind"].size]
    gaps = {}
    for name in rules(w)["FIRST"]:
        stun = _stun(w, name, C)
        held = [g for g in groups if g["kinds"] is None or stun.kind in g["kinds"]]
        gaps[name] = jnp.min(jnp.stack([_reduce(g, g["key"], stun(g) & (g["b"] > 0), "src", jnp.min, KEY_NONE, C)
                                        for g in held] + [jnp.full(C, KEY_NONE, I32)]), axis=0)   # per attacker
    return gaps


def _stride(w, way):
    """One axis of a heading (1/65536) in the position's fixed point, rounded alike either way (Merge.heading)."""
    down = w("World.DIR_SHIFT") - w("SimConfig.FP_SHIFT")
    size = jmath.sra(jnp.abs(way) + jmath.shl(1, down - 1), down)
    return jnp.where(way < 0, -size, size)


def reduce(w, state, groups, gaps=None):
    """Each character's accumulators of a tick's records, each kind by its rule: {name: [characters]}.

    Each group is reduced as it is, kind by kind (_reduce), and the groups' reductions combined:
    sums, larger-ofs, each winner's largest key and its fields, a stun's gap key by attacker and the
    largest stun that lands, the maxima's and current values' rises, cuts and reaches, the floored
    values' rises and falls, and the drift's rows, pulses, and each turn's rows and their summed
    headings.
    gaps, where given, are the stuns' gap keys of the whole tick (stun_gaps), for records that are
    only a part of it; else they are found from these.
    """
    placed = rules(w)
    M = lambda name: w("Merge." + name)
    C = state["present"].shape[0]
    groups = [g for g in groups if g["kind"].size]
    amount = lambda g: g["a"] * g["n"]              # an amount below 2^15, n a row's steps a tick
    ones = lambda g: jnp.ones_like(g["a"])

    kinded = lambda name, mask: _kinded(w, name, mask)
    of = lambda name: kinded(name, lambda g: g["ok"] & (g["kind"] == M(name)))
    up = lambda m: kinded(m.name, lambda g: m(g) & (amount(g) > 0))
    down = lambda m: kinded(m.name, lambda g: m(g) & (amount(g) <= 0))
    holding = lambda mask: [g for g in groups if g["kinds"] is None or mask.kind in g["kinds"]]

    def total(mask, v=amount, by="dst"):
        """Each character's sum of v over the records mask takes."""
        return sum((_reduce(g, v(g), mask(g), by, jnp.sum, 0, C) for g in holding(mask)), jnp.zeros(C, I32))

    def most_of(mask, v):
        return jnp.maximum(0, jnp.max(jnp.stack([_reduce(g, v(g), mask(g), "dst", jnp.max, 0, C) for g in holding(mask)]
                                                + [jnp.zeros(C, I32)]), axis=0))

    alive = state["alive"] != 0
    acc = {}

    def winner(name):
        """The largest key of the kind on each character (-1 for none), and that record's fields."""
        best = jnp.max(jnp.stack([_reduce(g, g["key"], of(name)(g), "dst", jnp.max, -1, C) for g in holding(of(name))]
                                 + [jnp.full(C, -1, I32)]), axis=0)
        won = kinded(name, lambda g: of(name)(g) & (g["key"] == _at(g, best, "dst", C)))
        acc["win %s key" % name] = best
        for f in ("a", "b", "c", "src"):
            acc["win %s %s" % (name, f)] = total(won, lambda g, f=f: g[f])

    # Sums: damage to its target and its source, its last hitter by the largest key, each SUM
    # kind's field
    acc["hurt"] = total(of("DAMAGE"))
    acc["dealt"] = total(of("DAMAGE"), by="src")
    winner("DAMAGE")
    for name, field in placed["SUM"].items():
        if field is not None:
            acc["sum " + name] = total(of(name))

    # A lock, the largest; a weapon hit's stun while its attacker's gap is spent, up to the first
    # that leaves a gap, which sets the gap
    most = jnp.zeros(C, I32)
    for name in placed["LARGER"]:
        most = jnp.maximum(most, most_of(of(name), lambda g: g["a"]))
    gaps = stun_gaps(w, state, groups) if gaps is None else gaps
    for name in placed["FIRST"]:
        stun = _stun(w, name, C)
        gap_key = gaps[name]
        landed = kinded(name, lambda g: (stun(g) & (_at(g, state["hitStunGap"], "src", C) <= 0)
                                         & (g["key"] <= _at(g, gap_key, "src", C))))
        most = jnp.maximum(most, most_of(landed, lambda g: g["a"]))
        sets = kinded(name, lambda g: landed(g) & (g["key"] == _at(g, gap_key, "src", C)))
        acc["stun gap key " + name] = gap_key
        acc["stun sets " + name] = total(sets, ones, "src")
        acc["stun gap " + name] = total(sets, lambda g: g["b"], "src")
    acc["lock"] = most

    # Maxima and current values: rises, cuts and reaches
    for name, (top, figure) in placed["MAXIMUM"].items():
        acc["reached " + name] = total(of(name), ones)
        acc["reached " + figure] = total(of(figure), ones)
        acc["up " + name], acc["down " + name] = total(up(of(name))), total(down(of(name)))
        acc["up " + figure], acc["down " + figure] = total(up(of(figure))), total(down(of(figure)))
        acc["lifts " + name] = total(kinded(name, lambda g: up(of(name))(g) & (_at(g, alive, "dst", C) | (g["b"] != 0))))

    # Floored at 0: rises and falls
    for name in placed["FLOORED"]:
        acc["up " + name], acc["down " + name] = total(up(of(name))), total(down(of(name)))

    # One winner each, taken whole, the teleport's among them
    for name, writes in placed["WINNER"].items():
        winner(name)

    # The drift: its rows, its rows of more than one pulse, each turn's rows and their summed headings
    drift = of("DRIFT")
    acc["drifts"] = total(drift, ones)
    acc["drift pulses"] = total(kinded("DRIFT", lambda g: drift(g) & (g["n"] > 1)), ones)
    for k in range(core.bound(w, "drift_steps")):
        along = kinded("DRIFT", lambda g, k=k: drift(g) & (g["c"] > k))
        acc["drift rows %d" % k] = total(along, ones)
        acc["drift x %d" % k] = total(along, lambda g: _stride(w, g["a"]))
        acc["drift y %d" % k] = total(along, lambda g: _stride(w, g["b"]))
    return acc


#: How two reductions of parts of one tick's records combine, accumulator by accumulator (reduce's
#: names), each the first entry it begins with (an entry ending in a space) or equals: a winner's
#: key and fields from the larger key (keys are unique, -1 none), a larger-of the larger, the
#: stuns' given gap keys kept, a count or a sum added. A name none holds is refused, so an
#: accumulator added later is never summed by default.
COMBINE = (("win ", "winner"), ("stun gap key ", "given"), ("lock", "larger"),
           ("hurt", "sum"), ("dealt", "sum"), ("sum ", "sum"), ("stun sets ", "sum"), ("stun gap ", "sum"),
           ("reached ", "sum"), ("up ", "sum"), ("down ", "sum"), ("lifts ", "sum"), ("drifts", "sum"),
           ("drift pulses", "sum"), ("drift rows ", "sum"), ("drift x ", "sum"), ("drift y ", "sum"))


def combine_rule(name):
    """How an accumulator combines (COMBINE), refused where no entry holds it."""
    for entry, rule in COMBINE:
        if (name.startswith(entry) if entry.endswith(" ") else name == entry):
            return rule
    raise core.Refused("the merge does not know how to combine the accumulator %r (pool.COMBINE)" % name)


def combine(acc, more):
    """Two reductions of parts of one tick's records (reduce, on the same gap keys) as one."""
    out = {}
    for name, v in acc.items():
        rule = combine_rule(name)
        if rule == "winner":
            kind = name.split(" ")[1]
            out[name] = jnp.where(more["win %s key" % kind] > acc["win %s key" % kind], more[name], v)
        elif rule == "larger":
            out[name] = jnp.maximum(v, more[name])
        elif rule == "given":
            out[name] = v
        else:
            out[name] = jmath.add(v, more[name])
    return out


def merged(w, d, found, state, groups, pairs):
    """The tick's accumulators (reduce) of the rows' own records and of every hit's (hits(), on the
    phase's found state). With the static hit_chunk None, the hits' records are made for every pair
    of rows and characters and reduced with the rows' own. Else the stuns' gap keys of the whole
    tick are found first (stun_gaps), from the same hits() on every pair, which the compiler takes
    for the stun's records alone, and the pairs that hit are reduced hit_chunk at a time (chunks),
    and with them, where the static own_gathered is set, the rows' own records that are set (each
    own group flattened into one stream: own_stream); else the own records are reduced at once."""
    H = w.hit_chunk
    every = lambda: hits(w, d, found, *(pairs[k] for k in PAIR_FIELDS), on=1)
    if H is None:
        return reduce(w, state, groups + every())
    gaps = stun_gaps(w, state, groups + every())
    named = streams(w, d, found, groups, pairs)
    base = [] if any(name == "own records" for name, _, _ in named) else groups
    return chunks(w, state, reduce(w, state, base, gaps), [(flat, made) for _, flat, made in named], H, gaps)


def streams(w, d, found, groups, pairs):
    """Phase 6's streams of the loop (chunks), by name: "hits", every pair of rows and characters
    (its records made by hits() on the phase's found state), and "own records", the rows' own
    groups (own_stream), where the static own_gathered is set and there are any; each (name, flat,
    made). The one list merged loops over and set_counts counts."""
    flat = {k: v.reshape(-1) for k, v in pairs.items()}
    out = [("hits", flat, lambda g: hits(w, d, found, *(g[k] for k in PAIR_FIELDS), on=None))]
    if w.own_gathered and groups:
        out.append(("own records",) + own_stream(groups))
    return out


def set_counts(w, d, found):
    """Each stream's set entries (streams) on the state phase 6 finds (step.to_pool): {name: count},
    what the loop's turns are taken from (chunks: the most of them over H). For a test that judges
    which of the loop's turns its run compared; the tick itself never calls it."""
    _, groups, pairs, _ = decide(w, d, found)
    return {name: jnp.sum(flat["hit"].astype(I32)) for name, flat, _ in streams(w, d, found, groups, pairs)}


def own_stream(groups):
    """The rows' own record groups as one stream of chunks: (their records flattened, {field: [N]}
    with "hit" for ok, and the maker of a chunk's records, of the groups' kinds together). Each group
    names its own targets (records' on None); a group along a target axis is refused, since its
    records are not one a target: such a group is put in a stream of its own, or reduced at once,
    by name, where it is made."""
    for g in groups:
        if g["on"] is not None:
            raise core.Refused("an own record group along a target axis (shape %s, kinds %s): give it a stream of its "
                               "own, or reduce it at once, by name (pool.own_stream)"
                               % (tuple(g["kind"].shape), sorted(g["kinds"]) if g["kinds"] is not None else "any"))
    flat = {f: jnp.concatenate([g[f].reshape(-1) for g in groups]) for f in FIELDS}
    flat["hit"] = jnp.concatenate([g["ok"].reshape(-1) for g in groups])
    kinds = None if any(g["kinds"] is None for g in groups) else frozenset().union(*(g["kinds"] for g in groups))
    made = lambda c: [records(c["kind"], c["src"], c["dst"], c["key"], c["a"], c["b"], c["c"], c["n"], c["hit"], kinds=kinds)]
    return flat, made


def chunks(w, state, acc, streams, H, gaps):
    """acc combined with the records of the streams' entries whose "hit" is set: each stream a
    (flat {field: [N]}, made), its set entries gathered in their order H at a time; one
    lax.while_loop takes H of every stream a turn, as many turns as the stream of the most set
    entries needs (none where none is set), each turn's records made (made(chunk) gives their
    groups), reduced on the tick's stun gap keys (gaps, stun_gaps) and combined (combine). A chunk
    past a stream's last set entry repeats its last entry with its "hit" cleared. The loop starts
    from acc computed at run time (computed_start)."""
    ranked = []
    for flat, made in streams:
        rank = jnp.cumsum(flat["hit"].astype(I32))
        ranked.append((flat, made, rank, rank[-1], rank.shape[0] - 1))
    turns = jnp.max(jnp.stack([jmath.ceil_div(total, H) for _, _, _, total, _ in ranked]))

    def chunk(carry):
        j, acc = carry
        want = j * H + jnp.arange(1, H + 1, dtype=I32)                                   # the ranks this turn takes
        made_here = []
        for flat, made, rank, total, last in ranked:
            at = jnp.minimum(jnp.sum((rank[None, :] < want[:, None]).astype(I32), axis=1), last)
            g = {k: v[at] for k, v in flat.items()}
            g["hit"] = g["hit"] & (want <= total)
            made_here += made(g)
        return j + 1, combine(acc, reduce(w, state, made_here, gaps))

    return lax.while_loop(lambda carry: carry[0] < turns, chunk, (jnp.int32(0), computed_start(acc, state["tick"])))[1]


def computed_start(start, witness):
    """A loop's starting values, made at run time: the same tree, each leaf plus a zero the compiler
    cannot see, by an expression of its own. For a loop that starts from constants.

    A loop writes its carry in place. A card's compiler folds equal constant arrays into one, which
    no loop may write over, and so copies it once for every array the loop starts with, each copy a
    launch of its own, every time the loop is entered: 59 a tick for the merge's accumulators. An
    array computed for the loop is taken over as it is. One zero shared by all would make equal
    expressions, which are folded again, so each leaf takes the zero times a number of its own.

    The witness is a whole number that is never negative (the tick, as jmath.float_zero's): a
    negative one would change the values, not only the speed. With such a witness the zero is exact and
    the values are start's whatever a compiler makes of this, so that only the speed rests on the
    compiler. A leaf that is no whole number is refused, since it has no such zero here (notes/jax-speed.md,
    *The merge's loop started from computed values*)."""
    leaves, tree = jax.tree_util.tree_flatten(start)
    leaves = [jnp.asarray(v) for v in leaves]
    for v in leaves:
        if v.dtype.kind not in "iu":
            raise core.Refused("a loop's starting value of type %s has no run-time zero (pool.computed_start)" % v.dtype)
    zero = jnp.minimum(witness, 0)
    return jax.tree_util.tree_unflatten(tree, [v + (zero * (i + 1)).astype(v.dtype) for i, v in enumerate(leaves)])


#: A hit pair's fields, in hits()'s order of its arguments.
PAIR_FIELDS = ("row", "ability", "src", "dst", "ox", "oy", "sub", "n", "hit", "weapon")


def finish(w, d, state, acc):
    """Each character finished from its accumulators (reduce): (state, bits [characters])."""
    placed = rules(w)
    out = dict(state)
    M = lambda name: w("Merge." + name)
    bal = w.settings["balance"]
    C = state["present"].shape[0]
    alive = state["alive"] != 0
    bits = jnp.zeros(C, I32)
    bit = lambda name: jmath.shl(1, M("BIT_" + name))

    # Sums: damage to its target and its source, and its last hitter by the largest key
    for name, v in (("dmgIn", acc["hurt"]), ("dmgTakenTotal", acc["hurt"]), ("dmgOut", acc["dealt"]),
                    ("dmgDealtTotal", acc["dealt"])):
        step.put(w, out, name, jmath.add(state[name], v))
    step.put(w, out, "lastHitBy", jnp.where(acc["win DAMAGE key"] >= 0, acc["win DAMAGE src"], state["lastHitBy"]))
    for name, field in placed["SUM"].items():
        if field is not None:
            step.put(w, out, field, jmath.add(state[field], acc["sum " + name]))

    # The lock, and the gap a landed stun sets
    for name in placed["FIRST"]:
        step.put(w, out, "hitStunGap", jnp.where(acc["stun sets " + name] > 0, acc["stun gap " + name], state["hitStunGap"]))
    most = acc["lock"]
    step.put(w, out, "lockTicks", jnp.where(most > state["lockTicks"], most, state["lockTicks"]))

    # Maxima first, each clamped once; then the current values, to the floor and the new maximum
    current = set(placed["CURRENT"])                       # each current value has its maximum
    for name, (top, figure) in placed["MAXIMUM"].items():
        now = placed["CURRENT"][figure]
        reach_max, reach_cur = acc["reached " + name] > 0, acc["reached " + figure] > 0
        max_up, max_down = acc["up " + name], acc["down " + name]
        free = acc["up " + figure]
        cur_up = free + acc["lifts " + name]
        cur_down = acc["down " + figure] + max_down
        m, v = state[top], state[now]
        new_max = jnp.where(reach_max, jnp.clip(m + max_up + max_down, 0, bal["MAX_SKILL"]), m)
        bits = bits | jnp.where(reach_max & ((m + max_up > bal["MAX_SKILL"]) | (m + max_down < 0)), bit("MAXIMUM"), 0)
        floor = jnp.where(alive & (now == "health"), 1, 0)
        reach = reach_max | reach_cur
        nxt = jnp.maximum(floor, jnp.minimum(new_max, v + cur_up + cur_down))
        bits = bits | jnp.where(reach & ((free > m - v) | (v + cur_down < floor)), bit("CURRENT"), 0)
        step.put(w, out, top, jnp.where(reach, new_max, m))
        step.put(w, out, now, jnp.where(reach, nxt, v))
        current.discard(figure)
    if current:
        raise core.Refused("a current value with no maximum: %s" % sorted(current))

    # Floored at 0
    for name, (field, flag) in placed["FLOORED"].items():
        rise, fall = acc["up " + name], acc["down " + name]
        v = state[field]
        changed = (rise != 0) | (fall != 0)
        step.put(w, out, field, jnp.where(changed, jnp.maximum(0, v + rise + fall), v))
        bits = bits | jnp.where(changed & (v + fall < 0), bit(flag), 0)

    # One winner each, taken whole (a teleport's below, with the drift's walk)
    for name, writes in placed["WINNER"].items():
        if writes is None:
            continue
        has = acc["win %s key" % name] >= 0
        won = {f: acc["win %s %s" % (name, f)] for f in ("a", "b", "c", "src")}
        if any(value in ("hx", "hy") for _, value in writes):       # a throw's heading, its winner's alone
            won["hx"], won["hy"] = heading(w, won["a"], won["b"])
        for field, value in writes:
            v = won[value] if isinstance(value, str) else value
            step.put(w, out, field, jnp.where(has, v, state[field]))

    # A teleport's winner puts its character on its place, over every drift on it
    drifts = acc["drifts"]
    moved = acc["win TELEPORT key"] >= 0
    bits = bits | jnp.where(moved & (drifts > 0), bit("TELEPORT"), 0)
    for field, v in (("posX", acc["win TELEPORT a"]), ("posY", acc["win TELEPORT b"])):
        step.put(w, out, field, jnp.where(moved, step.fixed(w, v), out[field]))
    out = step.placed(w, d, out, moved)
    bits, out = walk(w, d, out, bits, acc, ~moved & (drifts > 0))
    return out, bits


def walk(w, d, out, bits, acc, walking):
    """The drifts' walk, a pixel a turn (Merge.walk): turn k moves by the mean of the headings of
    the rows longer than k, in the position's fixed point, so as far in every direction. x is tested
    first and then y from the new x, so a character pinned against a wall slides along it. Each
    turn's rows and their sums the reduction made before the walk; the turns are written out to the
    content's longest (Bounds.driftSteps),
    and a turn past a character's own longest row, which no row is, moves it nowhere."""
    M = lambda name: w("Merge." + name)
    bits = bits | jnp.where(walking & ((acc["drifts"] > 1) | (acc["drift pulses"] > 0)), jmath.shl(1, M("BIT_DRIFT")), 0)
    x, y = out["posX"], out["posY"]
    for k in range(core.bound(w, "drift_steps")):
        rows = acc["drift rows %d" % k]
        nx, ny = (at + jmath.div(acc["drift %s %d" % (axis, k)], rows) for axis, at in (("x", x), ("y", y)))
        turn = walking & (rows > 0)
        x = jnp.where(turn & step.walkable(w, d, step.pixel(w, nx), step.pixel(w, y)), nx, x)
        y = jnp.where(turn & step.walkable(w, d, step.pixel(w, x), step.pixel(w, ny)), ny, y)
    out = dict(out)
    step.put(w, out, "posX", x)
    step.put(w, out, "posY", y)
    return bits, out


def clear_rows(w, state, which):
    """The rows `which` holds returned to the state they had before anybody used them."""
    out = dict(state)
    for name, empty in (("abActive", 0), ("abNumber", -1), ("abSrc", -1), ("abDst", -1), ("abRemaining", 0),
                        ("abAccumMs", 0), ("abTargetX", 0), ("abTargetY", 0), ("abStacks", 0), ("abPhase", 0),
                        ("abPosX", 0), ("abPosY", 0), ("abDirX", 0), ("abDirY", 0), ("abHValue", 0), ("abSValue", 0),
                        ("abIValue", 0), ("abMValue", 0)):
        step.put(w, out, name, jnp.where(which, empty, state[name]))
    out["abHitMask"] = jnp.where(which[:, None], False, state["abHitMask"])
    return out


def phase(w, d, state):
    """Phase 6: every row decides, the records merge, the rows that ended are cleared: (state, bits)."""
    decided, groups, pairs, ended = decide(w, d, state)
    out, bits = finish(w, d, decided, merged(w, d, state, decided, groups, pairs))
    return clear_rows(w, out, ended), bits
