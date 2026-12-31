"""The game's gates: who is whose enemy, and whether a character may cast or use an item now.

One door each, which every part of the package that asks the question passes: the reward's sides,
the action mask and the step's orders.
"""
import jax.numpy as jnp

from . import core, jmath, sight, step

I32 = jnp.int32


def hostile(src_team, src_monster, src_party, dst_team, dst_monster, dst_party):
    """Whether the destination is the source's enemy, by the game's one rule.

    Two monsters are never enemies; two players of no team in one party are not; otherwise a
    character of no team is everybody's enemy, and one of a team is the other teams' enemy.
    src_monster and dst_monster are flags (bool): an int kind's ~ is not its negation (~2 is -3,
    true), so another type is refused as the program is traced, at no cost to the program.

    Written as who is no enemy, negated once at its end. With each of the three negated by itself the
    compiler of JAX 0.12.1 ended the process on a processor with AVX-512, for five to eight characters
    and eight rows or more (notes/known-defects.md, *A compiler's abort on the friends' mask*).
    """
    for name, flag in (("src_monster", src_monster), ("dst_monster", dst_monster)):
        kind = jnp.result_type(flag)                     # its type, known as it is traced: no array's truth
        if kind != jnp.bool_:
            raise TypeError("gates.hostile: %s is %s, not a flag (bool): pass kind != 0" % (name, kind))
    both_monsters = src_monster & dst_monster
    party = ~(src_monster | dst_monster) & (src_team == 0) & (dst_team == 0) & (src_party != 0) & (src_party == dst_party)
    return ~(both_monsters | party | ((dst_team != 0) & (dst_team == src_team)))


def offends(state, src, dst):
    """Whether character dst is character src's enemy as the state stands (hostile on their team,
    monster and party), src and dst rows of any shapes that broadcast."""
    team, party, monster = state["team"], state["party"], state["kind"] != 0
    return hostile(team[src], monster[src], party[src], team[dst], monster[dst], party[dst])


def sides(state, agents):
    """Each agent's side as the state stands, numbered from 0 in the order sides first appear, and how many.

    Agents i and j share a side where neither is the other's enemy; each takes the side of the
    first earlier agent it is friends with, as the game groups them. Written out over the agents.
    """
    side, count = [], jnp.int32(0)
    for i in range(agents):
        found, mine = jnp.bool_(False), jnp.int32(-1)
        for j in range(i):
            friends = ~offends(state, i, j) & ~found
            mine = jnp.where(friends, side[j], mine)
            found = found | friends
        side.append(jnp.where(found, mine, count))
        count = jnp.where(found, count, count + 1)
    return jnp.stack(side), count


# ---- Whether a character may cast or use an item: the order block's judgement ----
#
# Each is judged on the state the order block found and writes nothing, so every order of a tick
# is judged alike, whatever the slot order; the pool's free rows are asked apart. The action
# mask and the order block both ask here. Every argument naming a character, an ability or a
# target is an int32 array, and they broadcast: one call judges every character, or every
# character against every target. An ability is its table's row; -1 is none.

def ability_row(w, ability):
    """The ability table's columns at each number, and whether the number names a row present."""
    table = core.table(w, "abilities")
    rows = core.rows(w, "abilities")
    known = (ability >= 0) & (ability < rows)
    n = jnp.clip(ability, 0, rows - 1)
    row = {c: v[n] for c, v in table.items()}
    return known & (row["present"] != 0), row


def needs_target(w, ability):
    """Whether the ability is aimed at a character: a point, a shot, a blink."""
    template = ability_row(w, ability)[1]["template"]
    return ((template == w("AbilityDef.TEMPLATE_POINT")) | (template == w("AbilityDef.TEMPLATE_UNIVERSAL"))
            | (template == w("AbilityDef.TEMPLATE_EFFECT")))


def buff_running(w, state, i, ability):
    """Whether one of i's own running rows keeps the ability from being cast: it is of the ability's
    template, type, category and row of the table, and the ability runs one at a time (`alone`)."""
    i, ability = jnp.broadcast_arrays(jnp.asarray(i, I32), jnp.asarray(ability, I32))
    _, d = ability_row(w, ability)
    number = state["abNumber"]                                                   # [pool]
    present, r = ability_row(w, number)
    mine = (state["abActive"] != 0) & (number >= 0) & present                    # [pool]
    same = mine & (state["abSrc"] == i[..., None])
    for c in ("template", "type", "category", "posY"):
        same = same & (r[c] == d[c][..., None])
    return (d["alone"] != 0) & same.any(axis=-1)


def has_timed_item(w, state, i):
    """Whether a timed item of i's is running: a row of its own whose number marks an item (the
    game's mark and below)."""
    i = jnp.asarray(i, I32)
    rows = (state["abActive"] != 0) & (state["abNumber"] <= w("World.ITEM_MARK"))
    return (rows & (state["abSrc"] == i[..., None])).any(axis=-1)


def guards(state):
    """Who is protected after a return, [characters]: no offensive ability reaches them."""
    return state["guardTicks"] > 0


def _side_allows(w, state, ability, src, dst):
    """Whether src's ability is one for dst's side (World.sideAllows), and whether it is offensive: an
    enemy for an offensive one, a friend or itself for a defensive one, anyone but itself otherwise,
    unless it casts on itself."""
    ability, src, dst = jnp.broadcast_arrays(*(jnp.asarray(x, I32) for x in (ability, src, dst)))
    _, d = ability_row(w, ability)
    enemy = offends(state, src, dst)
    own = src == dst
    self_cast = d["template"] == w("AbilityDef.TEMPLATE_LOADING")
    offensive = d["targeting"] == w("AbilityDef.TARGET_OFFENSIVE")
    return jnp.where(offensive, ~own & enemy,
                     jnp.where(d["targeting"] == w("AbilityDef.TARGET_DEFENSIVE"), own | ~enemy, ~own | self_cast)), offensive


def legal_target(w, state, ability, src, dst):
    """Whether dst may be aimed at by src's ability: visible, of a side the ability is for, and, for
    an offensive one, not protected by a return. Whom an ability may find at all is read once a pair:
    the row of the visible or, for an offensive one, of those no return protects."""
    ability, src, dst = jnp.broadcast_arrays(*(jnp.asarray(x, I32) for x in (ability, src, dst)))
    by, offensive = _side_allows(w, state, ability, src, dst)
    shown = state["visible"] != 0
    return jnp.stack([shown, shown & ~guards(state)])[offensive.astype(I32), dst] & by


def sight_of(w, d, state):
    """Who sees whom: whether each character's pixel has a clear line to each character's,
    [capacity, capacity], [observer, target]. The characters' march of a state: it is computed once
    a state (by FACTS' owners: encode.facts, step.tick_bits, pool.decide) and handed to everything
    that asks of that state (the observation, the mask, a cast's reach), none of which marches it
    again. Phase 0 marches its monsters' lines on a state of its own (npcs.sight_from), and a cast's
    place and a shop are marched to by their own (encode.cast_sight, shop.in_reach): check_jaxenv's
    SIGHT_CALLERS names the four, and each that ports World.sees has its own row."""
    cap = w.capacity
    x, y = step.pixel(w, state["posX"]), step.pixel(w, state["posY"])
    i, j = jnp.arange(cap)[:, None], jnp.arange(cap)[None, :]
    i, j = jnp.broadcast_arrays(i, j)
    return sight.line_of_sight(w, d, x[i], y[i], x[j], y[j])


def _refusals(w, state, seen, i, ability, target, reach, lock_ahead):
    """Why i may not cast the ability at the target on this state, the pool aside: [(the refusal's
    name, where it holds)] in the order the game names them (World.castRefusal). The one list of
    what a cast asks: castable is that none holds, cast_refusal the first that does."""
    cap = w.capacity
    me = jnp.clip(i, 0, cap - 1)
    known, row = ability_row(w, ability)
    aims = needs_target(w, ability)
    t = jnp.clip(target, 0, cap - 1)
    there = (target >= 0) & (target < cap) & (state["present"][t] != 0) & (state["alive"][t] != 0) & (state["visible"][t] != 0)
    sides, offensive = _side_allows(w, state, ability, me, t)
    x, y = step.pixel(w, state["posX"]), step.pixel(w, state["posY"])
    measured = (("TOO_FAR", aims & ~jmath.within(x[me], y[me], x[t], y[t], row["maxDistance"])),
                ("NO_VIEW", aims & ~seen[me, t])) if reach else ()
    on_itself = (row["template"] == w("AbilityDef.TEMPLATE_UNIVERSAL")) & (x[me] == x[t]) & (y[me] == y[t])
    return (("NONE", ~known | (row["supported"] == 0)),
            ("RUNNING", buff_running(w, state, me, ability)),
            ("NO_AIM", aims & ~there),
            ("NOT_LEGAL", aims & ~sides),
            ("GUARDED", aims & offensive & guards(state)[t]), *measured,
            ("ABSENT", (state["present"][me] == 0) | (state["alive"][me] == 0)),
            ("BUSY", (state["lockTicks"][me] > lock_ahead) | (state["kbRemaining"][me] > 0)),
            ("COOLDOWN", state["abCooldown"][me] > 0),
            ("POINT_BLANK", aims & on_itself))


def castable(w, d, state, seen, i, ability, target, reach=True, lock_ahead=0):
    """Whether i may cast the ability at the target (-1 none) on this state, the pool aside.

    Present and alive; not busy (a lock longer than lock_ahead, a throw, a cooldown); a supported
    ability; its buff not running. One aimed at a character needs a target present, alive and
    legal, within its reach and in sight where reach is measured (a static choice: False for a
    cast whose reach was settled when it was issued), and a shot one not on its caster's pixel.
    seen is the state's sight (gates.sight_of).
    """
    i, ability, target = jnp.broadcast_arrays(*(jnp.asarray(x, I32) for x in (i, ability, target)))
    ok = jnp.ones(i.shape, bool)
    for _, holds in _refusals(w, state, seen, i, ability, target, reach, lock_ahead):
        ok = ok & ~holds
    return ok


def cast_refusal(w, state, seen, i, ability, target):
    """Why i could not cast the ability at the target (-1 none) now, measured in full, as the game's
    code (constants.World.CAST_*): the first refusal that holds, CAST_OK where none does."""
    i, ability, target = jnp.broadcast_arrays(*(jnp.asarray(x, I32) for x in (i, ability, target)))
    why = jnp.full(i.shape, w("World.CAST_OK"), I32)
    for name, holds in reversed(_refusals(w, state, seen, i, ability, target, True, 0)):
        why = jnp.where(holds, w("World.CAST_" + name), why)
    return why


def timed(w, number):
    """Whether the item of this number is timed: it runs in a pool row."""
    rows = core.rows(w, "items")
    kind = core.table(w, "items")["kind"][jnp.clip(number, 0, rows - 1)]
    return kind == w("items.kind.TIMED")


def usable(w, d, state):
    """Whether each character may use the item in each bag slot, the pool aside: [capacity, bag].

    Present and alive, a supported item in the slot, and a timed one not while one of its own runs.
    The item's number is the bag's.
    """
    bag = state["bag"]                                                           # [capacity, bag]
    rows = core.rows(w, "items")
    items = core.table(w, "items")
    n = jnp.clip(bag, 0, rows - 1)
    held = (bag >= 0) & (bag < rows) & (items["present"][n] != 0) & (items["supported"][n] != 0)
    living = (state["present"] != 0) & (state["alive"] != 0)
    waits = timed(w, bag) & has_timed_item(w, state, jnp.arange(w.capacity))[:, None]
    return living[:, None] & held & ~waits


# ---- Progression: what a character may learn, and what its own rows lend it ----
#
# The rule of learning is one function (learnable), which the order block's learn and the mask's
# learn block both ask, as the game's canLearnAbility is asked by a player's learn and an agent's.
# A requirement is held against the own stats: a maximum less what the character's own running
# rows lend it (lent), so a buff's or a potion's share never passes one.
def ability_tree(w):
    """The ability at each type, row and depth of the tree, [types, rows, depth] as int32, -1
    where none (AbilityTable.abilityAt): built from the ability table in its order, as the game
    builds it, a later ability taking a cell an earlier one held, a universal one in every type's
    tree. A row is the ability's element's rows plus its own (posY), its depth its place (posX).
    Content, so a constant of the program."""
    t = w.tables["abilities"]
    types, rows, deep = w("Combat.TYPE_UNIVERSAL"), w("AbilityTable.ROWS"), w("AbilityTable.MAX_DEPTH")
    per = w("AbilityTable.ROWS_PER_CATEGORY")
    cells = [(ty, int(c) * per + int(y), int(x), int(number))
             for number, present, c, y, x, kind in zip(t["number"], t["present"], t["category"], t["posY"], t["posX"], t["type"])
             for ty in range(types)
             if int(present) != 0 and 0 <= int(c) * per + int(y) < rows and 0 <= int(x) < deep and int(kind) in (ty, types)]
    tree = [[[-1] * deep for _ in range(rows)] for _ in range(types)]
    for ty, row, depth, number in cells:                    # in the table's order: a later one takes the cell
        tree[ty][row][depth] = number
    return jnp.asarray(tree, I32)


def tree_at(w, kind, row, depth):
    """The tree's ability at a type, a row and a depth, broadcast, -1 outside it (abilityAt)."""
    tree = ability_tree(w)
    kind, row, depth = jnp.broadcast_arrays(jnp.asarray(kind, I32), jnp.asarray(row, I32), jnp.asarray(depth, I32))
    inside = ((kind >= 0) & (kind < tree.shape[0]) & (row >= 0) & (row < tree.shape[1])
              & (depth >= 0) & (depth < tree.shape[2]))
    at = tree[jnp.clip(kind, 0, tree.shape[0] - 1), jnp.clip(row, 0, tree.shape[1] - 1), jnp.clip(depth, 0, tree.shape[2] - 1)]
    return jnp.where(inside, at, -1)


def next_in_row(w, state):
    """Each character's row's next ability, the one a learn of the row takes, or -1 where none is
    left: [capacity, rows] (World.nextInRow)."""
    rows = w("AbilityTable.ROWS")
    return tree_at(w, state["type"][:, None], jnp.arange(rows, dtype=I32)[None, :], state["rowDepth"][:, :rows])


def deepest_learned(w, state):
    """Each character's row's deepest ability learned, the one a place of the row puts up, or -1
    where none is: [capacity, rows] (World.deepestLearned)."""
    rows = w("AbilityTable.ROWS")
    depth = state["rowDepth"][:, :rows]
    at = tree_at(w, state["type"][:, None], jnp.arange(rows, dtype=I32)[None, :], depth - 1)
    return jnp.where(depth > 0, at, -1)


def lent(w, state):
    """What each character's own running rows lend its maximum strength and intelligence, (strength,
    intelligence), each [capacity] (World.lent): every row of its own its grant as kept on the row
    (a buff's or a timed item's share, negative where one takes), and a channel (LOADING) its
    stacks times each of its target ops' amounts of that maximum, a whole number of its hundredths.
    Another's rows and ended ones lend nothing."""
    number = state["abNumber"]                                                   # [pool]
    known, ab = ability_row(w, number)
    ops = core.table(w, "ability_ops")
    n = jnp.clip(number, 0, core.rows(w, "abilities") - 1)
    slot, kind, a100, count = ops["opSlot"][n], ops["opKind"][n], ops["opA100"][n], ops["count"][n]   # [pool, most]
    target = (jnp.arange(kind.shape[-1]) < count[..., None]) & (slot == w("AbilityOps.SLOT_ABILITY"))
    channel = known & (ab["template"] == w("AbilityDef.TEMPLATE_LOADING"))
    me = jnp.arange(state["present"].shape[0], dtype=I32)
    mine = (state["abActive"] != 0)[None, :] & (state["abSrc"][None, :] == me[:, None])   # [capacity, pool]
    out = []
    for kept, op in (("abSValue", "AbilityOps.MAX_STRENGTH"), ("abIValue", "AbilityOps.MAX_INTELLIGENCE")):
        each = jnp.where(target & (kind == w(op)), jmath.div(a100, 100), 0).sum(axis=-1)
        row = state[kept].astype(I32) + jnp.where(channel, state["abStacks"].astype(I32) * each, 0)
        out.append(jnp.where(mine, row[None, :], 0).sum(axis=-1))
    return out[0], out[1]


def own_stats(w, state):
    """Each character's own strength and intelligence, the ones a requirement is held against
    (World.ownStrength, ownIntelligence): its maxima less what its own rows lend (lent). (strength,
    intelligence), each [capacity]."""
    lent_s, lent_i = lent(w, state)
    return state["maxStrength"].astype(I32) - lent_s, state["maxIntelligence"].astype(I32) - lent_i


def learnable(w, cost, min_strength, min_intelligence, category, next_, points, own_strength, own_intelligence, committed):
    """THE RULE OF LEARNING (World.learnable, learnAll off): the ability is its row's next, the
    points pay for it, the own stats meet its minimums, and its element is neutral or the
    character's, or the character is not yet committed. Broadcast."""
    neutral = w("Categories.NEUTRAL")
    return (next_ & (points >= cost) & (own_strength >= min_strength) & (own_intelligence >= min_intelligence)
            & ((category == neutral) | (committed == neutral) | (committed == category)))


def can_learn(w, state):
    """Whether each character may learn each row's next now, [capacity, rows] (World.canLearn):
    present, a next left in the row, and learnable with the state's own figures."""
    nxt = next_in_row(w, state)
    known, ab = ability_row(w, nxt)
    own_s, own_i = own_stats(w, state)
    ok = learnable(w, ab["cost"], ab["minStrength"], ab["minIntelligence"], ab["category"], nxt >= 0,
                   state["abilityPoints"][:, None], own_s[:, None], own_i[:, None], state["category"][:, None])
    return (state["present"] != 0)[:, None] & known & ok
