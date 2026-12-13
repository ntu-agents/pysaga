"""Progression's orders: a learn, a place and a clear on the bar, and a skill point spent.

Each is an agent's action of the order block's economy (World.applyOrder): a learn of a row's next
ability, which is put up in the bar's first free slot (World.learn: learnAbility, then place); a
place of a row's deepest learned (place); a clear of a slot (clearSlot); a point spent on health,
strength or intelligence (spendSkillPoint). Each writes its own character's fields alone and takes
no pool row, so each is judged on the state the block found, its own character as the slot's own
orders left it, which is the same: one order a slot a tick. A spend writes its figures directly,
before the block's merge, as the game's does: a cast's start effects write their caster alone
(World.emitStart), so nothing of another slot meets them in the block.

A world without progression runs none of it (step.orders asks the scenario's static setting).
"""
import jax.numpy as jnp

from . import gates, step

I32 = jnp.int32


def place(w, hotbar, number, on):
    """The bar with each character's `number` put up where `on` (World.place), and the slot it is
    in: where it is already up, that slot, the bar unchanged; where the number is none (-1) or no
    slot is free, -1 and unchanged; else the first free slot, which it takes. hotbar [capacity,
    slots], number and on [capacity]: (bar, slot)."""
    held = hotbar == number[:, None]
    up = held.any(axis=1)
    free = hotbar < 0
    first = jnp.argmax(free, axis=1).astype(I32)
    put = on & (number >= 0) & ~up & free.any(axis=1)
    slots = jnp.arange(hotbar.shape[1], dtype=I32)[None, :]
    slot = jnp.where(number < 0, -1, jnp.where(up, jnp.argmax(held, axis=1).astype(I32),
                                               jnp.where(free.any(axis=1), first, -1)))
    return jnp.where(put[:, None] & (slots == first[:, None]), number[:, None], hotbar), slot


def orders(w, out, state, order, index):
    """The order block's learns, places, clears and spends: the state with them applied.

    order is whether each character's action is an order of a present player; index is the action
    less the economy's first (Actions.learnFirst), so each block reads its own range of it. Judged
    on `state`, the block's found state; written into `out`, whose other characters keep what the
    block's earlier parts wrote there (a slot's own fields are written by its one order alone).
    """
    k = lambda name: w("Actions." + name)
    rows, stats = k("LEARN_ROWS"), k("STATS")
    me = jnp.arange(state["present"].shape[0], dtype=I32)
    hotbar = state["hotbar"]
    slots = hotbar.shape[1]

    def block(first, size):
        on = order & (index >= k(first)) & (index < k(first) + size)
        return on, jnp.clip(index - k(first), 0, size - 1)

    learning, row = block("ECON_LEARN", rows)
    placing, place_row = block("ECON_PLACE", rows)
    clearing, slot = block("ECON_CLEAR", slots)
    spending, stat = block("ECON_SPEND", stats)

    # A learn: the row's next, if it may be learned now; paid, the row one deeper, the element
    # committed where the character had none and the ability has one, then put up
    learned = learning & gates.can_learn(w, state)[me, row]
    number = gates.next_in_row(w, state)[me, row]
    _, ab = gates.ability_row(w, number)
    neutral = w("Categories.NEUTRAL")
    step.put(w, out, "abilityPoints", jnp.where(learned, state["abilityPoints"] - ab["cost"], out["abilityPoints"]))
    deeper = learned[:, None] & (jnp.arange(state["rowDepth"].shape[1], dtype=I32)[None, :] == row[:, None])
    step.put(w, out, "rowDepth", jnp.where(learned[:, None], state["rowDepth"] + deeper, out["rowDepth"]))
    commits = learned & (state["category"] == neutral) & (ab["category"] != neutral)
    step.put(w, out, "category", jnp.where(commits, ab["category"], out["category"]))

    # The bar: a learn's ability or a place's row's deepest put up, or a slot cleared
    bar, _ = place(w, hotbar, number, learned)
    bar, _ = place(w, bar, gates.deepest_learned(w, state)[me, place_row], placing)
    cleared = clearing[:, None] & (jnp.arange(slots, dtype=I32)[None, :] == slot[:, None])
    barred = (learned | placing | clearing)[:, None]
    step.put(w, out, "hotbar", jnp.where(barred, jnp.where(cleared, -1, bar), out["hotbar"]))

    # A spend: present with a point, the figure's maximum and its current raised by its step,
    # each held to [0, MAX_SKILL] (World.clampSkill); a dead character's health too (the game's)
    b = w.settings["balance"]
    spent = spending & (state["present"] != 0) & (state["skillPoints"] > 0)
    for k_, (most, now, inc) in enumerate((("maxHealth", "health", "MAX_HEALTH_INC"),
                                           ("maxStrength", "strength", "MAX_STRENGTH_INC"),
                                           ("maxIntelligence", "intelligence", "MAX_INTELLIGENCE_INC"))):
        on = spent & (stat == k_)
        for name in (most, now):
            raised = jnp.clip(state[name].astype(I32) + b[inc], 0, b["MAX_SKILL"])
            step.put(w, out, name, jnp.where(on, raised, out[name]))
    step.put(w, out, "skillPoints", jnp.where(spent, state["skillPoints"] - 1, out["skillPoints"]))
    return out
