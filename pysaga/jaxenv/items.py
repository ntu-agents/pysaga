"""The items whose use is no op of the merge: a full heal, experience, and a death (DEC_KILLS).

Each is written into its user at once, in the order block, as the game's applyItem writes it; the
items that are an op (a heal, a stat) are the pool's (pool.use_item emits them), and a timed item
runs in a pool row.
"""
import jax.numpy as jnp

from . import core, step

I32 = jnp.int32

def untimed(w, d, state, using, number):
    """The full heals, experience and deaths of the items used where `using` holds (each already
    judged usable): (state, which of them were these kinds, None where no world can hold one, so
    nothing is computed). number [capacity] the item each uses.

    A full heal sets health to its maximum. Experience is the item's value, scaled by the weapon in
    hand's bonus (step.bonus), gained with every level it reaches (step.gain). DEC_KILLS: its user
    dies crediting nobody (its last hitter cleared, then the death's own writes) and loses a kill
    where it has one.
    """
    out = dict(state)
    # A kind no world of the export can hold computes nothing (core.item_kinds, a static choice)
    held = [name for name in ("FULL_HEAL", "EXPERIENCE", "DEC_KILLS") if name in w.item_kinds]
    if not held:
        return out, None
    C = state["present"].shape[0]
    me = jnp.arange(C, dtype=I32)
    items = core.table(w, "items")
    k = jnp.clip(number, 0, core.rows(w, "items") - 1)
    kind = items["kind"][k]
    of = lambda name: using & (kind == w("items.kind." + name))
    written = jnp.zeros_like(using)
    if "FULL_HEAL" in held:
        heal = of("FULL_HEAL")
        step.put(w, out, "health", jnp.where(heal, state["maxHealth"], state["health"]))
        written = written | heal
    if "EXPERIENCE" in held:
        exp = of("EXPERIENCE")
        player = state["kind"] == 0
        out = step.gain(w, out, jnp.where(exp & player, step.bonus(w, state, me, items["value"][k]), 0))
        written = written | exp
    if "DEC_KILLS" in held:
        dies = of("DEC_KILLS")
        out = step.die(w, d, out, dies)
        step.put(w, out, "lastHitBy", jnp.where(dies, -1, out["lastHitBy"]))
        step.put(w, out, "kills", jnp.where(dies & (state["kills"] > 0), state["kills"] - 1, out["kills"]))
        written = written | dies
    return out, written

