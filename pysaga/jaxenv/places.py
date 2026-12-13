"""An ability's place among the 32 a character can show: the one rule a cast and a hotbar slot share.

Rows 0-3 are the neutral rows, rows 4-7 those of the character's own element, four places each. An
ability of the other character type, of another element, or outside the tree's four by four has no
place (-1): it can be held or cast, and is then simply not shown. A cast running in the pool
(encode.casts) and a slot of the own hotbar (obsfields, the table's place encoding) are named by
it alike, as a place's row of eight and its tier of four, 0 for none.
"""
import jax.numpy as jnp

from . import core, jmath


def spell_of(k, d, ctype, ccat):
    """The place of ability d (its table's columns, already gathered) held by a character of type
    ctype and element ccat, or -1."""
    fits = (d["type"] == ctype) | (d["type"] == k("Combat.TYPE_UNIVERSAL"))
    inside = (d["posY"] >= 0) & (d["posY"] <= 3) & (d["posX"] >= 0) & (d["posX"] <= 3)
    neutral = d["category"] == k("Categories.NEUTRAL")
    own = d["category"] == ccat
    row8 = jnp.where(neutral, d["posY"], 4 + d["posY"])
    return jnp.where(fits & inside & (neutral | own), row8 * k("ObsLayout.SPELL_PLACES") + d["posX"], -1)


def row_of(k, spell):
    """A place's row of eight, 1 to 8: 0 for none."""
    return jnp.where(spell < 0, 0, jmath.div(spell, k("ObsLayout.SPELL_PLACES")) + 1)


def tier_of(k, spell):
    """A place's tier of four, 1 to 4: 0 for none."""
    return jnp.where(spell < 0, 0, jmath.rem(spell, k("ObsLayout.SPELL_PLACES")) + 1)


def held(w, st, field):
    """The place of every ability a strided field of the state holds, [character, slot]: -1 for an
    empty slot, an unknown ability or one with no place. w is the world's static part."""
    ab = core.table(w, "abilities")
    rows = core.rows(w, "abilities")
    number = st[field]
    known = (number >= 0) & (number < rows)
    n = jnp.clip(number, 0, rows - 1)
    d = {c: v[n] for c, v in ab.items()}
    spell = spell_of(w, d, st["type"][:, None], st["category"][:, None])
    return jnp.where(known & (ab["present"][n] != 0), spell, -1)
