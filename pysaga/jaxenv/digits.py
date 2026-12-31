"""An item or a weapon as two numbers an observation holds: the base-8 digits of its index in its
content table, each + 1, so that 0 is left for nothing at all.

A bag holds items and weapons in the same slots. An item is named by its row of the item table, the
row a purchase names it by; a weapon there is the pair 0 and 1, which no item has, so that it never
reads as an empty slot. The weapon in hand is named by its row of the weapons' table. A code is that
row, or one of two below 0 for nothing and for a weapon in a bag; k and w are the static part.
"""
import jax.numpy as jnp
import numpy as np

from . import jmath

I32 = jnp.int32

#: An item's number is a byte in the state, so no number is past this
NUMBERS = 128


def of_item(w, number):
    """The code of what each bag slot holds, in number's shape: its item's row, the weapon's code for
    a number the item table does not list. The rows by number are worked out once, on the host."""
    rows = np.full(NUMBERS, w("ItemDigits.A_WEAPON"), np.int32)
    listed = np.asarray(w.tables["items"]["number"], np.int32)
    rows[listed] = np.arange(listed.size)
    code = jnp.asarray(rows)[jnp.clip(number, 0, NUMBERS - 1)]
    return jnp.where(number < 0, w("ItemDigits.NOTHING"), code)


def of_index(k, index):
    """The code of a table's index, below 0 for none."""
    return jnp.where(index < 0, k("ItemDigits.NOTHING"), index.astype(I32))


def high(k, code):
    """The higher digit + 1: 0 for nothing, and for a weapon in a bag."""
    return jnp.where(code < 0, 0, jmath.div(code, k("ItemDigits.BASE")) + 1)


def low(k, code):
    """The lower digit + 1: 0 for nothing, 1 for a weapon in a bag."""
    none = jnp.where(code == k("ItemDigits.A_WEAPON"), 1, 0)
    return jnp.where(code < 0, none, jmath.rem(code, k("ItemDigits.BASE")) + 1)
