"""The shops: whether a character is in a shop's reach, why a purchase is refused, and a purchase.

A shop is a place on the map (its point list, of the map's own count of shops), and its stock is a
flag a shop and an item row (maps.stock, the export's map/shop_stock). A character reaches a shop within SHOP_REACH pixels of it with a clear line of
sight (World.inShopReach), worked out each tick: the distance and the line of sight's march
(sight.line_of_sight) from the character's pixel to every shop, with no data beyond the shops. A
table of each shop's reach, built once, was a second form until 2026-12-09 (notes/jax.md, *The
shop's reach in one form*).

The buy action names an item by its row of the item table, as the game's does; a weapon is never
bought by it (World.canBuy), so a weapon's two refusals (BUY_TYPE, BUY_OWNED) are never reached.
"""
import jax.numpy as jnp

from . import core, jmath, maps, sight, step

I32 = jnp.int32


def reach(w):
    """SHOP_REACH, the game's (Balance's)."""
    return w.settings["balance"]["SHOP_REACH"]


def in_reach(w, d, x, y):
    """Whether pixel (x, y) reaches each shop, by the distance and the line of sight's march:
    [..., shops] for x and y of any shape. A shop not present is reached from nowhere."""
    p = maps.points(w, d, "shop")
    x, y = jnp.asarray(x, I32)[..., None], jnp.asarray(y, I32)[..., None]
    sx, sy = p["x"], p["y"]
    x, y, sx, sy = jnp.broadcast_arrays(x, y, sx, sy)
    near = jmath.within(x, y, sx, sy, reach(w))
    seen = sight.line_of_sight(w, d, x, y, sx, sy)
    return (p["present"] != 0) & near & seen


def refusal(w, d, state, index):
    """Why each character's purchase of the item in row `index` would be refused, World.BUY_OK
    where it would not: index [capacity, ...] (a row for each character, or several), the codes
    in its shape. Each character's reach is computed once, whatever the rows asked.

    The action's rule (World.canBuy, then buyRefusal on the row's item): no item in the row first
    (BUY_UNKNOWN, a row past the table's end), then buyRefusal's order: absent or dead, an item
    the core does not run, the credits, a free bag slot, a shop in reach, one in reach that sells it.
    Where no shop of the world sells anything (core.sells false), every purchase is BUY_REACH and
    nothing else is worked out: there the answer's contract is BUY_OK or not, never Java's code (Java
    says BUY_STOCK beside a shop that sells nothing), and only BUY_OK is ever asked of it.
    """
    c = lambda name: w("World." + name)
    index = jnp.asarray(index, I32)
    each = lambda v: v.reshape(v.shape + (1,) * (index.ndim - 1))               # a character's, to index's shape
    items = core.table(w, "items")
    rows = core.rows(w, "items")
    n = jnp.clip(index, 0, rows - 1)
    item = (index >= 0) & (index < rows) & (items["present"][n] != 0)
    alive = each((state["present"] != 0) & (state["alive"] != 0))
    free = each((state["bag"] < 0).any(axis=1))
    credits = each(state["credits"])
    if w.sells:
        x, y = step.pixel(w, state["posX"]), step.pixel(w, state["posY"])
        reached = jnp.moveaxis(in_reach(w, d, x, y), -1, 0)                     # [shops, capacity]
        near = each(reached.any(axis=0))
        sold = (each(reached) & (maps.stock(w, d)[:, n] != 0)).any(axis=0)       # [capacity, ...]
        code = jnp.where(sold, c("BUY_OK"), c("BUY_STOCK"))
        code = jnp.where(near, code, c("BUY_REACH"))
    else:
        # No shop of the world sells (the static core.sells): none is in reach that sells,
        # so no reach is worked out. Java says BUY_REACH, or BUY_STOCK beside a shop that sells
        # nothing; the code is in no state, and the mask and the block ask BUY_OK alone
        code = jnp.full(n.shape, c("BUY_REACH"), I32)
    code = jnp.where(free, code, c("BUY_FULL"))
    code = jnp.where(credits >= items["cost"][n], code, c("BUY_COINS"))
    code = jnp.where(items["supported"][n] != 0, code, c("BUY_UNSUPPORTED"))
    code = jnp.where(alive, code, c("BUY_ABSENT"))
    return jnp.where(item, code, c("BUY_UNKNOWN")).astype(I32)


def buy(w, d, out, state, buying, index):
    """The purchases of the order block: out with each buyer's item in its first free bag slot and
    its cost taken from its credits, where refusal (on the state the block found) allows it.
    buying [capacity] who orders one, index [capacity] the item's row. A purchase reads and writes
    its own character alone, so all are judged and applied at once."""
    items = core.table(w, "items")
    n = jnp.clip(index, 0, core.rows(w, "items") - 1)
    bought = buying & (refusal(w, d, state, index) == w("World.BUY_OK"))
    slots = jnp.arange(state["bag"].shape[1])
    first = jnp.argmax(state["bag"] < 0, axis=1)
    into = bought[:, None] & (slots[None, :] == first[:, None])
    step.put(w, out, "bag", jnp.where(into, items["number"][n][:, None], out["bag"]))
    step.put(w, out, "credits", jnp.where(bought, out["credits"] - items["cost"][n], out["credits"]))
    return out
