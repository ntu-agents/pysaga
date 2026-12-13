"""The game's state hash, of a state the JAX core holds, on the host with numpy alone.

GameState.hash is FNV-1a over ten groups of fields: each group's hash starts from the offset basis
and mixes its values in the order hashfields.py holds (written from the game's own table of
fields), each value widened to a long and mixed a byte at a time, low byte first; the whole hash
mixes the ten group hashes in order from the basis. A state here is the record the core computes
on (reader.layout), so each field is taken back to the game's long before it is mixed:

- a byte, short or int field: its value taken in its type in the game (hashfields.TYPES, the one owner
  of it), however the state holds it, and sign-extended as Java widens it;
- tick: an int32, widened;
- seed: its two words joined, high << 32 | low, each word taken as the unsigned 32 bits it is
  whatever dtype holds it (a low word held as a negative int32 is not sign-extended);
- abHitMask: a flag a character for each pool row, packed back into the long, bit c for character
  c, the bits at and past the capacity 0 (the reader refuses a file that holds one);
- a field one mode alone writes (reader.BY_MODE: overrun): the state's own where it holds one (a
  Monster Attack world's record, and every state the reader reads), else the value every other
  mode's world holds (BY_MODE's), which world_test holds the game to.

Every function takes a state of any leading axes (ticks, worlds) and hashes all of it at once, the
arithmetic of a long wrapping as Java's does. No step reads a hash, so nothing here runs under jit.
"""
import numpy as np

from .hashfields import GROUPS, TYPES
from .reader import BY_MODE

U64 = np.uint64

#: FNV-1a's offset basis and prime, Java's.
BASIS = U64(0xCBF29CE484222325)
PRIME = U64(0x100000001B3)

#: The groups' names, in the order the whole hash mixes them.
NAMES = tuple(name for name, _ in GROUPS)


#: 2^32, a word's place in a long.
WORD = U64(4294967296)


def _mix(h, v):
    """h mixed with the long v, a byte at a time, low byte first (GameState.mix): both uint64 arrays.
    The bytes are the long's own, little-endian, as the reader takes them."""
    octets = np.ascontiguousarray(v, dtype=np.dtype("<u8")).view(np.uint8).reshape(np.shape(v) + (8,))
    with np.errstate(over="ignore"):
        for b in range(8):
            h = (h ^ octets[..., b].astype(U64)) * PRIME
    return h


#: Each of the game's integer types (hashfields.TYPES' words) as numpy's of its width.
WIDTHS = {"byte": np.int8, "short": np.int16, "int": np.int32, "long": np.int64}


def _long(a, name):
    """A field's values widened as Java widens its type to a long, as the long's 64 bits: taken in
    the field's own type (TYPES) first, so a value held in another dtype, unsigned or wider, hashes
    as the game's field holds it (a byte held as 200 is the game's -56)."""
    kind = TYPES.get(name)
    if kind not in WIDTHS:
        raise ValueError("the state hash has no type for the field %s (hashfields.TYPES: %s)" % (name, kind))
    return np.asarray(a).astype(np.int64).astype(WIDTHS[kind]).astype(np.int64).view(U64)


def _field(state, name, capacity):
    """A field's values as the game's longs, in the state's shape after its leading axes."""
    if name == "seed":
        low = np.asarray(state["seed_low"]).astype(np.uint32).astype(U64)
        high = np.asarray(state["seed_high"]).astype(np.uint32).astype(U64)
        with np.errstate(over="ignore"):
            return high * WORD + low
    if name == "abHitMask":
        flags = np.asarray(state["abHitMask"], bool)                       # [..., pool, capacity]
        bits = np.zeros(flags.shape[:-1] + (64,), bool)
        bits[..., :capacity] = flags
        return np.packbits(bits, axis=-1, bitorder="little").view(np.dtype("<u8"))[..., 0].astype(U64)
    if name in BY_MODE and name not in state:
        return _long(np.full(np.shape(state["tick"]), BY_MODE[name][1], np.int64), name)
    return _long(state[name], name)


def group_hashes(state, capacity):
    """Each group's hash of the state, GameState.hash(group): uint64 [..., len(GROUPS)], in GROUPS'
    order. state: the record's fields by name (reader.layout's), each with the same leading axes."""
    lead = np.shape(state["tick"])
    out = []
    for _, runs in GROUPS:
        h = np.full(lead, BASIS, U64)
        for kind, names in runs:
            values = [_field(state, n, capacity) for n in names]
            if kind == "scalar":
                for v in values:
                    h = _mix(h, v)
            elif kind in ("character", "pool"):
                # One loop over the characters (the pool's rows), each one's fields in order
                for i in range(values[0].shape[len(lead)]):
                    for v in values:
                        h = _mix(h, v[(Ellipsis, i)])
            else:
                # Each strided or fixed array whole, row by row as the game lays it out
                for v in values:
                    flat = v.reshape(lead + (-1,))
                    for k in range(flat.shape[-1]):
                        h = _mix(h, flat[..., k])
        out.append(h)
    return np.stack(out, axis=-1)


def combine(groups):
    """The whole hash from the groups' (GameState.hash): uint64 [...] from [..., len(GROUPS)]."""
    groups = np.asarray(groups, U64)
    h = np.full(groups.shape[:-1], BASIS, U64)
    for g in range(groups.shape[-1]):
        h = _mix(h, groups[..., g])
    return h


def state_hash(state, capacity):
    """The state's whole hash, GameState.hash(): uint64 [...]."""
    return combine(group_hashes(state, capacity))
