"""The world's random draws, keyed, in 32-bit words.

A draw's value is a function of the world's seed, the tick, the site in the rules that draws
and the subject it is drawn for (a character, or the world), and of nothing drawn before it.
So a draw has no order, and a tick computed for every character at once draws what the game
draws.

The function is Threefry 2x32 with 20 rounds (Salmon, Moraes, Dror and Shaw, "Parallel random
numbers: as easy as 1, 2, 3", SC 2011), counter-based and in unsigned 32-bit words alone: its
rotations, its key schedule's parity and its known answers are the published reference's
(Random123's threefry.h and tests/kat_vectors). It is written here in plain word operations,
not through jax.random, whose internals are no promise.

    key   = the seed's low word, the seed's high word
    block = the tick, the site and the subject packed in one word
    draw  = the first output word's unsigned remainder by the bound

The packed word holds the site's number in its top SITE_BITS bits and the subject plus one in
the SUBJECT_BITS below: 0 for the world, a character's slot or a counter from 1 on. The game
refuses a site or a subject past its width; here the caller passes only what the game draws.
"""
import jax.numpy as jnp
from jax import lax

from . import jmath

U32 = jnp.uint32

#: The bits of the packed word that name the site, and those that name the subject.
SITE_BITS = 8
SUBJECT_BITS = 24

#: The largest subject a draw takes; -1 is the world.
MAX_SUBJECT = 2 ** SUBJECT_BITS - 2

#: Each round's rotation: the four rounds before an odd-numbered injection take the first four, before an even-numbered one the last four.
ROTATIONS = (13, 15, 26, 6, 17, 29, 16, 24)

#: The key schedule's parity word.
PARITY = 0x1BD11BDA

#: Twenty rounds: the key is injected after every four, five times.
INJECTIONS = 5


def word(a):
    """A 32-bit word: an unsigned array as it is, an int array's bits, or a Python int's low 32 bits."""
    if isinstance(a, int):
        return jnp.asarray(a & 0xFFFFFFFF, U32)
    a = jnp.asarray(a)
    if a.dtype == U32:
        return a
    return lax.bitcast_convert_type(a.astype(jnp.int32), U32)


def threefry(k0, k1, c0, c1):
    """Threefry 2x32, 20 rounds, of the key (k0, k1) and the block (c0, c1): both output words.

    Each round adds, rotates and mixes; after every fourth the key is injected, its three words
    taken in turn, and the injection's number added to the second word.
    """
    k0, k1, c0, c1 = word(k0), word(k1), word(c0), word(c1)
    keys = [k0, k1, jnp.bitwise_xor(jnp.bitwise_xor(jnp.asarray(PARITY, U32), k0), k1)]
    x0, x1 = c0 + keys[0], c1 + keys[1]
    for n in range(1, INJECTIONS + 1):
        for rotation in (ROTATIONS[:4] if n & 1 else ROTATIONS[4:]):
            x0 = x0 + x1
            x1 = jnp.bitwise_xor(jmath.rotl_words(x1, rotation), x0)
        keys = keys[1:] + keys[:1]
        x0 = x0 + keys[0]
        x1 = x1 + keys[1] + jnp.asarray(n, U32)
    return x0, x1


def packed(site, subject):
    """The site and the subject in one word: the site's number on top, the subject plus one below."""
    return word(jnp.bitwise_or(jmath.shl(site, SUBJECT_BITS), jnp.asarray(subject, jnp.int32) + 1))


def below(seed_low, seed_high, tick, site, subject, bound):
    """A draw of [0, bound) for a positive bound, as an int.

    The seed is the world's, as its two words; the tick the world's tick.
    """
    first, _ = threefry(seed_low, seed_high, tick, packed(site, subject))
    return jmath.remainder_unsigned(lax.bitcast_convert_type(first, jnp.int32), bound)
