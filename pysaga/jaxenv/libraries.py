"""What the adapters to the learning libraries share (jaxmarl.py, mava.py): a library's random key
read as the two words an episode starts from, and the one world's split from an export. No library
is imported here, so each adapter needs only its own library.
"""
import jax
import jax.numpy as jnp

from . import core, env


def words(key):
    """An episode's two words (low, high) from a library's key, a typed key or a raw one of 32-bit
    words. JAX makes a key of a seed with its high word first (PRNGKey(s) holds [s >> 32, s's low
    word]), so the key's second word is the low one: PRNGKey(s) starts the episode of seed s, the
    game's own, and the start's floorMod by the bank reads a word that moves with s. Read the other
    way, every seed below 2^32 was s << 32, whose floorMod by any bank of a power of two is 0, so
    every such key started at the same entry (notes/jax-libraries.md, *A key's words, low second*)."""
    if str(key.dtype).startswith("key<"):                                       # a typed key: its words
        key = jax.random.key_data(key)
    key = jnp.asarray(key).astype(jnp.uint32).reshape(-1)
    return key[1], key[0]


def key_of(low, high):
    """The raw key whose words (words) are the episode's (low, high), each an array of worlds alike:
    the one inverse of words, so a key made of a recorded episode's seed starts that episode."""
    return jnp.stack([jnp.asarray(high).astype(jnp.uint32), jnp.asarray(low).astype(jnp.uint32)], axis=-1)


def split(export, hit_chunk=None, critic=True):
    """The one world's static part and data from an export, a path or a core.Export. hit_chunk:
    the hits the step reduces at a time, the package's own where not given; it changes no result.
    critic: whether the critic's state is made and handed (env.split's)."""
    return env.split(export if isinstance(export, core.Export) else core.Export(export), hit_chunk=hit_chunk, critic=critic)
