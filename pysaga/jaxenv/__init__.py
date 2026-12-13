"""The game's simulation in JAX: the same rules, stepping the same states, for learners that run
in JAX (JaxMARL, Mava).

Every number of a world is a 32-bit integer, and every operation on one is the game's own: an
integer division cuts toward zero, a share is rounded half up, a random draw is keyed by the
world's seed, the tick, its site and its subject. Nothing here needs 64-bit numbers, so JAX's
x64 flag stays off. The arithmetic is `jmath`, the random draws are `draws`.

The package leaves numpy's global random generator as it found it. A learner may sample by that
generator (a replay buffer does), and two runs that differ only in the environment must draw the
same. JAX draws from it once as it is first imported (jax 0.11 and 0.12 do, 0.5.3 does not: a
default argument in jax/_src/clusters/k8s_cluster.py, `np.random.rand(5)`), so JAX is first
imported here, before any of the package's modules, and the generator's state is put back after it.
"""
import numpy as _np


def _import_jax():
    """Imports JAX with numpy's global generator kept as it was: whatever JAX's import draws from
    it is given back. Where JAX was imported already, nothing is drawn and nothing changes; where it
    is not installed, the modules that read files alone still import, and the rest fail at their own
    import of it."""
    kept = _np.random.get_state()
    try:
        import jax  # noqa: F401
    except ImportError:
        pass
    finally:
        _np.random.set_state(kept)


_import_jax()
