"""Which vector environment the vec runner steps: the one reader of SAGA_VEC_BACKEND.

An internal setting, for comparing the game's environment with the JAX one through the same
learner; no public doc names it. Unset, the runner makes the environment it always made. Set, both
arms start each episode from the scenario's bank of starts, the entry of its seed, so the two see
the same starts for the same seeds:

    java   pysaga's VecSagaEnv, its starts from the bank
    jax    the JAX version (pysaga.jaxenv.vec.VecSagaJax), which always starts from the bank

If the JAX version is ever offered to users, the choice becomes an env_args key and this setting
goes, so the backend is never chosen two ways.
"""

import os

#: The setting's name and the values it takes
SETTING = "SAGA_VEC_BACKEND"
BACKENDS = ("java", "jax")


def vector_env(n_envs, env_args):
    """The runner's vector environment of n_envs worlds, from EPyMARL's env_args, by the setting."""
    backend = os.environ.get(SETTING) or None
    if backend is not None and backend not in BACKENDS:
        raise ValueError("%s=%r: give one of %s, or leave it unset" % (SETTING, backend, ", ".join(BACKENDS)))
    if backend == "jax":
        from pysaga.jaxenv.vec import VecSagaJax
        return VecSagaJax(n_envs, **env_args)
    from pysaga.vec import VecSagaEnv
    if backend == "java":
        return VecSagaEnv(n_envs, starts="bank", **env_args)
    return VecSagaEnv(n_envs, **env_args)
