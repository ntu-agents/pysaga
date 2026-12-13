"""The game as a Mava environment: one world, which Mava's systems batch, reset and record.

    from pysaga.jaxenv.mava import SagaMava
    env = SagaMava("<export>.sagax", add_global_state=True)
    state, timestep = env.reset(key)
    state, timestep = env.step(state, actions)          # actions [agents]

Each learner of the scenario is an agent, in the learners' order; a trained opponent the scenario
names plays inside the world. An episode starts from the words of the key it is reset with, so
each episode is an exact game episode, reproducible from its key; it is not the episode the game's
vector environment would play for a seed (that one moves its seeds on by its count of worlds).

The step never resets: an episode that ends is left as it ended, for Mava's own AutoResetWrapper,
which keeps its last observation in extras["real_next_obs"] and resets from a key split from the
state's. A round's end is a termination, discount 0; the cutoff is a truncation, discount 1, so a
system that bootstraps (Mava's Q-learning) bootstraps it and one that treats the last step as done
(its PPO) does not. extras["env_metrics"]["won_episode"] is whether the first learner's side won.
The observation is Mava's Observation, or ObservationGlobalState with the critic's state of the
world, one row an agent, where add_global_state; the action mask is the game's. Mava's agent id,
episode metrics and auto-reset are Mava's wrappers', not this module's: make_env puts them round it.

Mava and Jumanji are imported here alone: the rest of the package never needs them.
"""
from functools import cached_property

import jax
import jax.numpy as jnp
from flax import struct
from jumanji import specs
from jumanji.types import StepType, TimeStep, restart

from mava.types import Observation, ObservationGlobalState

from . import env, jmath
from .core import Refused
from .libraries import split, words


@struct.dataclass
class SagaState:
    """One world as Mava carries it: the environment's carry, the key its episode was reset with
    (Mava's AutoResetWrapper splits the next episode's from it), and the episode's decisions."""
    carry: dict
    key: jax.Array
    step: jnp.ndarray


def time_limit(s, d):
    """The most decisions an episode lasts: the cutoff's or the round's clock in decisions, the
    nearer; Mava's evaluator steps this many and one more. A scenario with neither is refused."""
    scenario = d["world"]["scenario"]
    ticks = [t for t in (int(scenario["cutoffTicks"]), int(scenario["roundTicks"])) if t > 0]
    if not ticks:
        raise Refused("the scenario has no cutoff and no round clock: Mava needs a time limit")
    fs = s.world.scenario["frameSkip"]
    return int(jmath.div(min(ticks) + fs - 1, fs))                             # rounded up


class SagaMava:
    """The game's world for Mava, from an export (a path or a core.Export). hit_chunk: the hits the
    step reduces at a time, the package's own where not given; it changes no result."""

    def __init__(self, source, add_global_state=False, hit_chunk=None):
        self.s, self.d = split(source, hit_chunk)
        self.has_global_state = bool(add_global_state)
        self.num_agents = len(self.s.learners)
        self.time_limit = time_limit(self.s, self.d)
        shapes = jax.eval_shape(lambda: env.reset_one(self.s, self.d, jnp.uint32(0), jnp.uint32(0))[1])
        self.obs_size = shapes["obs"].shape[-1]
        self.action_dim = shapes["mask"].shape[-1]
        self.state_size = shapes["critic"].shape[-1]

    def _observation(self, handed, step):
        n = self.num_agents
        parts = dict(agents_view=handed["obs"], action_mask=handed["mask"] != 0,
                     step_count=jnp.broadcast_to(step, (n,)).astype(jnp.int32))
        if self.has_global_state:
            return ObservationGlobalState(global_state=jnp.broadcast_to(handed["critic"], (n, self.state_size)), **parts)
        return Observation(**parts)

    def reset(self, key):
        """A fresh episode from the key's words: the state and the first timestep."""
        carry, handed = env.reset_one(self.s, self.d, *words(key))
        step = jnp.int32(0)
        timestep = restart(self._observation(handed, step), extras={"env_metrics": {"won_episode": jnp.bool_(False)}},
                           shape=(self.num_agents,))
        return SagaState(carry=carry, key=key, step=step), timestep

    def step(self, state, action):
        """One decision, never a reset: actions [agents]."""
        carry, back = env.decision_one_unreset(self.s, self.d, state.carry, jnp.asarray(action).astype(jnp.int32))
        step = state.step + 1
        n = self.num_agents
        won = env.won_by_first(self.s, state.carry, back)
        timestep = TimeStep(
            step_type=jnp.where(back["done"], StepType.LAST, StepType.MID),
            reward=back["reward"],
            discount=jnp.broadcast_to(jnp.where(back["terminated"], 0.0, 1.0), (n,)).astype(jnp.float32),
            observation=self._observation(back, step),
            extras={"env_metrics": {"won_episode": won}},
        )
        return SagaState(carry=carry, key=state.key, step=step), timestep

    @cached_property
    def observation_spec(self):
        n = self.num_agents
        parts = dict(agents_view=specs.Array((n, self.obs_size), jnp.float32, "agents_view"),
                     action_mask=specs.BoundedArray((n, self.action_dim), bool, False, True, "action_mask"),
                     step_count=specs.BoundedArray((n,), jnp.int32, 0, self.time_limit, "step_count"))
        if self.has_global_state:
            return specs.Spec(ObservationGlobalState, "ObservationSpec",
                              global_state=specs.Array((n, self.state_size), jnp.float32, "global_state"), **parts)
        return specs.Spec(Observation, "ObservationSpec", **parts)

    @cached_property
    def action_spec(self):
        return specs.MultiDiscreteArray(num_values=jnp.full((self.num_agents,), self.action_dim, jnp.int32),
                                        name="action")

    @cached_property
    def reward_spec(self):
        return specs.Array((self.num_agents,), jnp.float32, "reward")

    @cached_property
    def discount_spec(self):
        return specs.BoundedArray((self.num_agents,), jnp.float32, 0.0, 1.0, "discount")

    @property
    def unwrapped(self):
        return self
