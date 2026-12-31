"""The game as a JaxMARL environment: one world, which JaxMARL's scripts batch and step.

    from pysaga.jaxenv.jaxmarl import SagaJaxMARL
    env = SagaJaxMARL("<export>.sagax")
    obs, state = env.reset(key)
    obs, state, rewards, dones, infos = env.step(key, state, actions)

Each learner of the scenario is an agent, "agent_0" and on in the learners' order; a trained
opponent the scenario names plays inside the world. An episode starts from the words of the key it
is reset with, so each episode is an exact game episode, reproducible from its key; it is not the
episode the game's vector environment would play for a seed (that one moves its seeds on by its
count of worlds).

The step is the environment's own: where the episode ends, the next starts inside the same step
from the words of a key split from the step's, and what the agents are handed is computed once, of
the new start (JaxMARL's base step would compute a second observation every step and choose). A
reset state handed to step is taken as JaxMARL's base takes it. An episode ends by the round's end
or by the cutoff: JaxMARL knows done alone, so both are done, and infos says which (terminated,
truncated) with the winner and won_episode (the first learner's side won, env.won_by_first, as Mava's
adapter says it), each one value an agent. The masks are get_avail_actions; the critic's
state, the whole world as the critic is given it, is world_state(state) and obs["world_state"] in
what reset and step hand back, one row an agent. A reward is each agent's own.

JaxMARL is imported here alone: the rest of the package never needs it.
"""
import jax
import jax.numpy as jnp
from flax import struct
from jaxmarl.environments import spaces
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
from jaxmarl.wrappers.baselines import CTRolloutManager

from . import env
from .core import Refused
from .libraries import split, words


@struct.dataclass
class SagaState:
    """One world as JaxMARL carries it: the environment's carry, the agents' masks [agents, actions]
    as the reset or the step handed them (JaxMARL asks the state for them, get_avail_actions), the
    episode's decisions, and whether the last step ended the episode."""
    carry: dict
    mask: jnp.ndarray
    step: jnp.ndarray
    done: jnp.ndarray


class SagaJaxMARL(MultiAgentEnv):
    """The game's world for JaxMARL, from an export (a path or a core.Export). hit_chunk: the hits
    the step reduces at a time, the package's own where not given; it changes no result. critic: whether
    the critic's state is made; without it the observations hold no "world_state" and world_state
    refuses, for a learner that reads none (independent learners), and nothing else changes."""

    def __init__(self, source, hit_chunk=None, critic=True):
        self.s, self.d = split(source, hit_chunk, critic)
        super().__init__(num_agents=len(self.s.learners))
        shapes = jax.eval_shape(lambda: env.reset_one(self.s, self.d, jnp.uint32(0), jnp.uint32(0))[1])
        self.obs_size = shapes["obs"].shape[-1]
        self.action_count = shapes["mask"].shape[-1]
        self.world_state_size = self.s.observation.critic_pairs
        self.observation_spaces = {a: spaces.Box(-jnp.inf, jnp.inf, (self.obs_size,), jnp.float32) for a in self.agents}
        self.action_spaces = {a: spaces.Discrete(self.action_count) for a in self.agents}

    def _obs(self, handed):
        """What the agents are handed as JaxMARL's dict: each agent's observation, and the critic's
        state where it is made, one row an agent."""
        out = {a: handed["obs"][k] for k, a in enumerate(self.agents)}
        if self.s.critic:
            out["world_state"] = jnp.broadcast_to(handed["critic"], (self.num_agents, self.world_state_size))
        return out

    def _state(self, carry, handed, step, done):
        return SagaState(carry=carry, mask=handed["mask"] != 0, step=step, done=done)

    def reset(self, key):
        """A fresh episode from the key's words: the agents' observations and the state."""
        carry, handed = env.reset_one(self.s, self.d, *words(key))
        return self._obs(handed), self._state(carry, handed, jnp.int32(0), jnp.bool_(False))

    def _actions(self, actions):
        return jnp.stack([jnp.asarray(actions[a]).astype(jnp.int32) for a in self.agents])

    def _back(self, back, before):
        """The rewards, the dones and the infos of a step, each a value an agent; before is the
        decision's own carry, whose first learner's side a win is told by (env.won_by_first)."""
        n = self.num_agents
        rewards = {a: back["reward"][k] for k, a in enumerate(self.agents)}
        dones = {a: back["done"] for a in self.agents}
        dones["__all__"] = back["done"]
        infos = {k: jnp.broadcast_to(back[k], (n,)) for k in ("terminated", "truncated", "winner")}
        infos["won_episode"] = jnp.broadcast_to(env.won_by_first(self.s, before, back), (n,))
        return rewards, dones, infos

    def step(self, key, state, actions, reset_state=None):
        """One decision. Where the episode ends, the next starts inside it from the words of a key
        split from this one, or from reset_state where one is given."""
        _, key_reset = jax.random.split(key)
        if reset_state is None:
            carry, back = env.decision_one(self.s, self.d, state.carry, self._actions(actions), *words(key_reset))
            handed = back
        else:
            carry, back = env.decision_one_unreset(self.s, self.d, state.carry, self._actions(actions))
            carry = jax.tree.map(lambda a, b: jnp.where(back["done"], a, b), reset_state.carry, carry)
            handed = env.handed(self.s, self.d, carry)                          # of the state chosen, observed once more
        rewards, dones, infos = self._back(back, state.carry)
        nxt = self._state(carry, handed, jnp.where(back["done"], 0, state.step + 1), back["done"])
        return self._obs(handed), nxt, rewards, dones, infos

    def step_env(self, key, state, actions):
        """One decision with no reset: what the decision reached, the episode left as it ended."""
        carry, back = env.decision_one_unreset(self.s, self.d, state.carry, self._actions(actions))
        rewards, dones, infos = self._back(back, state.carry)
        return self._obs(back), self._state(carry, back, state.step + 1, back["done"]), rewards, dones, infos

    def get_obs(self, state):
        """What the reset or the step that gave the state handed beside it, observed afresh: a state keeps
        no observation, so a learner takes the one handed and asks this only where it has none."""
        return self._obs(env.handed(self.s, self.d, state.carry))

    def world_state(self, state):
        """The critic's state of the world: the whole world as the critic is given it, observed afresh
        as get_obs is."""
        self.needs_critic("world_state")
        return env.handed(self.s, self.d, state.carry)["critic"]

    def needs_critic(self, what):
        """Refuses by name what reads the critic's state (what) on an environment made without it."""
        if not self.s.critic:
            raise Refused("%s reads the critic's state, and this environment was made without it: SagaJaxMARL(..., critic=True)" % what)

    def get_avail_actions(self, state):
        return {a: state.mask[k] for k, a in enumerate(self.agents)}

    @property
    def agent_classes(self):
        return {"learner": list(self.agents)}


class SagaRolloutManager(CTRolloutManager):
    """JaxMARL's rollout manager for its Q-learning baselines, told this environment's own: the
    global state is the critic's state of the world, the valid actions are the masks, and the
    global reward is the sum of the training agents' (the manager's default; each agent's reward
    is its own)."""

    def __init__(self, saga_env, batch_size, training_agents=None, preprocess_obs=True):
        saga_env.needs_critic("SagaRolloutManager")
        super().__init__(saga_env, batch_size, training_agents, preprocess_obs)
        self.global_state = lambda obs, state: obs["world_state"][0]
        self.get_valid_actions = lambda state: jax.vmap(saga_env.get_avail_actions)(state)
