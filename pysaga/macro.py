"""Macro-level transitions: one per agent and macro, for a learner that learns over macros.

With action_space="macro" a macro runs over many steps, and between an agent's decision points
its only action is CONTINUE. A learner that steps the environment as it is (EPyMARL's, any) backs
up through every one of those steps. MacroLevel instead gives an independent learner one
transition per macro: the observation and mask where the agent chose, its action, the reward of
every step the macro ran summed with the discount, the number of steps, and the observation and
mask where it chooses next. It is the semi-Markov form of the options framework (Sutton, Precup and
Singh 1999), per agent. No joint transition of several agents is defined: their macros end at
different steps, so a mixer or a central critic has no one moment to stand on.

    env = SagaEnv(action_space="macro", macro_interrupts=["damaged"])
    level = MacroLevel(env, gamma=0.99)
    obs, info = level.reset(seed=1)
    while True:
        point, avail = level.at_decision_point(), level.get_avail_actions()
        actions = [policy(i, obs[i], avail[i]) if point[i] else CONTINUE for i in range(env.n_agents)]
        obs, rewards, terminated, truncated, info, done = level.step(actions)
        for t in done: learner.add(t)              # dicts: agent, obs, avail, action, reward,
        if terminated or truncated: break          # steps, discount, next_obs, next_avail, terminal

An agent not at a decision point is given CONTINUE whatever is passed for it (level.at_decision_point()
says which are). The rewards are summed here, never kept by the environment: summing and
discounting are the learner's, and a rewind restores no such sum.
"""

import numpy as np

#: The macro layout's first two actions (saga.sim.rl.MacroActions).
CONTINUE = 0
STOP = 1


class MacroLevel(object):

    def __init__(self, env, gamma=0.99):
        if hasattr(env, "n_envs"):
            raise TypeError("MacroLevel takes one environment (SagaEnv); a VecSagaEnv's macros end at different steps in "
                            "every world: wrap each world's SagaEnv, or read its at_decision_point() arrays yourself")
        if getattr(env, "action_space", "primitive") != "macro":
            raise ValueError("MacroLevel needs an environment of action_space=\"macro\"")
        if not 0.0 < float(gamma) <= 1.0:
            raise ValueError("gamma is in (0, 1], not %r" % (gamma,))
        self.env = env
        self.gamma = float(gamma)
        self._open = [None] * env.n_agents
        self._obs = None
        self._avail = None

    def reset(self, seed=None, options=None):
        """The environment's reset; every open transition dropped. Returns (obs, info)."""
        obs, info = self.env.reset(seed=seed, options=options)
        self._open = [None] * self.env.n_agents
        self._obs, self._avail = obs, self.env.get_avail_actions()
        return obs, info

    def at_decision_point(self):
        return self.env.at_decision_point()

    def get_avail_actions(self):
        return self._avail

    def step(self, actions):
        """One environment step. Returns (obs, rewards, terminated, truncated, info, done), done
        being the transitions that ended at this step: an agent's macro whose agent decides again
        next, or every open one at the episode's end."""
        n = self.env.n_agents
        point = self.env.at_decision_point()
        acts = [int(actions[i]) if point[i] else CONTINUE for i in range(n)]
        for i in range(n):
            if point[i]:
                self._open[i] = dict(agent=i, obs=np.asarray(self._obs[i]).copy(), avail=np.asarray(self._avail[i]).copy(),
                                     action=acts[i], reward=0.0, steps=0, discount=1.0)

        obs, rewards, terminated, truncated, info = self.env.step(acts)
        per_agent = rewards if np.ndim(rewards) else [rewards] * n
        avail = self.env.get_avail_actions()
        nxt = self.env.at_decision_point()
        over = bool(terminated or truncated)

        done = []
        for i in range(n):
            t = self._open[i]
            if t is None:
                continue
            t["reward"] += t["discount"] * float(per_agent[i])
            t["discount"] *= self.gamma
            t["steps"] += 1
            if nxt[i] or over:
                t.update(next_obs=np.asarray(obs[i]).copy(), next_avail=np.asarray(avail[i]).copy(),
                         terminal=bool(terminated), truncated=bool(truncated and not terminated))
                done.append(t)
                self._open[i] = None
        self._obs, self._avail = obs, avail
        return obs, rewards, terminated, truncated, info, done
