"""The game's vector environment on the JAX core: VecSagaJax, with the interface of pysaga's own
VecSagaEnv, for comparing the two and for training on either. Internal: no option of pysaga's
constructors or docs names it yet.

It reads none of the options itself but what it must refuse. pysaga's own VecSagaEnv makes the
scenario from them, by the functions every pysaga environment reads its options with, and writes
its export (VecSagaEnv.export), cached in a folder by the hash of its inputs; the worlds are then
the export's, stepped by the environment's game door (env.reset, env.decision and
env.decision_unreset), and handed across as numpy arrays of VecSagaEnv's shapes and types.

What differs from VecSagaEnv by default is where an episode starts: from the export's bank of
starts, the entry of the episode's seed modulo the bank's size, where VecSagaEnv draws a start
afresh from the seed, from the same distribution. The bank holds every start the scenario can make
where they are finite (spawn points), and a sample of them where they are not (a random start);
bank_size and bank_finite say which. VecSagaEnv(starts="bank") starts as this does.

Episode e of world i is seeded seed + e * n_envs + i, as VecSagaEnv seeds it, by its rule
(pysaga.vec.reset_base): a reset without a seed starts past every episode a world has begun. A world whose episode
ended waits, its rows those of its end and its reward zero, until the next reset, unless auto_reset
starts its next episode inside the same step with its seed plus n_envs. Its info and seed speak of
the episode the last step's flags speak of.
"""
import os

import jax
import numpy as np

from .. import bridge
from . import core, env, maps, replay, statehash

def same_everywhere(scripted):
    """Whether `scripted` names the same opponents in every world: the JAX environment is one export.
    Which opponents it takes is the export's reach's to say (a built-in bot it does not take is
    refused there, by its name). A value VecSagaEnv itself refuses is let through, for it to say why."""
    if not scripted:
        return True
    from ..env import scripted_specs
    try:
        rows = scripted_specs(scripted, 64, 2)
    except (TypeError, ValueError):
        return True
    return rows[0] == rows[1]


#: The options the JAX environment does not take: each name, whether a value is taken, and what to
#: give. What the core does not step is the export's reach's to refuse (reach_hint); these are what
#: this class cannot hand across. The macro layout steps in the core, but its learners' decision
#: points are not handed out here (at_decision_point, decided and macro_ticks answer for the
#: primitive layout alone), so it is refused; its masks and interrupts are the macro layout's, which
#: VecSagaEnv refuses on the primitive by their names
REFUSED = (
    ("scripted", same_everywhere, "the JAX environment is one scenario: give each slot the same opponent in "
                                  "every world"),
    ("action_space", lambda v: v in (None, "primitive"), "the JAX vector environment hands out no macro decision "
                                                         "points (at_decision_point, decided, macro_ticks): give "
                                                         "action_space=\"primitive\""),
    ("map_seed", lambda v: v in (None, "fixed", "set"), "an export holds one map or a set: give map_seed=\"fixed\" "
                                                        "or \"set\""),
    ("map_schedule", lambda v: not v, "an export holds one map or a set: give no map_schedule"),
    ("mask_fn", lambda v: v is None, "a Python mask runs per world per learner: give mask_fn=None"),
    ("reward", lambda v: not callable(v), "a Python reward runs per world per step: give a reward's name or "
                                          "a dict of weights"),
    ("starts", lambda v: v is None, "the JAX environment always starts from the bank: give no starts"),
)

#: The options that reach each kind of a scenario's reach, in the order a hint names them: a kind
#: refused is answered by these (reach_hint). The modes are named from what core.PORTED holds.
REACHED_BY = (("world modes", "mode"), ("world templates", "kit or loadout"), ("world effects", "kit or loadout"),
              ("world items", "kit, loadout or the map's shops"), ("world settings", None),
              ("environment actions", "action_space"), ("environment settings", "map_seed"), ("slot", "scripted"))


def reach_hint(missing):
    """What to change where the scenario reaches what the JAX core does not step: the options that
    reach each kind refused (missing, core.Export's [(where, name)]), in REACHED_BY's order, a mode
    named with the modes core.PORTED holds and a world setting by its own name. A kind no option is
    known to reach is named as it is."""
    options = []
    for where, name in missing:
        option = next((o for kind, o in REACHED_BY if where == kind or where.startswith(kind + " ")), where)
        if option == "mode":
            modes = core.PORTED["world"]["modes"]
            option = "mode (%s)" % (modes[0] if len(modes) == 1 else "%s or %s" % (", ".join(modes[:-1]), modes[-1]))
        elif option is None:
            option = name
        if option not in options:
            options.append(option)
    order = [o for _, o in REACHED_BY]
    options.sort(key=lambda o: next((i for i, k in enumerate(order) if k and o.startswith(k)), len(order)))
    return "change the options that reach it: %s" % ", ".join(options)


def refusal(options):
    """Why the options cannot make a JAX environment, or None: the first option refused, by its name."""
    for name, taken, why in REFUSED:
        if name in options and not taken(options[name]):
            return "%s=%r: %s" % (name, options[name], why)
    return None


def cache_folder():
    """Where the exports are kept: the cache of the game's home."""
    return os.path.join(bridge.home(), "cache", "jax")


def words(seeds):
    """Each 64-bit seed as its low and high 32-bit words."""
    w = np.asarray(seeds, dtype="<i8").view("<u4").reshape(-1, 2)
    return w[:, 0].copy(), w[:, 1].copy()


def seed_of(low, high):
    """The 64-bit seed (a signed int) of its low and high 32-bit words, words' inverse: each word
    taken as the unsigned 32 bits it is, whatever dtype holds it."""
    return int(np.asarray([low, high]).astype("<u4").view("<i8")[0])


class VecSagaJax(object):

    def __init__(self, n_envs, seed=None, root=None, auto_reset=False, parallel=True, cache=None, hit_chunk=None, **options):
        """VecSagaEnv's options, the same names and meanings (refused by name where the JAX core
        does not take one yet, before anything is made), plus cache, the folder of the exports, and
        hit_chunk, the hits the step reduces at a time (the package's own where not given; it changes
        no result). parallel is taken and means nothing here: every world steps in one call."""
        why = refusal(options)
        if why:
            raise ValueError(why)
        from ..vec import VecSagaEnv
        java = VecSagaEnv(1, root=root, **options)           # the scenario, made by pysaga's own path
        path = java.export(cache or cache_folder())
        try:
            export = core.Export(path)
        except core.Refused as e:
            raise ValueError("%s -- %s" % (e, reach_hint(e.missing)) if e.missing else str(e))
        self.n_envs = int(n_envs)
        self._s, self._d = env.split(export, self.n_envs, hit_chunk=hit_chunk)
        if len(self._s.learners) != java.n_agents:
            raise ValueError("the export's learners are %d, the environment's %d" % (len(self._s.learners), java.n_agents))

        info = java.get_env_info()
        self.n_agents = int(info["n_agents"])
        self.episode_limit = int(info["episode_limit"])
        self._info = dict(info, n_envs=self.n_envs)
        self._names = [java.describe_actions(a) for a in range(self.n_agents)]
        self._fields = [java.obs_field_names(a) for a in range(self.n_agents)]
        self._entries = replay.record(export)["entries"]
        self.map_name = java.map_name
        self.common_reward = java.common_reward
        self.reward_scalarisation = java.reward_scalarisation
        # The normaliser the game's environment loaded, never the file read again: the export's
        # record names it by the bytes loaded (pysaga.normalise.named), so both apply what it names
        self._norm = java._norm
        self.auto_reset = bool(auto_reset)
        self.bank_size = int(self._s.world.bank)
        self.bank_finite = bool(export.bank_finite)
        self.export_path = path
        self._export = export
        self.learner_name = None
        from saga.sim.rl import SagaEnv as JSagaEnv
        self._draw, self._lost = int(JSagaEnv.WINNER_DRAW), int(JSagaEnv.WINNER_LOST)

        s = self._s
        self._reset = jax.jit(lambda d, low, high: env.reset(s, d, low, high))
        door = env.decision if self.auto_reset else env.decision_unreset
        self._decide = jax.jit(lambda d, carry, actions: door(s, d, carry, actions))

        self._seed = 0 if seed is None else int(seed)
        self._carry = None
        # One row of actions per step for every world, and where each world's episode began in it
        # and ended (-1 while it runs), as VecSagaEnv keeps them: a world that waits at its end
        # keeps receiving rows, which its file does not carry
        self._replay = None
        self._replay_start = np.zeros(self.n_envs, dtype=np.int64)
        self._replay_end = np.full(self.n_envs, -1, dtype=np.int64)

    # ------------------------------------------------------------------ core

    def reset(self, seed=None):
        """A fresh episode in every world, world i's seed the batch's plus i. Returns (obs, state, avail)."""
        from ..vec import reset_base
        playing = None if self._carry is None else [self.episode_seed(i) for i in range(self.n_envs)]
        base = reset_base(seed, self._seed, playing, self.n_envs)
        low, high = words([base])
        self._carry, back = self._reset(self._d, low[0], high[0])
        self._replay = []
        self._replay_start[:] = 0
        self._replay_end[:] = -1
        back = self.fetch(back)
        st = self.fetch(self._carry["state"])
        learners = np.asarray(self._s.learners)
        n, a = self.n_envs, self.n_agents
        self._rows = self._handed(back)
        self._ended = np.zeros(n, dtype=bool)
        self._flags = (np.zeros(n, dtype=bool), np.zeros(n, dtype=bool))
        self._figures = {"kills": st["kills"][:, learners], "deaths": st["deaths"][:, learners],
                         "damage": st["dmgDealtTotal"][:, learners], "team": st["team"][:, learners],
                         "type": st["type"][:, learners], "decisions": np.zeros(n, dtype=np.int64),
                         "winner": np.zeros(n, dtype=np.int64)}
        self._decided = np.zeros((n, a), dtype=bool)
        # Every slot's team, bots' included where there are any, as the game's slotTeam reads them:
        # a slot's team is the scenario's, the same in every episode of the world
        self._slot_teams = st["team"][:, :self._s.world.agents]
        obs, state, avail = self._rows
        if obs.shape[2] != self._info["obs_shape"] or state.shape[1] != self._info["state_shape"] \
                or avail.shape[2] != self._info["n_actions"]:
            raise ValueError("the export's widths (obs %d, state %d, actions %d) are not the environment's %s"
                             % (obs.shape[2], state.shape[1], avail.shape[2], self._info))
        return self._out(*self._rows)

    #: The step's stages in their order, each a method: a bench times them one by one
    #: (tools/jax/curve_bench.py), the rest of the step being what lies between them
    STAGES = ("_dispatch", "fetch", "_handed", "_kept", "_out")

    def step(self, actions):
        """One decision in every world still in its episode: (obs, state, avail, rewards, terminated,
        truncated), as VecSagaEnv.step returns them."""
        acts = np.ascontiguousarray(actions, dtype=np.int32).reshape(self.n_envs, self.n_agents)
        if self._replay is not None:
            self._replay.append(acts.copy())
        back = self.fetch(self._dispatch(acts))
        rewards, terminated, truncated = self._kept(self._handed(back), back)
        if self._replay is not None:
            done = terminated | truncated
            self._replay_end[done & (self._replay_end < 0)] = len(self._replay)
            if self.auto_reset:
                # A world whose episode ended began the next inside this step: its rows are the new
                # episode's from the next row on
                self._replay_start[done] = len(self._replay)
                self._replay_end[done] = -1
        from ..vec import scalarised
        return self._out(*self._rows) + (scalarised(self, rewards), terminated.copy(), truncated.copy())

    def _dispatch(self, actions):
        """The decision asked of the device: it returns at once, what it hands back still being
        computed (fetch waits for it)."""
        acts = np.ascontiguousarray(actions, dtype=np.int32).reshape(self.n_envs, self.n_agents)
        self._carry, back = self._decide(self._d, self._carry, acts)
        return back

    def _kept(self, rows, back):
        """A step's rows, flags and figures kept: a world that ended before this step is left as it
        was. (rewards, terminated, truncated)"""
        waiting = self._ended                                   # ended before this step: left as they were
        keep = lambda old, new: np.where(waiting.reshape((-1,) + (1,) * (new.ndim - 1)), old, new)
        # Where no world waits (every step of a batch until its first end), the rows, the flags and
        # the rewards are this step's as handed: a merge with the old would copy every row for nothing
        # (_out copies what is handed out, and the rewards are copied here, a fresh array as before)
        mine = keep if waiting.any() else (lambda old, new: new)
        self._rows = tuple(mine(o, r) for o, r in zip(self._rows, rows))
        rewards = np.where(waiting[:, None], np.float32(0), np.asarray(back["reward"], dtype=np.float32)) \
            if waiting.any() else np.array(back["reward"], dtype=np.float32)
        terminated = mine(self._flags[0], np.asarray(back["terminated"], dtype=bool))
        truncated = mine(self._flags[1], np.asarray(back["truncated"], dtype=bool))
        self._flags = (terminated, truncated)
        ended = dict(back["ended"], winner=back["winner"])
        self._figures = {k: keep(self._figures[k], np.asarray(v)) for k, v in ended.items()}   # their types kept
        if not self.auto_reset:
            self._ended = waiting | terminated | truncated
        self._decided[:] = True
        return rewards, terminated, truncated

    def fetch(self, arrays):
        """The device's arrays handed to the host: the one place they cross, which a bench times."""
        return jax.device_get(arrays)

    def _handed(self, back):
        obs = np.asarray(back["obs"], dtype=np.float32)
        state = np.asarray(back["critic"], dtype=np.float32)
        avail = np.asarray(back["mask"]).astype(np.int32)
        return obs, state, avail

    def _out(self, obs, state, avail):
        obs, state, avail = obs.copy(), state.copy(), avail.copy()
        if self._norm is not None:
            obs, state = self._norm.obs(obs), self._norm.state(state)
        return obs, state, avail

    # ------------------------------------------------------------- extras

    def get_env_info(self):
        return dict(self._info)

    def get_stats(self, i):
        """World i's statistics, of the episode its last step's flags speak of (VecSagaEnv.get_stats)."""
        from ..env import stats_of
        f = {k: np.asarray(v[int(i)]).tolist() for k, v in self._figures.items()}
        return stats_of(f["kills"], f["deaths"], f["damage"], f["team"], f["type"], self._slot_teams[int(i)].tolist(),
                        int(f["decisions"]), int(f["winner"]))

    def episode_info(self, i):
        """What the end of world i's episode tells a runner: numbers only (VecSagaEnv.episode_info)."""
        from ..env import episode_info_of
        return episode_info_of(self.get_stats(i), self._draw, self._lost)

    def episode_seed(self, i):
        """The seed of the episode world i is in."""
        return seed_of(np.asarray(self._carry["seed_low"])[int(i)], np.asarray(self._carry["seed_high"])[int(i)])

    def at_decision_point(self):
        return np.ones((self.n_envs, self.n_agents), dtype=bool)

    def decided(self):
        return self._decided.copy()

    def macro_ticks(self):
        return np.zeros((self.n_envs, self.n_agents), dtype=np.int64)

    def describe_actions(self, agent_id=0):
        return list(self._names[int(agent_id)])

    def map_info(self, i):
        """World i's map in the episode under way (VecSagaEnv.map_info): the map its seed plays
        (maps.index_of), as the export's record enters it, and its name."""
        low, high = words([self.episode_seed(i)])
        m = int(np.asarray(maps.index_of(self._s.world, low[0], high[0])))
        return dict(self._entries[m], name=self._export.map_names[m])

    def obs_field_names(self, agent_id=0):
        """The name of every field of learner agent_id's observation, in its order (the game's)."""
        return list(self._fields[int(agent_id)])

    def describe_obs(self, i, agent_id=0):
        """World i's observation of learner agent_id as {field name: value}, raw, before any
        normalising (VecSagaEnv.describe_obs)."""
        return dict(zip(self._fields[int(agent_id)], (float(v) for v in self._rows[0][int(i), int(agent_id)])))

    def set_learner_name(self, name):
        """What trained the learners, for a replay file's player names (VecSagaEnv.set_learner_name)."""
        self.learner_name = None if name is None else str(name)

    def advance(self, t_env):
        """No map schedule is taken: the map stays."""
        return self.map_name

    def save_replay(self, path="saga_replay.json", i=None):
        """Every world's episode since its last reset, as one saga-replay file (world i alone if
        given), as VecSagaEnv.save_replay writes it: each world's rows cut at the step its episode
        ended, its seed (its state's own), the start it took from the bank, and the state hash it has reached. One
        writer with a library's loop (replay.save); the export says what only the game knows."""
        if self._replay is None:
            return
        st = self.fetch(self._carry["state"])
        played = []
        for w in (range(self.n_envs) if i is None else [int(i)]):
            end = int(self._replay_end[w]) if self._replay_end[w] >= 0 else len(self._replay)
            played.append({"world": w,
                           "actions": [row[w] for row in self._replay[int(self._replay_start[w]):end]],
                           "state": {k: np.asarray(v)[w] for k, v in st.items()}})
        replay.save(path, self._export, played, self.learner_name)

    def state_hash(self, i):
        """World i's determinism oracle: the game's hash of its state (statehash), the long the game's
        own VecSagaEnv gives for the same state."""
        st = self.fetch(self._carry["state"])
        one = {k: np.asarray(v)[int(i)] for k, v in st.items()}
        return int(np.asarray([statehash.state_hash(one, self._s.world.capacity)]).view(np.int64)[0])

    def close(self):
        pass
