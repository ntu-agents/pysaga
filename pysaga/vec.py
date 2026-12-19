"""N environments stepped in one call.

Training is bound by what runs per step of the runner -- the forward pass, the
batch bookkeeping, and with a process per environment the pipes and pickling --
not by the simulation, which costs about a microsecond a decision. Ten worker
processes stepped 4,000 decisions a second between them with the training process
as the bottleneck. So the lever is width: many worlds stepped in one Java call, so
that every per-step cost is shared by all of them.

VecSagaEnv holds N SagaEnvs inside one JVM (saga.sim.rl.VecEnv). step() takes an
(N, agents) array of actions and returns arrays: observations (N, agents, obs),
state (N, state), masks (N, agents, actions), rewards (N, agents) -- or (N,) with
common_reward -- and two (N,) flags. No pipes, no pickling, no per-element
conversion; 64 worlds step in about 130 microseconds.

A world whose episode has ended is SKIPPED by step -- its rows keep the terminal
values, its reward row is zero -- which is what an episode runner wants: a batch of
N whole episodes, finished ones waiting for the longest. auto_reset=True gives the
other behaviour, for a continuous rollout: a finished world is reset inside the same
step, with its seed plus N, and its rows then hold the new episode's first
observation while the flags say the old one ended.

It knows nothing of EPyMARL. pysaga/epymarl/vec_runner.py is the adapter that
makes EPyMARL drive it; any other loop can drive it directly.
"""

import numpy as np

from . import bridge
from .env import (DEFAULT_MAP, MODES, _map_set, _first_map, _replay_file, _replay_head, _replay_env, _episode_start, _export_maps, _loadout, _classes, _record_space, _action_space, _episode_info, _map_entry, _map_info, _map_texts, _recorded_map, _observability, _reward,
                  _round_record, _scenario, scripted_specs, _stats, _zero_sum)


class VecSagaEnv(object):

    def __init__(self, n_envs, map_name=DEFAULT_MAP, seed=None, root=None,
                 common_reward=False, reward_scalarisation="sum",
                 observability="full", progression=False, reward="dense",
                 mode="duel", team_size=2, players=None, classes=None, parallel=True, auto_reset=False,
                 scripted=None, kit="dealt", loadout=None, map_seed="fixed", map_set_size=None, map_schedule=None, monsters=0, frame_skip=4, normalise=None,
                 time_limit=300, score_limit=None, cutoff=None, lives=5, pool=None, zero_sum="none",
                 action_space="primitive", masks=None, mask_fn=None, macro_interrupts=None, macro_check=0, awaits=None, starts=None, **kwargs):
        """The options of SagaEnv, read by the same code, plus:

        n_envs      how many worlds
        parallel    step the worlds on parallel threads (identical results)
        auto_reset  restart a finished world inside the step that ended it
        scripted    bots in the slots it names, as SagaEnv takes it; a dict value
                    that is a list spreads over the worlds, {1: ["melee", "kite"]}
                    giving world i the bot at i % 2 -- mixed opponents, one learner
                    ("1:melee|kite" on a command line)
        map_seed    "fixed", "episode" or "set", as SagaEnv takes it, with map_set_size
                    and a list as map_name; every world shares the set's maps
        starts      None: each reset draws its start from its seed, as SagaEnv does; "bank":
                    from the scenario's bank of starts, entry seed mod its size, the start
                    the JAX environment takes for the same seed (internal, for comparing the two)
        awaits      None or [] alone: every learner of a world acts at every step, so no
                    learner awaits a decision (SagaEnv's awaits, for models, which step one world)
        map_schedule  a curriculum over maps: the map from a number of environment
                    steps on, "0:gen:arena|2000000:gen:forest:trees=150" or a list of
                    (steps, source) pairs. advance(t_env) moves to the entry due;
                    the vec runner calls it before every batch. map_name is the map
                    until the first entry is due.

        A Python reward is refused: it would run per world per step and give back
        most of what the vectorised path saves. A name or a dict of weights runs in
        Java and costs nothing. A Python mask_fn is refused for the same reason: the
        built-in masks run in Java. at_decision_point(), decided() and macro_ticks()
        report per world and learner as arrays.
        """
        if kwargs:
            # The names accepted are read from this signature, so the list cannot fall behind it
            import inspect
            accepted = [k for k in inspect.signature(VecSagaEnv.__init__).parameters if k not in ("self", "kwargs")]
            raise TypeError(
                "unknown argument(s) %s -- accepted: %s"
                % (", ".join(sorted(repr(k) for k in kwargs)), ", ".join(accepted)))
        if awaits not in (None, []):
            raise ValueError(
                "awaits=%r: every learner of a vectorised environment acts at every step; a learner "
                "that may give no decision is SagaEnv's (awaits), one world at a time" % (awaits,))
        if mask_fn is not None:
            raise TypeError(
                "a Python mask_fn runs per world per learner per step; the vectorised "
                "environment takes the built-in masks by name (masks=...), which run in Java")
        if callable(reward):
            raise TypeError(
                "a Python reward runs per world per step; the vectorised "
                "environment takes a reward name or a dict of weights, which run "
                "in Java")

        bridge.start_jvm(root)
        import jpype
        import jpype.imports                                # noqa: F401
        from saga.sim.rl import Observability, RewardFunction, Scenario
        from saga.sim.rl import VecEnv as JVecEnv

        self._jpype = jpype
        self.common_reward = common_reward
        self.reward_scalarisation = reward_scalarisation
        self.mode = mode
        self.map_name = map_name
        self.team_size = int(team_size)
        self.kit = kit
        self.progression = bool(progression)

        self.monsters = int(monsters)
        # The inputs standardised for learning, as SagaEnv does (pysaga.normalise)
        from .normalise import for_environment
        self.normalise = None if normalise is None else str(normalise)
        self._norm = None if normalise is None else for_environment(normalise)
        self.loadout = _loadout(loadout)
        map_set = _map_set(map_name, map_seed, map_set_size)
        self.players = int(players or 0)
        self.classes = _classes(classes)
        scenario = _scenario(Scenario, mode, _first_map(map_name, map_set), team_size, progression, kit, monsters,
                             frame_skip, time_limit, score_limit, cutoff, lives, self.loadout, pool, self.players, self.classes)
        self.round = _round_record(scenario)
        self.pool = int(scenario.poolCapacity)
        self.frame_skip = int(scenario.frameSkip)
        obs_spec = _observability(Observability, observability)
        # The spec as given where it is a string, which Observability.parse reads back -- a
        # replay file rebuilds its environment from it; a partial mode's name ("po [los
        # ->all]") does not parse -- with its terrain radius stated, so the record means the
        # same whatever the default radius becomes. A mapping is recorded by its name.
        if isinstance(observability, str):
            self.observability = (observability if "+terrain:" in observability.lower()
                                  else "%s+terrain:%d" % (observability, int(obs_spec.terrain())))
        else:
            self.observability = str(obs_spec.name())

        self.n_envs = int(n_envs)
        n_slots = int(scenario.agents)
        rows = scripted_specs(scripted, n_slots, self.n_envs)
        self.scripted = rows
        table = jpype.JArray(jpype.JString, 2)(
            [[row.get(s) for s in range(n_slots)] for row in rows])
        _record_space(self, action_space, masks, macro_interrupts, macro_check)
        self._vec = JVecEnv(bridge.repo_root(root), scenario, obs_spec, self.n_envs, table, _action_space(self, None))
        self._vec.setReward(_reward(RewardFunction, reward))
        self._vec.setParallel(bool(parallel))
        self.auto_reset = bool(auto_reset)
        self._vec.setAutoReset(self.auto_reset)
        self.map_seed = str(map_seed)
        self.map_set_size = None if map_set_size is None else int(map_set_size)
        self.map_schedule = _schedule(map_schedule)
        if map_set is not None and self.map_schedule:
            raise ValueError("a set of maps is the episodes' maps for the whole run: give no map_schedule")
        from saga.sim.rl import MapSource
        for _, source in self.map_schedule:                  # every entry refused now, by name, not when it falls due
            MapSource.parse(source, self.map_seed)
        # The schedule's entry due at the start replaces map_name from the first episode
        first = [source for t, source in self.map_schedule if t <= 0]
        if first:
            self.map_name = first[-1]
        self._map_set = map_set                               # the set an export lists its maps of (_export_maps)
        if map_set is not None:
            self._vec.setMapSource(map_set)                   # one source, so the worlds share its maps
        elif self.map_name != map_name or self.map_seed != "fixed":
            self._vec.setMapSource(self.map_name, self.map_seed)
        self.starts = _starts(self, starts)
        self.reward_name = str(self._vec.env(0).reward())
        self.zero_sum = _zero_sum(self._vec, zero_sum, False, common_reward)

        self.n_agents = int(self._vec.nAgents())
        self.episode_limit = int(self._vec.episodeLimit())
        self._obs_size = int(self._vec.obsSize())
        self._state_size = int(self._vec.stateSize())
        self._n_actions = int(self._vec.totalActions())

        self._jint = jpype.JArray(jpype.JInt)
        self._jlong = jpype.JArray(jpype.JLong)

        self._seed = 0 if seed is None else int(seed)
        self._begun = False                 # no episode begun yet: the first reset starts at _seed
        # One row of actions per step for every world, and where each world's
        # episode began in it: a list per world cost 64 appends a step
        self._replay = None
        self._replay_start = np.zeros(self.n_envs, dtype=np.int64)
        # ... and where it ended, or -1 while it runs: a world that finishes before
        # the batch keeps receiving rows the environment skips, and a file that
        # carried them read as an episode of the batch's length
        self._replay_end = np.full(self.n_envs, -1, dtype=np.int64)

    # ------------------------------------------------------------------ core

    def reset(self, seed=None):
        """A fresh episode in every world. Returns (obs, state, avail).

        Episode e of world i is seeded seed + e * n_envs + i, so no two episodes
        of a run share a seed, and an explicit seed reproduces the whole batch --
        the Gymnasium contract, and what any replay or bisect depends on. Only an
        unseeded reset advances, past every episode a world has begun, those begun
        inside a step by auto_reset or reset_env included (reset_base), so successive
        batches differ.
        """
        playing = [int(self._vec.seed(i)) for i in range(self.n_envs)] if self._begun else None
        base = reset_base(seed, self._seed, playing, self.n_envs)
        self._begun = True

        seeds = base + np.arange(self.n_envs, dtype=np.int64)
        self._vec.reset(self._jlong(seeds.tolist()))
        self._maps = [_map_entry(self._vec.env(i)) for i in range(self.n_envs)]
        self._replay = []
        self._replay_start[:] = 0
        self._replay_end[:] = -1
        return self._read()

    def step(self, actions):
        """One decision in every world still in its episode.

        actions is (n_envs, n_agents), or that many flat. Returns
        (obs, state, avail, rewards, terminated, truncated): rewards (n_envs,
        n_agents), or (n_envs,) with common_reward; the flags (n_envs,) booleans.
        """
        acts = np.ascontiguousarray(actions, dtype=np.int32).reshape(-1)
        if acts.size != self.n_envs * self.n_agents:
            raise ValueError("actions must be (%d, %d), got %d values"
                             % (self.n_envs, self.n_agents, acts.size))
        if self._replay is not None:
            self._replay.append(acts.reshape(self.n_envs, self.n_agents).copy())

        self._vec.step(self._jint(acts))

        obs, state, avail = self._read()
        rewards = scalarised(self, np.asarray(self._vec.rewards(), dtype=np.float32).reshape(
            self.n_envs, self.n_agents).copy())
        terminated = np.asarray(self._vec.terminated()).astype(bool)
        truncated = np.asarray(self._vec.truncated()).astype(bool)
        if self._replay is not None:
            ended = (terminated | truncated) & (self._replay_end < 0)
            self._replay_end[ended] = len(self._replay)
        if self.auto_reset:
            # A world whose episode ended began the next inside this step: its rows and its map
            # are the new episode's from the next row on, as reset_env makes them
            for i in np.flatnonzero(terminated | truncated):
                self._restarted(int(i))
        return obs, state, avail, rewards, terminated, truncated

    def reset_env(self, i, seed=None):
        """A fresh episode in world i alone, for a loop of one's own."""
        s = int(self._vec.seed(i)) + self.n_envs if seed is None else int(seed)
        self._vec.resetEnv(int(i), s)
        self._restarted(int(i))

    def _restarted(self, i):
        """World i began a new episode: its map, and its replay rows from the next one on."""
        self._maps[i] = _map_entry(self._vec.env(i))
        if self._replay is not None:
            self._replay_start[i] = len(self._replay)
            self._replay_end[i] = -1

    def _read(self):
        n, a = self.n_envs, self.n_agents
        obs = np.asarray(self._vec.obs(), dtype=np.float32).reshape(n, a, self._obs_size).copy()
        state = np.asarray(self._vec.state(), dtype=np.float32).reshape(n, self._state_size).copy()
        avail = np.asarray(self._vec.avail(), dtype=np.int32).reshape(n, a, self._n_actions).copy()
        if self._norm is not None:
            obs, state = self._norm.obs(obs), self._norm.state(state)
        return obs, state, avail

    # ------------------------------------------------------- the macro report

    def at_decision_point(self):
        """(n_envs, n_agents) booleans: whether each learner's next action is its own choice."""
        return np.asarray(self._vec.atDecisionPoint()).astype(bool).reshape(self.n_envs, self.n_agents)

    def decided(self):
        """(n_envs, n_agents) booleans: whether the step just taken was each learner's own choice
        (False after a reset, where no step was taken)."""
        return np.asarray(self._vec.decided()).astype(bool).reshape(self.n_envs, self.n_agents)

    def macro_ticks(self):
        """(n_envs, n_agents): the ticks each learner's running macro has run, 0 with none."""
        return np.asarray(self._vec.macroTicks(), dtype=np.int64).reshape(self.n_envs, self.n_agents).copy()

    def describe_actions(self, agent_id=0):
        """Every action's name by index, for learner agent_id (SagaEnv.describe_actions)."""
        return [str(n) for n in self._vec.env(0).actionNames(int(agent_id))]

    # ------------------------------------------------------------- extras

    def get_env_info(self):
        return {
            "state_shape": self._state_size,
            "obs_shape": self._obs_size,
            "n_actions": self._n_actions,
            "n_agents": self.n_agents,
            "episode_limit": self.episode_limit,
            "n_envs": self.n_envs,
        }

    def episode_info(self, i):
        """What the end of world i's episode tells a runner: numbers only. Of the episode the last
        step's flags speak of: where it ended world i's episode, that one's, auto-reset or not."""
        return _episode_info(self._vec.figures(int(i)))

    def get_stats(self, i):
        """World i's statistics, the per-agent lists included, of the episode episode_info speaks of."""
        return _stats(self._vec.figures(int(i)))

    def episode_seed(self, i):
        """The seed of the episode world i is in: an automatic reset moves it on by n_envs."""
        return int(self._vec.seed(int(i)))

    def state_hash(self, i):
        """World i's determinism oracle."""
        return int(self._vec.env(int(i)).hash())

    def set_map_source(self, map_name, map_seed=None):
        """Every world's map from the next reset on (SagaEnv.set_map_source)."""
        seed_mode = self.map_seed if map_seed is None else str(map_seed)
        self._vec.setMapSource(str(map_name), seed_mode)
        self.map_name, self.map_seed, self.map_set_size, self._map_set = str(map_name), seed_mode, None, None

    def advance(self, t_env):
        """Moves to the map the schedule has due at t_env environment steps, if it is
        another: the next reset plays on it. Without a schedule, nothing."""
        due = None
        for t, source in self.map_schedule:
            if t <= t_env:
                due = source
        if due is not None and due != self.map_name:
            self.set_map_source(due)
        return self.map_name

    def obs_field_names(self, agent_id=0):
        """The name of every field of learner agent_id's observation, in its order."""
        return [str(n) for n in self._vec.env(0).obsFieldNames(int(agent_id))]

    def describe_obs(self, i, agent_id=0):
        """World i's observation of learner agent_id as {field name: value}, raw, before any
        normalising: for debugging and logging (SagaEnv.describe_obs)."""
        values = np.asarray(self._vec.env(int(i)).obs(int(agent_id)), dtype=np.float32)
        return dict(zip(self.obs_field_names(agent_id), (float(v) for v in values)))

    def map_info(self, i):
        """World i's map in the episode under way (SagaEnv.map_info)."""
        return _map_info(self._vec.env(int(i)))

    def set_learner_name(self, name):
        """What trained the learners, for a replay file's player names (SagaEnv.set_learner_name)."""
        self.learner_name = None if name is None else str(name)

    def save_replay(self, path="saga_replay.json", i=None):
        """Every world's episode since its last reset, as one saga-replay file (world i alone if given).

        The same format SagaEnv writes: the options, and per world its seed, its
        bots, its action rows and the state hash it has reached. A world that finished
        before the batch did keeps receiving rows the environment skips; its rows are
        cut at the step its episode ended, so the file's count IS the episode's length
        (a replay showed "282 / 1500" for an episode that was over at 282).
        """
        import json
        if self._replay is None:
            return
        worlds = range(self.n_envs) if i is None else [int(i)]
        episodes = []
        for w in worlds:
            end = int(self._replay_end[w]) if self._replay_end[w] >= 0 else len(self._replay)
            actions = [row[w].tolist() for row in self._replay[int(self._replay_start[w]):end]]
            seed = self.episode_seed(w)
            episodes.append({"world": int(w), "seed": seed, "actions": actions,
                             "hash": self.state_hash(w), "map": self._maps[w],
                             **_episode_start(self.scripted[w], self._vec.placementOf(int(w), seed))})
        # The bots and the map are per EPISODE: a batch may hold a different one in every world.
        maps = _map_texts([(self._maps[w], self._vec.env(w).map()) for w in worlds], self._vec.env(0).gameDir())
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(_replay_file(self, maps, episodes), f)

    def export(self, folder):
        """The JAX version's export of this environment's scenario: its path in `folder`, the folder the
        exports are kept in. The file is named by the hash of what it was made from, written whole where
        no file of that name is there and reused where one is (the same name is the same export).
        Making it resets the first world many times, so reset the environment before it plays again."""
        import os
        from saga.sim.rl import Export
        jenv = self._vec.env(0)
        record = _replay_record(self)
        path = os.path.join(folder, str(Export.name(jenv, record)))
        if not os.path.isfile(path):
            data = bytes(Export.bytes(jenv, None, record))
            os.makedirs(folder, exist_ok=True)
            part = path + ".part"
            with open(part, "wb") as f:
                f.write(data)
            os.replace(part, path)
        return path

    def close(self):
        pass


def reset_base(seed, first, playing, n_envs):
    """World 0's seed at a reset, the one rule of both vector environments (VecSagaEnv, VecSagaJax):
    seed where one is given; first (the constructor's seed) at the first reset; otherwise past every
    episode a world has begun, playing being each world's present seed: the next row of seed +
    e * n_envs + i above the highest e any world reached. A world that began episodes inside a step
    (auto_reset, reset_env) moves on by n_envs each time, so a count of resets alone would hand out
    its seeds again."""
    if seed is not None:
        return int(seed)
    if playing is None:
        return int(first)
    return max(int(s) - i for i, s in enumerate(playing)) + n_envs


def scalarised(env, rewards):
    """A batch's rewards (n_envs, n_agents) as the environment hands them: each learner's, or with
    common_reward one a world, their sum or, with reward_scalarisation "mean", their mean."""
    if not env.common_reward:
        return rewards
    return rewards.mean(axis=1) if env.reward_scalarisation == "mean" else rewards.sum(axis=1)


def _replay_record(env):
    """The replay's record the export carries (its "replay"), as JSON: what a replay file of the
    export's episodes needs that only the game knows, so a JAX door writes the game's file from it
    alone (pysaga.jaxenv.replay). "head" is the file's head (_replay_head: its format, the game's
    numbers and the options, but the learner's name, which the door that writes the file gives);
    "start" what an episode says of its start beside its seed and placement (_episode_start: world
    0's bots by their specs as given, a trained policy's with its file's path and hash, the export
    being world 0's); "entries" every map the export holds, in its order, as an episode records its
    map, and "texts" the texts of those not generated (_export_maps), which a file holds under "maps"."""
    import json
    entries, texts = _export_maps(env._vec.env(0), env._map_set)
    return json.dumps({"head": _replay_head(env, [env.scripted[0]]), "start": _episode_start(env.scripted[0], None),
                       "entries": [_recorded_map(e) for e in entries], "texts": texts}, sort_keys=True)


def _starts(env, starts):
    """Where a reset takes its start: None, drawn from its seed; "bank", the bank's entry of the seed
    on the map the seed plays (VecEnv.setStarts with StartBank.each's placements, one bank per map
    of a set), refused with a map that changes by episode or by schedule. Set once, before the
    first reset."""
    if starts is None:
        return None
    if starts != "bank":
        raise ValueError("starts is None or \"bank\", not %r" % (starts,))
    if env.map_seed == "episode" or env.map_schedule:
        raise ValueError("starts=\"bank\" holds the starts of known maps: give no map_seed=\"episode\" and no map_schedule")
    from saga.sim.rl import StartBank
    jpype = env._jpype
    env._vec.setStarts(jpype.JArray(jpype.JLong, 2)([b.placements for b in StartBank.each(env._vec.env(0))]))
    return starts


def _schedule(spec):
    """[(steps, source)] in order of steps, from "0:gen:arena|500000:gen:forest" or a
    list of pairs. A source may hold colons; the steps are what comes before the first."""
    if spec is None or spec == "":
        return []
    items = spec.split("|") if isinstance(spec, str) else list(spec)
    out = []
    for item in items:
        if isinstance(item, str):
            if ":" not in item:
                raise ValueError("a map_schedule entry is steps:source, not %r" % item)
            t, source = item.split(":", 1)
        else:
            t, source = item
        try:
            t = int(t)
        except ValueError:
            raise ValueError("a map_schedule entry starts with a number of steps, not %r" % (t,))
        out.append((t, str(source).strip()))
    return sorted(out, key=lambda e: e[0])
