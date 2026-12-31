"""EPyMARL environment for Saga Online.

Implements src/envs/multiagentenv.py from uoe-agents/epymarl as that file defines
it, including the Gymnasium-style five-tuple from step() and reset(seed, options).

Written against EPyMARL main. Older PyMARL-era forks return a three-tuple from step
and assume a scalar team reward; if your checkout is one of those, the differences
are the step signature and common_reward handling, nothing structural.

Why a native environment rather than the gymma wrapper: gymma's
get_avail_agent_actions returns all ones, and this game has a great many genuinely
unavailable actions -- abilities on cooldown, not yet learned, below their stat
minimum, or simply absent from the hotbar, plus dead and stunned agents. Expressing
those is the whole point of the mask.
"""

import numbers
import numpy as np

from . import bridge


#: Accepted values for `mode`, with the aliases each one answers to.
#:
#: The modes are the game's (saga.map.Modes, read through the JVM by _scenario):
#: a mode's short name (dm, tdm, dom, ctf, ma) or its long one, with an underscore
#: where it reads better (team_deathmatch, monster_attack), and "duel" for dm.
#: No second list is kept here, so the names accepted cannot drift from the game's.
MODES = ("duel", "a mode's short or long name: saga.map.Modes")


class MultiAgentEnv(object):
    """Minimal stand-in so pysaga imports without EPyMARL on the path."""
    pass


try:                                     # prefer the real base class when present
    from envs.multiagentenv import MultiAgentEnv          # noqa: F811
except Exception:                                          # pragma: no cover
    pass


# The map an environment plays when none is named: one shipped map, the same as Java's
# saga.sim.rl.MapSource.DEFAULT_MAP (the conformance holds the two equal).
DEFAULT_MAP = "Stoneybridge"


class SagaEnv(MultiAgentEnv):

    def __init__(self, map_name=DEFAULT_MAP, seed=None, root=None,
                 common_reward=False, reward_scalarisation="sum",
                 observability="full", progression=False, reward="dense",
                 mode="duel", team_size=2, players=None, classes=None, scripted=None, kit="dealt", loadout=None, map_seed="fixed",
                 map_set_size=None, map_schedule=None, monsters=0, frame_skip=4, normalise=None,
                 time_limit=300, score_limit=None, cutoff=None, lives=5, pool=None, zero_sum="none",
                 action_space="primitive", masks=None, mask_fn=None, macro_interrupts=None, macro_check=0,
                 awaits=None, **kwargs):
        """
        awaits names the learners whose action at a step may be -1, no decision: the
        learner then decides nothing new, and its running macro runs on (its decision point
        stays open) or its movement holds. A list of agent ids, or "all". It is what a slow
        decider needs, a large model (pysaga.models); every other learner gives an action at
        every step, and -1 is refused.

        action_space is "primitive" (the default: every action a single input, a key or a
        click's one step) or "macro" (a player's clicks: a step, a walk to a region or a
        landmark, a cast on a character followed until it ends, an untargeted use, and the
        same shop, learning and item actions). A macro runs over many decisions; while it
        runs, an agent's mask is CONTINUE alone, and it decides again when the macro ends,
        when one of `macro_interrupts` fires ("damaged", "enemy_seen", "ally_down",
        "low_health(0.3)"), or every `macro_check` decisions (0: never). describe_actions()
        names every action. `masks` narrows what the macro layout offers at a decision,
        built-in masks by name, a parameter in brackets or as a tuple ("ready_only",
        ("engage_radius", 400)), or one string of them separated by ";" (a command line's
        form: "ready_only;engage_radius(400)"); `mask_fn(env, agent_id, mask) -> mask` is a mask of your
        own, applied after them, which can only remove actions. An unknown name is refused.
        at_decision_point(), decided() and macro_ticks() report per agent; nothing of it
        is in the episode's info.

        zero_sum makes what the sides receive sum to zero, applied to whatever `reward`
        gives, after the win is priced: "none" (the default, the reward as it is),
        "opponents" (each agent's reward less the mean over the other sides of each side's
        mean: the sides' means sum to zero), "all" (less the mean over all agents: all sum
        to zero) or "team" (its side's total less the mean of the other sides' totals, the
        same for every member). Refused with fewer than two sides (Monster Attack), with
        common_reward and with a Python reward.

        map_name is where the map comes from: a map of the game folder
        ("Stoneybridge"), a map file ("/path/to/map.json"), or the generator
        ("gen:forest:trees=120", with an optional "@seed"). map_seed says how often
        it changes: "fixed" (one map; a generated one from its own seed) or
        "episode" (a generated map for every episode, from a seed drawn from the
        episode's, so the episode's seed names its map). set_map_source changes it
        between episodes -- a curriculum. A set of maps: map_name a list of maps, or
        map_seed="set" with map_set_size K (64 where not given, at most 1,024), K
        maps the generator makes from map_name; an episode of seed s plays map
        s mod K, the rule the JAX version takes too.

        observability selects the observation function, and nothing else. The
        transition function is identical in every mode, so the environment is a
        stochastic game under "full" and a partially observable stochastic game
        otherwise -- the same game, observed differently.

        Accepts either a spec string or a mapping:

            "full"                          every agent sees everything
            "screen"                        the 900 x 600 px picture round it, walls or none
            "screen+minimap"                all a player's screen shows: the mini map tells
                                            where everybody else is, and on which side
            "los"                           an unobstructed line, at any distance
            "sight:300"                     line of sight within 300 px
            "cone:300:90"                   a 90 degree forward cone
            "squad:300"                     sight, team mates always reporting
            "hearing:300:600"               see to 300, hear position to 600
            "radar:300"                     see to 300, know something exists

            {"mode": "sight", "range": 300}
            {"channels": [
                {"range": 300, "line_of_sight": True, "reveals": "all"},
                {"range": 800, "reveals": "existence|position"},
            ]}

            {"range": 300, "line_of_sight": True}    one channel, field by field

        The observation vector is the same width in every mode: an entity that
        cannot be seen is zeroed and flagged rather than dropped, so network
        shapes do not depend on the setting and a policy cannot read the mode off
        its own input size.

        Each channel grants a set of REVEAL GROUPS -- existence, position, health,
        side, figure, status (and identity, side and figure together) -- and an
        observer's knowledge is the union over the channels that admit the target. So "I can hear roughly where you are but
        not what condition you are in" is expressible, and a group that is not
        revealed is zeroed with its own known flag saying so.

        reward selects R(s, a, s'). A name or a dict of weights runs in Java and
        costs nothing; a callable runs here and costs 4-13 microseconds a decision,
        which is invisible under training and ruinous inside a Java planning loop.

            "dense"                        the default, and what every result so far
                                           was measured against
            "sparse"                       kills and deaths only
            {"kill": 1, "death": -1}       a linear combination, still in Java
            "kill:1,death:-1"              the same as text, for a command line
            f(prev, actions, next, env)    anything at all, in Python

        A callable receives both GameState objects and returns one value per agent.
        Shaping, potentials and normalisation are deliberately absent: they belong
        to the learner, not to the definition of the game.

        It describes the present moment only. Nothing here remembers where an
        enemy went -- that is the agent's job, and it is what a recurrent policy
        is for. An observation carrying history would be a function of the
        trajectory rather than of the state.

        kit is "dealt" (each type's fire kit, the default) or "basic": the weapon
        strike alone, which is what a character has in the real client -- the kit
        a policy needs if it is to play there (neural:<file>).

        classes names slots' classes in place of the mode's ({slot: "warrior" or
        "magician"}): each mode otherwise gives warriors and magicians by slot. A
        named class is dealt its kit, and a loadout and the kit are judged for it.
        The game refuses, with the reason, a slot out of range and another name. A
        replay file carries it. From a config file only, as loadout.

        loadout gives slots their own abilities and weapon, in place of the kit:
        {slot: {"abilities": [n, ...], "weapon": n}}, either key optional. abilities
        are up to nine ability numbers in hotbar order (0 is the weapon strike); the
        game's built-in bots cast the first. weapon is an equipment number of the
        slot's type (else its type's cheapest). The game refuses, with the reason, a
        bar no character could hold, a weapon it could not wield, a slot out of
        range, and abilities with progression=True. A replay file carries it. From a
        config file only: on a command line it would be a string, which is refused.

        monsters fills the first n of the map's monster homes (0, the default, is
        none): characters the world drives, hostile to every agent, after the
        agents' slots. Each is another block of the observation and another action
        target; a kill of one counts in npcKills, which the "npc_kill" reward term
        weighs and "kill" does not. A map with fewer homes is refused at reset.

        scripted gives slots to the game's own bots (melee, kite, kite:MIN:MAX,
        hold, chase, flee, capture, defend), so a learner faces a fixed opponent:

            "melee"                  every slot but the first is a melee bot
            ["melee", "kite"]        slots 1, 2, ... in order
            {0: "melee"}             slot 0 is the bot; the learner is slot 1
            "0:melee"                the same as a string, for a command line:
                                     entries "slot:name" separated by commas,
                                     and "|" between names to spread over worlds

        The learners are the slots left over, and everything here -- n_agents,
        observations, masks, rewards, stats -- counts and indexes them alone. A
        learner still observes every character, bots included, so the observation
        is the same width whether an opponent is scripted or learned.
        """
        # An unrecognised keyword is REFUSED, not absorbed.
        #
        # EPyMARL hands an environment whatever sits under env_args in the yaml, so
        # this is exactly where a typo arrives -- and `**kwargs` swallowed it.
        # mode, team_size and reward were reachable here and unreachable through
        # saga_wrapper for that reason: the wrapper listed the arguments it
        # forwarded, three were missing from the list, and tdm could not be trained
        # from a config at all while every config that asked for it ran a duel.
        #
        # The named parameters above are the one enumeration; the wrapper forwards
        # rather than repeating them.
        if kwargs:
            raise TypeError(
                "unknown argument(s) %s -- accepted: %s"
                % (", ".join(sorted(repr(k) for k in kwargs)),
                   "map_name, seed, root, common_reward, reward_scalarisation, "
                   "observability, progression, reward, mode, team_size, players, classes, scripted, kit, loadout, map_seed, "
                   "map_set_size, map_schedule, monsters, frame_skip, normalise, time_limit, score_limit, cutoff, lives, pool, zero_sum, "
                   "action_space, masks, mask_fn, macro_interrupts, macro_check, awaits"))
        if map_schedule:
            # The schedule moves on with the environment steps the RUNNER counts:
            # the vectorised runner calls VecSagaEnv.advance, and nothing tells a
            # single environment the step count. Refused rather than ignored.
            raise ValueError("map_schedule needs the vectorised environment (runner=vec), "
                             "which is told the step count; this one would play map_name throughout")

        # The inputs standardised for learning (pysaga.normalise): what get_obs and get_state
        # return, from fixed statistics in a file. describe_obs stays raw; a bot in a scripted
        # slot reads the world through its own encoder and its own file's statistics
        from .normalise import for_environment
        self.normalise = None if normalise is None else str(normalise)
        self._norm = None if normalise is None else for_environment(normalise)

        bridge.start_jvm(root)
        import jpype
        import jpype.imports                                # noqa: F401
        from saga.sim.rl import SagaEnv as JSagaEnv, Scenario

        self._jpype = jpype
        self.common_reward = common_reward
        self.reward_scalarisation = reward_scalarisation

        from saga.sim.rl import Observability

        # mode picks the scenario: "duel" is the 1v1 deathmatch every result so far
        # used; "tdm" and "dom" are team modes and spawn from the map's own points,
        # without which both sides would start mixed together.
        #
        # An unknown name THROWS rather than falling through to the duel. It used
        # to, and a typo in a yaml then trained a 1v1 for a week while every log
        # line said "tdm" -- the same failure the reward names are strict about,
        # and for the same reason: a run that looked like it measured something it
        # did not.
        self.loadout = _loadout(loadout)
        map_set = _map_set(map_name, map_seed, map_set_size)
        self.players = int(players or 0)
        self.classes = _classes(classes)
        scenario = _scenario(Scenario, mode, _first_map(map_name, map_set), team_size, progression, kit, monsters,
                             frame_skip, time_limit, score_limit, cutoff, lives, self.loadout, pool, self.players, self.classes)
        self.round = _round_record(scenario)
        self.pool = int(scenario.poolCapacity)

        self.mode = mode
        self.monsters = int(monsters)
        self.frame_skip = int(scenario.frameSkip)
        self.map_name = map_name
        self.team_size = int(team_size)
        self.kit = kit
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
        self.progression = bool(progression)

        _record_space(self, action_space, masks, macro_interrupts, macro_check)
        space = _action_space(self, mask_fn)
        self._env = JSagaEnv(bridge.repo_root(root), scenario, obs_spec, space)
        self.map_seed = str(map_seed)
        self.map_set_size = None if map_set_size is None else int(map_set_size)
        if map_set is not None:
            self._env.setMapSource(map_set)
        elif self.map_seed != "fixed":
            self._env.setMapSource(map_name, self.map_seed)    # refused here, by name, if no map

        # Bots in the slots `scripted` names; the learners are the rest. Read
        # BEFORE the counts below, which are the learners'.
        for slot, spec in scripted_specs(scripted, int(self._env.nSlots()), 1)[0].items():
            self._env.setScripted(slot, spec)
        self.scripted = {slot: spec for slot, spec in
                         scripted_specs(scripted, int(self._env.nSlots()), 1)[0].items()}
        for k in _awaits(awaits, int(self._env.nAgents())):
            self._env.awaitDecisions(k)

        self.n_agents = int(self._env.nAgents())
        self.episode_limit = int(self._env.episodeLimit())
        self._obs_size = int(self._env.obsSize())
        self._state_size = int(self._env.stateSize())
        self._n_actions = int(self._env.totalActions())

        from saga.sim.rl import RewardFunction
        self._reward_fn = None
        fn = _reward(RewardFunction, reward)
        if fn is None:
            # Python-side: the Java default keeps running, and its answer is
            # discarded. Cheaper than a Java callback and keeps user code here.
            self._reward_fn = reward
        else:
            self._env.setReward(fn)
        self.reward_name = ("custom" if self._reward_fn
                            else str(self._env.reward()))
        self.zero_sum = _zero_sum(self._env, zero_sum, self._reward_fn is not None, common_reward)

        self._seed = 0 if seed is None else int(seed)
        self._episode = 0
        self._replay = None
        self._saved_replay = None

    # ------------------------------------------------------------------ core

    def reset(self, seed=None, options=None):
        """Returns (observations, info), as EPyMARL's base class documents.

        An explicit seed reproduces that exact episode, which is the Gymnasium
        contract and what any replay or bisect depends on. Only an unseeded reset
        advances, so successive training episodes differ.
        """
        if seed is not None:
            episode_seed = int(seed)
            self._seed = episode_seed
            self._episode = 0
        else:
            episode_seed = self._seed + self._episode
            self._episode += 1

        # A placement given (options={"placement": p}) starts the episode there, as a bank's entry
        # does; a replay file records it, and pysaga.replay starts the episode again from it
        placement = (options or {}).get("placement")
        if placement is None:
            self._env.reset(episode_seed)
        else:
            self._env.reset(int(placement), episode_seed)
        self._replay = {"seed": int(episode_seed), "actions": [], "map": _map_entry(self._env),
                        "placement": None if placement is None else int(placement)}
        return self.get_obs(), self.get_env_info()

    def set_map_source(self, map_name, map_seed="fixed"):
        """Where the map comes from from the next reset on (see __init__): a curriculum's step."""
        self._env.setMapSource(str(map_name), str(map_seed))
        self.map_name, self.map_seed, self.map_set_size = str(map_name), str(map_seed), None

    def slot_of(self, agent_id):
        """The world slot learner agent_id stands in: the slots left over by `scripted`,
        in order. GameState arrays -- what a Python reward reads -- are indexed by slot."""
        return int(self._env.slotOf(int(agent_id)))

    def map_info(self):
        """The map of the episode under way: its source, the generator's seed (-1 for
        a map that is a name or a file), its name and its simHash."""
        return _map_info(self._env)

    def step(self, actions):
        """Returns (obs, reward, terminated, truncated, info)."""
        actions = [int(a) for a in actions]
        if self._replay is not None:
            self._replay["actions"].append(actions)

        self._env.step(self._jpype.JArray(self._jpype.JInt)(actions))

        if self._reward_fn is None:
            rewards = [float(r) for r in self._env.rewards()]
        else:
            rewards = list(self._reward_fn(self._env.prevState(), actions,
                                           self._env.world().state(), self))
            rewards = [float(r) for r in rewards]
        reward = self._scalarise(rewards) if self.common_reward else rewards

        terminated = bool(self._env.terminated())
        truncated = bool(self._env.truncated())

        info = {}
        if terminated or truncated:
            info.update(self.episode_info())
            # PyMARL-family runners look for this key to separate a real terminal
            # state from a time limit, which must not be bootstrapped the same way.
            info["episode_limit"] = truncated

        return self.get_obs(), reward, terminated, truncated, info

    def episode_info(self):
        """What the end of an episode tells the runner: numbers only.

        EPyMARL's runners SUM every entry of this dict over the episodes of a batch
        and log the mean, so an entry that is not a number breaks training at the
        first episode -- which the per-agent lists get_stats() gained for the
        balance work did: `unsupported operand type(s) for +: 'int' and 'list'`.
        The lists stay in get_stats() for a direct caller; this hands the runner
        the summed keys and, in place of `winner` (a team NUMBER, whose sum means
        nothing), one flag per team and one for a draw -- so `test_win_team1_mean`
        in the log IS that team's win rate, which the summed kills could never give.
        """
        return _episode_info(self._env)

    def _scalarise(self, rewards):
        if self.reward_scalarisation == "mean":
            return float(sum(rewards) / len(rewards))
        return float(sum(rewards))

    # ------------------------------------------------------- observations

    def get_obs(self):
        return [self.get_obs_agent(i) for i in range(self.n_agents)]

    def get_obs_agent(self, agent_id):
        obs = np.asarray(self._env.obs(int(agent_id)), dtype=np.float32).copy()
        return obs if self._norm is None else self._norm.obs(obs)

    def get_obs_size(self):
        return self._obs_size

    def get_state(self):
        state = np.asarray(self._env.state(), dtype=np.float32).copy()
        return state if self._norm is None else self._norm.state(state)

    def get_state_size(self):
        return self._state_size

    # ------------------------------------------------------------ actions

    def get_avail_actions(self):
        # Every agent's mask in one question of the state the actions meet (SagaEnv.availActionsFlat)
        flat = np.asarray(self._env.availActionsFlat(), dtype=np.int64)
        return list(flat.reshape(self.n_agents, -1).copy())

    def get_avail_agent_actions(self, agent_id):
        # Through the buffer protocol, not element by element: boxing 109 Java ints
        # into Python ints cost 58 us per agent, which was four fifths of a whole
        # environment step. The runner turns it into a tensor either way.
        return np.asarray(self._env.availActions(int(agent_id)), dtype=np.int64).copy()

    def get_total_actions(self):
        return self._n_actions

    def describe_actions(self, agent_id=0):
        """Every action's name, by index, for learner agent_id: the layout's groups
        ("move:N", "use_on:a1" / "region:3,2", "use_on:4:a1", "learn:7", ...), a target
        named by the slot its observation block describes."""
        return [str(n) for n in self._env.actionNames(int(agent_id))]

    def awaiting(self):
        """The learners that may be given no decision (-1), as the game holds them (see awaits)."""
        return [k for k in range(self.n_agents) if bool(self._env.awaitsDecisions(k))]

    def at_decision_point(self):
        """Per learner, whether its next action is its own choice: always in the primitive
        layout; in the macro layout False while a macro runs between its decision points."""
        return [bool(self._env.atDecisionPoint(i)) for i in range(self.n_agents)]

    def decided(self):
        """Per learner, whether the step just taken was its own choice and not a forced CONTINUE."""
        return [bool(self._env.decided(i)) for i in range(self.n_agents)]

    def macro_ticks(self):
        """Per learner, the ticks its running macro has run, 0 with none."""
        return [int(self._env.macroTicks(i)) for i in range(self.n_agents)]

    # ------------------------------------------------------------- extras

    def describe_obs(self, agent_id=0):
        """The observation as {field name: value}, for debugging and logging.

        Built from the same table the encoder writes from, so it cannot disagree
        with the real vector. Costs nothing during training -- it is only ever
        built when asked.
        """
        names = [str(n) for n in self._env.obsFieldNames(int(agent_id))]
        # Raw, whatever normalise is: a person reads a field by its name, and a normalised number
        # under a name such as health means nothing (get_obs_agent hands the learner's)
        values = np.asarray(self._env.obs(int(agent_id)), dtype=np.float32)
        return dict(zip(names, (float(v) for v in values)))

    def get_env_info(self):
        return {
            "state_shape": self.get_state_size(),
            "obs_shape": self.get_obs_size(),
            "n_actions": self.get_total_actions(),
            "n_agents": self.n_agents,
            "episode_limit": self.episode_limit,
        }

    def get_stats(self):
        """Episode statistics.

        The four summed keys are what EPyMARL logs and they keep their meaning. They
        are also useless on their own for balance: in a symmetric duel one agent's
        kill is the other's death, so the sums are equal by construction and no win
        rate can be read out of them. Hence the per-agent lists and the winner.

        `winner` is a TEAM, which is the same question in every mode -- deathmatch
        gives each character its own side, so the duel's agents are already teams 1
        and 2. It is 0 when the episode ran out of time without a decision, which is
        a distinct outcome from a draw and should not be folded into one.
        """
        return _stats(self._env)

    def render(self):
        raise NotImplementedError("saga.sim is headless; render via the game client")

    def close(self):
        pass

    def seed(self, seed=None):
        if seed is not None:
            self._seed = int(seed)
        return self._seed

    def set_learner_name(self, name):
        """What trained the learners -- an algorithm's name -- for a replay file's
        player names. The runner says it; nothing in the environment knows it."""
        self.learner_name = None if name is None else str(name)

    def replay_env(self):
        """The options this environment was built with, as a replay file records them."""
        return _replay_env(self)

    def save_replay(self, path="saga_replay.json"):
        """The episode since the last reset, as a saga-replay file.

        The environment's options, the seed, the bots, the action sequence and the
        state hash the episode has reached: the simulation is deterministic, so that is the
        whole episode, and pysaga.replay rebuilds the environment from the
        file, replays it and checks the hash. EPyMARL calls this after an
        evaluation run started with save_replay=True.
        """
        import json
        if self._replay is None:
            return
        episodes = [{"world": 0, "seed": self._replay["seed"], "actions": self._replay["actions"],
                     "hash": int(self._env.hash()), "map": self._replay["map"],
                     **_episode_start(self.scripted, self._replay["placement"])}]
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(_replay_file(self, _map_texts([(self._replay["map"], self._env.map())], self._env.gameDir()), episodes), f)

    # --------------------------------------- beyond the EPyMARL interface

    def save_state(self):
        """Saves the episode: the world, and a copy of each scripted bot with its memory.

        Enables planning and search, not just resets. Refused between a decision's
        begin and end, and for a bot that cannot be copied (SagaEnv.saveState).
        """
        self._env.saveState()
        self._saved_replay = None if self._replay is None else (self._replay, len(self._replay["actions"]))

    def load_state(self):
        """Puts the episode back as it was saved.

        The world and the bots come back; the decision count, the end flags, the
        winner and the totals are read from the world, so they come back with it;
        the rewards are zero, since there is no last step. The actions recorded for
        the replay since the save are dropped too, so a replay saved afterwards
        holds the future that was actually played.
        """
        self._env.loadState()
        if self._saved_replay is not None:
            replay, recorded = self._saved_replay
            del replay["actions"][recorded:]
            self._replay = replay

    def state_hash(self):
        """The determinism oracle. Identical inputs must give an identical trace."""
        return int(self._env.hash())


# A replay file's version. 2: every episode names its map (source, the generator's
# seed, simHash), and a map that is a name or a file travels in the file ("maps"),
# so a shipped map changed or retired later does not change what the file replays.
def replay_version():
    """The replay format this build writes and reads: the game's own (ReplayFile.VERSION), never a
    second number here. 2: every episode names its map; 3: the loadout."""
    import jpype
    return int(jpype.JClass("saga.sim.rl.ReplayFile").VERSION)


def _episode_start(scripted, placement):
    """What a replay file says of an episode's start beside its seed, the one writer both
    environments share: its bots by slot, the placement it began from where one was given (a bank's
    entry; else drawn from the seed), and each trained slot's policy file's hash
    (Export.policyHash), by which the game refuses a file at that path that is another policy."""
    import jpype
    export = jpype.JClass("saga.sim.rl.Export")
    out = {"scripted": {str(k): v for k, v in scripted.items()}}
    if placement is not None:
        out["placement"] = int(placement)
    policies = {str(k): str(export.policyHash(v)) for k, v in scripted.items() if export.filed(v)}
    if policies:
        out["policies"] = policies
    return out


def _awaits(awaits, n_agents):
    """The learners that may be given no decision, as a sorted list: none, "all" or a list of ids."""
    if awaits is None or awaits == []:
        return []
    if awaits == "all":
        return list(range(n_agents))
    if isinstance(awaits, str):
        raise ValueError("awaits is a list of agent ids or \"all\", not %r" % (awaits,))
    ids = sorted(set(int(k) for k in awaits))
    bad = [k for k in ids if k < 0 or k >= n_agents]
    if bad:
        raise ValueError("awaits names agents %s; the learners are agents 0 to %d" % (bad, n_agents - 1))
    return ids


def _replay_head(env, scripted):
    """A replay file's head, the one writer of it: its format, the game's numbers it was played
    under (World.DYNAMICS, GameState.SCHEMA, which the recorded hash covers, and Bots.VERSION where
    an episode plays a built-in bot, Bots.isBuiltin; scripted is each episode's bots by slot) and the options but the learner's name, which the
    file's writer adds. SagaEnv's and VecSagaEnv's files take it, and an export's replay record
    carries it (VecSagaEnv.export), from which a JAX door writes the file without Java. The numbers
    refuse nothing: ReplayFile.across says how they differ when the file is read."""
    import jpype
    bots = jpype.JClass("saga.sim.rl.Bots")
    builtin = any(bots.isBuiltin(spec) for one in scripted for spec in one.values())
    return {"format": "saga-replay", "version": replay_version(),
            "dynamics": int(jpype.JClass("saga.sim.World").DYNAMICS),
            "schema": int(jpype.JClass("saga.sim.GameState").SCHEMA),
            **({"bots": int(bots.VERSION)} if builtin else {}),
            "env": {k: (_shown(v) if k == "map_name" else v) for k, v in _replay_env(env).items() if k != "learner"}}


def _shown(source):
    """A map source, a list of them or a bot's spec as a replay file records it: by name, never by
    folder, through the game's one writer of that form (ReplaySources.shown)."""
    import jpype
    shown = jpype.JClass("saga.sim.rl.ReplaySources").shown
    return [str(shown(s)) for s in source] if isinstance(source, (list, tuple)) else str(shown(source))


def _said(source):
    """A map source as a message says it, through the game's one rule (MapSource.said): a map given by
    its text by the start of its hash, never its JSON; any other as written."""
    import jpype
    return str(jpype.JClass("saga.sim.rl.MapSource").said(str(source)))


def _recorded_map(entry):
    """An episode's map entry as a replay file records it: its source by name (_shown)."""
    return dict(entry, source=_shown(entry["source"]))


def _replay_file(env, maps, episodes):
    """A whole replay file, the one writer SagaEnv.save_replay and VecSagaEnv.save_replay share: the
    head (_replay_head), the learner's name, the maps and the episodes."""
    head = _replay_head(env, [e["scripted"] for e in episodes])
    episodes = [dict(e, map=_recorded_map(e["map"])) if e.get("map") else e for e in episodes]
    return dict(head, env=dict(head["env"], learner=getattr(env, "learner_name", None)), maps=maps, episodes=episodes)


def render_environment(env):
    """The environment a game look's render child builds its world from, as text: a replay file
    (the one writer, _replay_file) of one episode with no action, of the map the environment
    plays now, seed 0. A frame's state comes whole with its request, so nothing of an episode
    is in it: every episode of one map gives the same text, and another map another text (the
    child's key, frames.GameLook)."""
    import json
    entry = _map_entry(env._env)
    episodes = [{"world": 0, "seed": 0, "actions": [], "map": entry, **_episode_start(env.scripted, None)}]
    return json.dumps(_replay_file(env, _map_texts([(entry, env._env.map())], env._env.gameDir()), episodes), sort_keys=True)


def _replay_env(env):
    """A replay file's "env": the options an environment was built with, the one writer that
    SagaEnv.replay_env and VecSagaEnv.save_replay share, so an option is recorded once."""
    return {"map_name": env.map_name, "map_seed": env.map_seed,
            **({"map_set_size": env.map_set_size} if getattr(env, "map_set_size", None) is not None else {}),
            "mode": env.mode, "team_size": env.team_size,
            # Deathmatch's players, named only where the option was given (0: the mode's own)
            **({"players": env.players} if getattr(env, "players", 0) else {}),
            # The slots' classes, named only where the option was given (none: the mode's own)
            **({"classes": {str(k): v for k, v in env.classes.items()}} if getattr(env, "classes", None) else {}),
            "kit": env.kit, "progression": env.progression,
            "monsters": env.monsters, "frame_skip": env.frame_skip, "observability": env.observability, **env.round,
            # The ability pool's rows, named only where the scenario names another than the default
            **({"pool": env.pool} if env.pool != int(_pool_default()) else {}),
            "reward": env.reward_name, "zero_sum": env.zero_sum, "learner": getattr(env, "learner_name", None),
            # The normaliser by its content, never its folder (pysaga.normalise.named)
            "normalise": _normaliser_named(env),
            # The macro layout only, with what decides which recorded actions count (its interrupts
            # and check). A user's mask_fn cannot travel: the file says one was applied, and a reader
            # drops the flag -- the recorded actions never ask a mask again, so the episode replays
            **({"action_space": env.action_space, "masks": env.masks, "macro_interrupts": env.macro_interrupts,
                "macro_check": env.macro_check} if env.action_space != "primitive" else {}),
            **({"mask_fn_applied": True} if getattr(env, "mask_fn", None) is not None else {}),
            # Only where one was given: an older pysaga builds its environment from these options and
            # refuses one it does not know, so a file without a loadout stays readable by it
            **({"loadout": {str(k): v for k, v in env.loadout.items()}} if env.loadout else {}),
            # The learners that may be given no decision (-1), a large model's (pysaga.models): only where any
            **({"awaits": env.awaiting()} if hasattr(env, "awaiting") and env.awaiting() else {})}


def _normaliser_named(env):
    """The normaliser the environment applies, named by the bytes it loaded (pysaga.normalise.named)."""
    from .normalise import named
    return named(getattr(env, "_norm", None))


def _spec(item, what):
    """A mask's or an interrupt's name as the game reads it: "name", "name(p)", or a tuple (name, p, ...)."""
    if isinstance(item, str):
        return item
    if isinstance(item, (tuple, list)) and item and isinstance(item[0], str):
        params = []
        for p in item[1:]:
            if not isinstance(p, numbers.Real) or isinstance(p, bool):
                raise ValueError("%s %r: a parameter is a number, not %r" % (what, item[0], p))
            params.append(repr(int(p)) if float(p).is_integer() else repr(float(p)))
        return "%s(%s)" % (item[0], ",".join(params))
    raise ValueError("%s is a name or a tuple (name, parameter, ...), not %r" % (what, item))


def _specs(items, what):
    """Masks or interrupts as a list of names, or one string of them separated by ";" -- the form a command
    line gives (sacred hands a list there over as a string): "ready_only;engage_radius(600)"."""
    if not items:
        return []
    if isinstance(items, str):
        return [s.strip() for s in items.split(";") if s.strip()]
    return [_spec(i, what) for i in items]


def _record_space(env, action_space, masks, macro_interrupts, macro_check):
    """The action space's options as an environment records them: the one place both environments read them."""
    env.action_space = str(action_space)
    env.masks = _specs(masks, "a mask")
    env.macro_interrupts = _specs(macro_interrupts, "an interrupt")
    env.macro_check = int(macro_check or 0)


def _action_space(env, mask_fn):
    """The game's ActionSpace from the options _record_space recorded: refused, by the game, for an
    unknown layout, mask or interrupt, and for masks on the primitive layout. A mask_fn becomes a
    MaskFunction the game calls in its combiner, after the named masks, with the state the actions
    meet; whatever it adds is taken back."""
    import jpype
    from saga.sim.rl import ActionSpace, ActionLayout
    layout = ActionLayout.of(env.action_space)
    if layout == ActionLayout.PRIMITIVE:
        if env.masks or env.macro_interrupts or env.macro_check or mask_fn is not None:
            raise ValueError("masks, mask_fn, macro_interrupts and macro_check are the macro layout's (action_space=\"macro\")")
        return ActionSpace.PRIMITIVE
    space = ActionSpace.macro(jpype.JArray(jpype.JString)(env.masks), jpype.JArray(jpype.JString)(env.macro_interrupts),
                              env.macro_check)
    env.mask_fn = mask_fn
    if mask_fn is None:
        return space
    if not callable(mask_fn):
        raise TypeError("mask_fn is a function (env, agent_id, mask) -> mask")

    @jpype.JImplements("saga.sim.rl.MacroMasks$MaskFunction")
    class _MaskFn(object):
        @jpype.JOverride
        def apply(self, runner, m):
            slot = int(runner.self())
            agent = next(k for k in range(env.n_agents) if env.slot_of(k) == slot)
            out = np.asarray(mask_fn(env, agent, np.asarray(m, dtype=np.int64).copy())).astype(np.int32)
            if out.shape != (len(m),):
                raise ValueError("mask_fn returned %s values, not %d" % (out.shape, len(m)))
            m[:] = out.tolist()

    return space.withUser(_MaskFn())


def _whole(v, what, option):
    """A whole number, or a string of one (a yaml's key): never a bool, a fraction or a float."""
    if isinstance(v, str) and v.strip().lstrip("-").isdigit():
        return int(v)
    if isinstance(v, numbers.Integral) and not isinstance(v, bool):
        return int(v)
    raise ValueError("%s: %s %r is no whole number" % (option, what, v))


def _classes(spec):
    """The classes option as {slot: name}, a slot's key a number or a numeric string (a yaml's).
    Only its shape is judged here; which names are classes, and which slots are agents, is the
    game's to refuse (Scenario.build), and its reason is passed on."""
    if spec is None:
        return {}
    if not isinstance(spec, dict):
        raise ValueError("classes=%r: a mapping {slot: \"warrior\" or \"magician\"}, given in a config file or in Python" % (spec,))
    out = {}
    for slot, name in spec.items():
        k = _whole(slot, "the slot", "classes")
        if k in out:
            raise ValueError("classes: slot %d is named twice (%r)" % (k, list(spec)))
        if not isinstance(name, str):
            raise ValueError("classes: slot %d's %r is not a class's name" % (k, name))
        out[k] = name
    return dict(sorted(out.items()))


def _loadout(spec):
    """The loadout option as numbers: {slot: {"abilities": [n, ...], "weapon": n}}, either key
    optional, a slot's key a number or a numeric string (a yaml's). Only its shape is judged
    here; what the game allows is the game's to refuse (Scenario.withLoadout, SagaEnv's check),
    and its reason is passed on."""
    if spec is None:
        return {}
    if isinstance(spec, str):
        raise ValueError("loadout=%r: a mapping {slot: {abilities, weapon}}, given in a config file or in Python "
                         "-- a command line gives a string, which cannot say it" % (spec,))
    if not isinstance(spec, dict):
        raise TypeError("loadout must be a mapping {slot: {abilities, weapon}}, not %r" % (spec,))
    def number(v, what):
        return _whole(v, what, "loadout")

    out = {}
    for slot, entry in spec.items():
        k = number(slot, "the slot")
        if k in out:
            raise ValueError("loadout: slot %d is named twice (%r)" % (k, list(spec)))
        if not isinstance(entry, dict) or not set(entry) <= {"abilities", "weapon"} or not entry:
            raise ValueError("loadout: slot %d's %r -- a mapping of abilities (a list of numbers) and/or weapon (a number)" % (k, entry))
        one = {}
        if "abilities" in entry:
            if not isinstance(entry["abilities"], (list, tuple)):
                raise ValueError("loadout: slot %d's abilities %r is not a list of numbers" % (k, entry["abilities"]))
            one["abilities"] = [number(a, "slot %d's ability" % k) for a in entry["abilities"]]
        if "weapon" in entry:
            one["weapon"] = number(entry["weapon"], "slot %d's weapon" % k)
        out[k] = one
    return dict(sorted(out.items()))


def _map_info(jenv):
    """The episode's map for map_info, in every environment alike (SagaEnv, VecSagaEnv, VecSagaJax):
    as a replay file records it (_recorded_map: a file by its name, never its folder), so map_info
    is the same whatever folder the map was given from, and the same as the JAX version's, which
    knows a map from its export's record alone."""
    return dict(_recorded_map(_map_entry(jenv)), name=str(jenv.mapName()))


def _map_entry(jenv):
    """The map of the episode a Java SagaEnv is in, its source as given (_recorded_map shows it by name)."""
    return {"source": str(jenv.episodeMapSource()), "seed": int(jenv.mapSeed()), "sim_hash": str(jenv.mapSimHash())}


def _map_texts(pairs, game_dir):
    """{simHash: map file text} for every (entry, Java SimMap) whose map is not generated -- a
    generated map is made again from its source and seed -- and is the entry's (a world gone on to
    another map gives none), its text by the game's rule (SagaEnv.textOf) read in game_dir."""
    import jpype
    text_of = jpype.JClass("saga.sim.rl.SagaEnv").textOf
    out = {}
    for entry, sm in pairs:
        if entry["seed"] < 0 and entry["sim_hash"] not in out and str(sm.simHash) == entry["sim_hash"]:
            out[entry["sim_hash"]] = str(text_of(sm, game_dir))
    return out


def _export_maps(jenv, map_set):
    """Every map an export of this environment holds, in its order (a set's members, else the
    episode's one), each as a replay file records an episode's map, and the texts of those not
    generated (_map_texts): what the export's replay record carries for a JAX door's episodes. A
    member's entry is what the game installs for it (SagaEnv.memberMap): its source, its own seed
    where it is generated, else -1."""
    if map_set is None:
        pairs = [(_map_entry(jenv), jenv.map())]
    else:
        pairs = []
        for m in range(int(map_set.size())):
            member, sm = map_set.member(m), jenv.memberMap(m)
            pairs.append(({"source": str(member.text), "seed": int(member.mapSeed(0)) if member.generated() else -1,
                           "sim_hash": str(sm.simHash)}, sm))
    return [e for e, _ in pairs], _map_texts(pairs, jenv.gameDir())


def _pool_default():
    """The ability pool's rows a scenario has unless it names another: the game's own number."""
    import jpype
    return jpype.JClass("saga.sim.GameState").DEFAULT_POOL


#: A sample's maps where map_set_size is not given (the JAX plan: 64 by default, up to MapSource.SET_MOST).
MAP_SET_SIZE = 64


def _map_set(map_name, map_seed, map_set_size):
    """The game's source of a set of maps, or None for one map, the one reading of the options both
    environments share: map_name a list of maps (MapSource.set), or map_seed="set" and map_set_size
    K, a sample of K maps of the generated map_name (MapSource.sample). Refused by name where the
    options say neither or contradict each other."""
    import jpype
    MapSource = jpype.JClass("saga.sim.rl.MapSource")
    if isinstance(map_name, (list, tuple)):
        if str(map_seed) != "fixed" or map_set_size is not None:
            raise ValueError("a list of maps is a set of those maps: give map_seed=\"fixed\" and no map_set_size")
        return MapSource.set(jpype.JArray(jpype.JString)([str(m) for m in map_name]))
    if str(map_seed) == "set":
        return MapSource.sample(str(map_name), int(MAP_SET_SIZE if map_set_size is None else map_set_size))
    if map_set_size is not None:
        raise ValueError("map_set_size is a sample's number of maps, with map_seed=\"set\"")
    return None


def _first_map(map_name, map_set):
    """The map a scenario is built on: a set's first member, else map_name."""
    return map_name if map_set is None else str(map_set.member(0).text)


def _scenario(Scenario, mode, map_name, team_size, progression, kit="dealt", monsters=0, frame_skip=4,
              time_limit=300, score_limit=None, cutoff=None, lives=5, loadout=None, pool=None, players=0, classes=None):
    """The Java Scenario for a mode -- the one place the mode names are read.

    Shared by SagaEnv and VecSagaEnv, so neither can enumerate the modes a second
    time. An unknown name THROWS rather than falling through to the duel. It used
    to, and a typo in a yaml then trained a 1v1 for a week while every log line
    said "tdm" -- the same failure the reward names are strict about, and for the
    same reason: a run that looked like it measured something it did not.

    progression=True hands the agent an empty tree and its own points to spend;
    False deals it a fixed build. The ACTION SPACE IS IDENTICAL either way -- the
    learning indices are reserved and merely masked -- so a policy trained on one
    has the right shape for the other. Applied to whatever scenario the mode chose,
    rather than selected alongside it: written as another branch it was
    unreachable in a team mode, and the episode dealt fixed builds while reporting
    progression=True.
    """
    # Every option is the game's to order and to judge (Scenario.build: the mode's agents, their
    # classes, the kit or progression, the loadouts, the monsters, then the round and the decision rate), the
    # same builder a replay's ReplayPlayer.scenarioOf and a balance run use. Here only Python's
    # values become Java's, and a refusal of the builder becomes a ValueError, pysaga's word for
    # an option refused (notes/rl.md, The scenario builder).
    #
    # The round: the clock in seconds (time_limit; at its end the mode names the winner and the
    # episode is TERMINATED), an earlier end at a score (score_limit; the mode's own when None, 0
    # for none), a cutoff in seconds that TRUNCATES with no winner (None for none), and Monster
    # Attack's deaths per player. A length the decision rate does not divide is refused, and so
    # is an episode with no end. The decision rate: ticks of 50 ms a decision, 4 the default; the
    # scripted bots and the balance tables are fitted to 4.
    import jpype
    o = jpype.JClass("saga.sim.rl.Scenario$Spec")()
    o.mode = str(mode)
    o.map = map_name
    o.teamSize = int(team_size or 0)
    o.players = int(players or 0)
    for slot, name in (classes or {}).items():
        o.classes.put(jpype.JInt(int(slot)), str(name))
    o.kit = str(kit)
    o.progression = bool(progression)
    Loadout = jpype.JClass("saga.sim.rl.Scenario$Loadout")
    for slot, one in (loadout or {}).items():
        bar = one.get("abilities")
        o.loadout.put(jpype.JInt(int(slot)), Loadout(None if bar is None else jpype.JArray(jpype.JInt)(bar),
                                                     int(one.get("weapon", -1))))
    o.monsters = int(monsters)
    o.timeLimit = float(time_limit or 0)
    o.scoreLimit = None if score_limit is None else jpype.JObject(int(score_limit), jpype.JClass("java.lang.Integer"))
    o.cutoff = float(cutoff or 0)
    o.lives = int(lives)
    o.frameSkip = int(frame_skip)
    # The ability pool's rows: fewer than the game's own steps faster in JAX, and a cast into a
    # full pool is refused (notes/rl.md); None is the game's own
    o.pool = int(_pool_default() if pool is None else pool)
    try:
        scenario = Scenario.build(o)
    except jpype.JException as e:
        raise ValueError(str(e.getMessage())) from None
    return scenario


def _round_record(scenario):
    """The episode's end as a replay file records it: seconds, the score limit and lives."""
    tick = 1000.0 / int(scenario.TICK_MS)
    seconds = lambda t: (int(t) / tick) if int(t) else None
    return {"time_limit": seconds(scenario.roundTicks), "score_limit": int(scenario.scoreLimit),
            "cutoff": seconds(scenario.cutoffTicks), "lives": int(scenario.lives)}


def _zero_sum(env, zero_sum, python_reward, common_reward):
    """Sets the zero-sum option on a Java environment (SagaEnv or VecEnv) and answers its name.

    One door for both environments. Refused by name: a Python reward does its own
    arithmetic, and common_reward sums the agents into one number a zero-sum reward makes
    meaningless; the Java side refuses an unknown name and fewer than two sides.
    """
    from saga.sim.rl import ZeroSum
    name = "none" if zero_sum is None else str(zero_sum)
    if name != "none":
        if python_reward:
            raise ValueError("zero_sum=%r with a Python reward: it does its own arithmetic -- "
                             "give zero_sum='none' with it, or a reward name or dict" % name)
        if common_reward:
            raise ValueError("zero_sum=%r with common_reward: the agents' one summed reward would mean "
                             "nothing -- give zero_sum='none' with it" % name)
    env.setZeroSum(ZeroSum.byName(name))
    return name


def _reward(RewardFunction, reward):
    """The Java reward for a spec: a name, weights as text ("kill:1,death:-1") or a dict of
    weights. None for a callable. RewardFunction.byName reads a name and the text, and a weighted
    reward's name (reward_name, a replay file's reward) is that text, so it rebuilds the reward."""
    if callable(reward):
        return None
    if isinstance(reward, dict):
        return RewardFunction.weighted({str(k): float(v) for k, v in reward.items()})
    return RewardFunction.byName(str(reward))


def _scripted_string(spec, n_slots):
    """The command-line form of `scripted`, as a dict.

    "kite" is every slot but the first; "0:melee" names a slot; entries are
    separated by commas ("0:melee,2:kite"); "|" inside a name lists bots to spread
    over the worlds ("1:melee|kite"). A bot name may itself hold colons
    ("1:kite:60:140"): an entry names a slot only when what stands before its first
    colon is a number. A string form exists because sacred turns a dict on the
    command line into nested config keys ("env_args.scripted.1=kite") and refuses
    any the yaml does not declare, while a string passes through it untouched.
    """
    entries = [e.strip() for e in spec.split(",") if e.strip()]
    out = {}
    for e in entries:
        head, sep, rest = e.partition(":")
        if sep and head.strip().isdigit():
            names = [n.strip() for n in rest.split("|")]
            out[int(head)] = names if len(names) > 1 else names[0]
        elif len(entries) == 1:
            names = [n.strip() for n in e.split("|")]
            return {s: (names if len(names) > 1 else names[0]) for s in range(1, n_slots)}
        else:
            raise ValueError("a scripted string with several entries gives each a slot, "
                             "like '0:melee,2:kite': %r" % (spec,))
    return out


def scripted_specs(spec, n_slots, n_worlds):
    """Which slots the bots take, per world: [{slot: name}, ...], one dict a world.

    A string names the bot for every slot but the first, or slots by number in
    the command-line form (_scripted_string); a list names slots 1, 2, ... in
    order; a dict names slots explicitly. A dict value may itself be a list,
    which spreads over the WORLDS -- {1: ["melee", "kite"]} gives world i the bot
    at i % 2 -- so a batch can hold mixed opponents with one learner across them.
    Refuses a slot out of range, and a world with nothing left to learn.
    """
    if spec is None:
        return [dict() for _ in range(n_worlds)]
    if isinstance(spec, str):
        spec = _scripted_string(spec, n_slots)
    elif isinstance(spec, (list, tuple)):
        spec = {s + 1: name for s, name in enumerate(spec)}
    elif not isinstance(spec, dict):
        raise TypeError("scripted must be a bot name, a list of names or a dict of slot: name, not %r" % (spec,))

    out = []
    for w in range(n_worlds):
        row = {}
        for slot, name in spec.items():
            slot = int(slot)
            if not 0 <= slot < n_slots:
                raise ValueError("scripted slot %d is out of range: the scenario has %d slots" % (slot, n_slots))
            if isinstance(name, (list, tuple)):
                name = name[w % len(name)]
            row[slot] = str(name)
        if len(row) >= n_slots:
            raise ValueError("every slot is scripted: nothing left to learn")
        out.append(row)
    return out


def _stats(jenv):
    """get_stats() of one Java environment, or of a world's figures (VecEnv.figures), which answer
    by the same names: the summed keys, the winner and the lists (stats_of)."""
    n = int(jenv.nAgents())
    return stats_of([int(jenv.kills(i)) for i in range(n)], [int(jenv.deaths(i)) for i in range(n)],
                    [int(jenv.damage(i)) for i in range(n)], [int(jenv.team(i)) for i in range(n)],
                    [int(jenv.type(i)) for i in range(n)], [int(jenv.slotTeam(s)) for s in range(int(jenv.nSlots()))],
                    int(jenv.decisions()), int(jenv.winner()))


def stats_of(kills, deaths, damage, teams, types, slot_teams, decisions, winner):
    """get_stats() from its numbers, a learner's list each, whichever environment counted them.

    The lists are the LEARNERS'. teams_in_round is every side in the world, bots
    included, so a win flag exists for the side a learner fights even when nobody
    learns on it.
    """
    return {
        "teams_in_round": sorted(set(slot_teams)),
        "kills": sum(kills),
        "deaths": sum(deaths),
        "damage": sum(damage),
        "decisions": decisions,

        "winner": winner,
        "kills_per_agent": list(kills),
        "deaths_per_agent": list(deaths),
        "damage_per_agent": list(damage),
        "team_per_agent": list(teams),
        "type_per_agent": list(types),
    }


def _episode_info(jenv):
    """episode_info() of one Java environment, or of a world's figures (VecEnv.figures): numbers
    only -- see SagaEnv.episode_info."""
    from saga.sim.rl import SagaEnv as JSagaEnv
    return episode_info_of(_stats(jenv), int(JSagaEnv.WINNER_DRAW), int(JSagaEnv.WINNER_LOST))


def episode_info_of(stats, draw, lost):
    """episode_info() from get_stats(): numbers only, a win flag per side and the draw's and the
    loss's (draw and lost, the winner's codes for them)."""
    info = {k: stats[k] for k in ("kills", "deaths", "damage", "decisions")}
    winner = stats["winner"]
    for team in stats["teams_in_round"]:
        info["win_team%d" % team] = 1 if winner == team else 0
    info["draw"] = 1 if winner == draw else 0
    info["lost"] = 1 if winner == lost else 0
    return info


def observability_modes(root=None):
    """The mode names a string spec can use, with the arguments each takes.

    Reads the same table the parser dispatches on, so it cannot advertise a mode
    that does not exist -- which is the failure this replaced: to find out that
    `cone` took two numbers you had to read the parser.
    """
    bridge.start_jvm(root)

    # The import hook is what makes a Java package importable, and starting the
    # JVM does not install it. SagaEnv does this too, a few lines before its own
    # import -- so a module-level helper that only started the JVM failed with
    # "No module named 'saga'", which reads like a missing build.
    import jpype.imports                                     # noqa: F401

    from saga.sim.rl import Observability

    return [str(m) for m in Observability.modes()]


def register_observability(name, spec, root=None):
    """Gives a mode of your own a name, usable anywhere a built-in name is.

    Without it a custom mode is written out wherever it is used -- every script,
    every config -- and changing it means changing every copy.

        register_observability("ourmodel", {"channels": [
            {"range": 300, "line_of_sight": True, "reveals": "all"},
            {"range": 600,                        "reveals": "existence|position"},
        ]})

        SagaEnv(observability="ourmodel")

    A built-in name is refused, and so is re-registering a different mode under a
    name already taken: silently redefining one would change what every past run
    meant while every one of them still reported the old name.
    """
    bridge.start_jvm(root)

    import jpype.imports                                     # noqa: F401

    from saga.sim.rl import Observability

    Observability.register(name, _observability(Observability, spec))


def _observability(Observability, spec):
    """Builds an Observability from a string, a mapping, or one already built.

    A terrain patch -- the walk and sight flags of the blocks within r of the
    agent's own, appended to its observation -- is "+terrain:r" after a mode's name
    ("los+terrain:4") or "terrain": r in a mapping. It widens the observation, so a
    policy trained without it does not bind to an environment with it. The clock --
    the share of the round left, the observation's last number -- is on unless
    "+noclock" follows the name or "clock": False stands in the mapping. The mini map --
    where every living, visible character is and on which side, and where every flag is --
    is "+minimap" after a name or "minimap": True, off unless given, refused with "full".
    """
    if isinstance(spec, dict):
        # A key nothing reads is refused, as every other option is: a typo in a
        # mapping would otherwise build a different mode with no word said.
        allowed = (_MODE_KEYS.get(spec.get("mode")) if "mode" in spec
                   else {"channels"} | _SWITCHES if "channels" in spec
                   else _CHANNEL_KEYS | _SWITCHES)
        if allowed is None:
            raise ValueError("unknown observability mode %r -- one of: %s"
                             % (spec.get("mode"), ", ".join(sorted(_MODE_KEYS))))
        unknown = sorted(set(spec) - allowed)
        if unknown:
            raise ValueError("observability %r: unknown key(s) %s -- accepted here: %s"
                             % (spec, ", ".join(unknown), ", ".join(sorted(allowed))))
    if isinstance(spec, dict) and "clock" in spec:
        rest = {k: v for k, v in spec.items() if k != "clock"}
        return _observability(Observability, rest or None).withClock(bool(spec["clock"]))
    if isinstance(spec, dict) and "terrain" in spec:
        rest = {k: v for k, v in spec.items() if k != "terrain"}
        return _observability(Observability, rest or None).withTerrain(int(spec["terrain"]))
    if isinstance(spec, dict) and "minimap" in spec:
        rest = {k: v for k, v in spec.items() if k != "minimap"}
        return _observability(Observability, rest or None).withMinimap(bool(spec["minimap"]))
    if spec is None:
        return Observability.full()
    if isinstance(spec, str):
        return Observability.parse(spec)
    if not isinstance(spec, dict):
        return spec                                  # already a Java Observability

    from saga.sim.rl import Channel, ObsLayout

    # An explicit channel list: the general form, for a mode with no preset.
    if "channels" in spec:
        built = [_channel(Channel, ObsLayout, c) for c in spec["channels"]]
        return Observability(built)

    mode = spec.get("mode")
    if mode == "full":
        return Observability.full()
    if mode == "screen":
        return Observability.screen()
    if mode == "los":
        return Observability.lineOfSight()
    if mode == "sight":
        return Observability.sight(int(spec["range"]))
    if mode == "squad":
        return Observability.squad(int(spec["range"]))
    if mode == "radar":
        return Observability.radar(int(spec["range"]))
    if mode == "cone":
        return Observability.cone(int(spec["range"]), float(spec["fov_degrees"]))
    if mode == "hearing":
        return Observability.hearing(int(spec["range"]), int(spec["hearing_range"]))

    # No mode and no channel list: one channel built field by field, so a single
    # dimension can be varied without inventing a preset for it.
    return Observability([_channel(Channel, ObsLayout, spec)])


# The keys a mapping may hold: one channel written out, or a named mode's arguments.
_CHANNEL_KEYS = {"range", "screen", "line_of_sight", "respect_invisibility", "allies_only", "reveals", "fov_degrees"}
_SWITCHES = {"terrain", "clock", "minimap"}
_MODE_KEYS = {mode: {"mode"} | args | _SWITCHES for mode, args in (
    ("full", set()), ("screen", set()), ("los", set()), ("sight", {"range"}), ("squad", {"range"}), ("radar", {"range"}),
    ("cone", {"range", "fov_degrees"}), ("hearing", {"range", "hearing_range"}))}


def _channel(Channel, ObsLayout, spec):
    unknown = sorted(set(spec) - _CHANNEL_KEYS)
    if unknown:
        raise ValueError("observability channel %r: unknown key(s) %s -- accepted: %s"
                         % (spec, ", ".join(unknown), ", ".join(sorted(_CHANNEL_KEYS))))
    b = Channel.Builder()
    b.sightRangePx = int(spec.get("range", 0))
    b.onScreen = bool(spec.get("screen", False))
    b.requireLineOfSight = bool(spec.get("line_of_sight", False))
    b.respectInvisibility = bool(spec.get("respect_invisibility", True))
    b.alliesOnly = bool(spec.get("allies_only", False))
    b.reveals = ObsLayout.parseGroups(str(spec.get("reveals", "all")))
    if "fov_degrees" in spec:
        b.fov(float(spec["fov_degrees"]))
    return b.build()
