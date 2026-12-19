#!/usr/bin/env python3
"""Check that pysaga satisfies the EPyMARL MultiAgentEnv contract.

Verifies shapes and signatures against src/envs/multiagentenv.py, and -- the part
that matters and that gymma cannot express -- the availability mask: every agent
always has an action, and a dead agent may neither move nor use an ability. That the mask and the world
agree on each action is the Java side's (ObsEncoder asks the world's own rules).
"""

import sys

import numpy as np

from pysaga import replay as replays   # the module; replay() below is this file's test of it
from pysaga.env import SagaEnv


def _child_env():
    """The environment a child Python runs pysaga in: this package, wherever it is
    -- a checkout or site-packages -- first on its path, and its pipes UTF-8, which the
    parent reads them as (on Windows a Python writes a pipe in the locale's encoding).
    Every child Python of the package is started with it."""
    import os
    import pysaga
    top = os.path.dirname(os.path.dirname(os.path.abspath(pysaga.__file__)))
    return dict(os.environ, PYTHONIOENCODING="utf-8",
                PYTHONPATH=os.pathsep.join(p for p in (top, os.environ.get("PYTHONPATH", "")) if p))

fail = 0

# Greenhaven, the map these checks were written on -- a test map now, beside homes.json:
# a melee bot meets a still learner on it, and its layout is what the numbers below assume.
def _greenhaven():
    import os
    from pysaga import bridge
    return os.path.join(bridge.fixtures(), "Greenhaven.json")


GREENHAVEN = _greenhaven()


def check(what, ok, detail=""):
    global fail
    print("  %-52s %s%s" % (what, "PASS" if ok else "FAIL", ("   " + detail) if detail else ""))
    if not ok:
        fail += 1


def main():
    # The map an environment plays unnamed is a shipped one, named the same on both sides
    import jpype
    from pysaga.env import DEFAULT_MAP
    print("the default map:")
    plain = SagaEnv()
    plain.reset(seed=1)
    java_default = str(jpype.JClass("saga.sim.rl.MapSource").DEFAULT_MAP)
    check("pysaga's default is Java's", DEFAULT_MAP == java_default, "%s, %s" % (DEFAULT_MAP, java_default))
    check("an environment named nothing plays it, by its name", plain.map_info()["name"] == DEFAULT_MAP,
          plain.map_info()["name"])
    plain.set_map_source(GREENHAVEN)
    check("a source set mid-episode leaves map_info the episode's", plain.map_info()["source"] == DEFAULT_MAP,
          plain.map_info()["source"])
    plain.reset(seed=1)
    check("until the reset that plays it, by its name", plain.map_info()["source"] == "Greenhaven.json", plain.map_info()["source"])

    env = SagaEnv(map_name=GREENHAVEN)
    info = env.get_env_info()

    print("get_env_info:")
    for key in ("state_shape", "obs_shape", "n_actions", "n_agents", "episode_limit"):
        check("has %s" % key, key in info, str(info.get(key)))
    check("n_agents matches the attribute", info["n_agents"] == env.n_agents)
    check("episode_limit matches the attribute", info["episode_limit"] == env.episode_limit)

    print("\nreset and step signatures:")
    out = env.reset(seed=1)
    check("reset returns (obs, info)", isinstance(out, tuple) and len(out) == 2,
          "%d values" % len(out))
    obs, _ = out
    check("one observation per agent", len(obs) == env.n_agents)
    check("observation width matches obs_shape",
          all(len(o) == info["obs_shape"] for o in obs))
    check("state width matches state_shape", len(env.get_state()) == info["state_shape"])
    check("one action mask per agent", len(env.get_avail_actions()) == env.n_agents)
    check("mask width matches n_actions",
          all(len(a) == info["n_actions"] for a in env.get_avail_actions()))

    res = env.step([0] * env.n_agents)
    check("step returns the five-tuple", isinstance(res, tuple) and len(res) == 5,
          "%d values" % len(res))
    obs, reward, terminated, truncated, extra = res
    check("terminated and truncated are separate booleans",
          isinstance(terminated, bool) and isinstance(truncated, bool))
    check("reward is per agent when common_reward is off",
          isinstance(reward, list) and len(reward) == env.n_agents)

    shared = SagaEnv(map_name=GREENHAVEN, common_reward=True, reward_scalarisation="sum")
    shared.reset(seed=1)
    _, r, _, _, _ = shared.step([0] * shared.n_agents)
    check("common_reward gives a scalar", isinstance(r, float), str(round(r, 4)))

    print("\nmask honesty:")
    env.reset(seed=3)
    rng = np.random.default_rng(0)
    illegal = 0
    for _ in range(400):
        avail = env.get_avail_actions()
        for a in avail:
            if sum(a) == 0:
                illegal += 1                      # no action at all is never valid
        # An empty mask is counted above, not chosen from: a choice from nothing would
        # throw before the count could report
        acts = [int(rng.choice(np.flatnonzero(np.asarray(a)))) if sum(a) else 0 for a in avail]
        _, _, term, trunc, _ = env.step(acts)
        if term or trunc:
            env.reset()
    check("every agent always has at least one action", illegal == 0)

    env.reset(seed=4)
    st = env._env.world().state()
    st.alive[0] = 0
    mask = env.get_avail_agent_actions(0)
    names = env.describe_actions(0)
    moves_or_uses = [a for a, n in enumerate(names) if n.startswith(("move:", "stop", "use"))]
    check("a dead agent may no-op, and neither move nor use an ability",
          mask[0] == 1 and not any(mask[a] for a in moves_or_uses))

    print("\ndeterminism through the bridge:")
    def trace(seed):
        env.reset(seed=seed)
        r = np.random.default_rng(5)
        out = []
        for _ in range(120):
            acts = [int(r.choice(np.flatnonzero(np.asarray(a)))) for a in env.get_avail_actions()]
            env.step(acts)
            out.append(env.state_hash())
        return out
    check("identical seeds give identical hash traces", trace(11) == trace(11), "120 decisions")
    check("different seeds diverge", trace(11) != trace(12))

    print("\nthe end of an episode, as a runner reads it:")
    env.reset(seed=6)
    info = {}
    for _ in range(env.episode_limit):
        _, _, term, trunc, info = env.step([0] * env.n_agents)
        if term or trunc:
            break
    check("the info dict holds numbers only", bool(info) and all(
          isinstance(v, (int, float, bool, np.integer, np.floating)) for v in info.values()),
          ", ".join(sorted(info)))
    check("a win flag per team, and a draw flag",
          {"win_team1", "win_team2", "draw"} <= set(info))

    vectorised()
    scripted()
    neural()
    replay()
    rewind()
    rate()
    maps()
    terrain()
    monsters()
    zero_sum()
    round_end()
    loadout()
    macro()
    epymarl_config()

    print("\n" + ("ALL PASS" if fail == 0 else "%d FAILURE(S)" % fail))
    return 1 if fail else 0


def rewind():
    """A rewind through the bridge: the end flags, the counts and the rewards come
    back with the world, and the replay's recorded actions are cut back to the save."""
    import json, os, tempfile
    print("\na rewind, through the bridge:")
    env = SagaEnv(map_name=GREENHAVEN, scripted="melee")
    env.reset(seed=21)
    rng = np.random.default_rng(21)
    pick = lambda: [int(rng.choice(np.flatnonzero(np.asarray(a)))) for a in env.get_avail_actions()]
    for _ in range(20):
        env.step(pick())
    env.save_state()
    at_save = (int(env._env.decisions()), int(env._env.damage(0)), int(env._env.kills(0)))
    future = []
    for _ in range(env.episode_limit):
        a = pick()
        future.append(a)
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    ended, end_hash, end_winner = term or trunc, env.state_hash(), int(env._env.winner())
    env.load_state()
    j = env._env
    check("played to its end and loaded, the episode is not over",
          ended and not j.terminated() and not j.truncated() and j.winner() == 0,
          "%d decisions on, winner %d then" % (len(future), end_winner))
    check("the counts are the save's, the rewards zero",
          (int(j.decisions()), int(j.damage(0)), int(j.kills(0))) == at_save and not any(j.rewards()),
          str(at_save))
    for a in future:
        env.step(a)
    check("and replaying reaches the same end", env.state_hash() == end_hash and int(j.winner()) == end_winner)
    env.load_state()
    other = [pick() for _ in range(5)]
    for a in other:
        env.step(a)
    path = os.path.join(tempfile.mkdtemp(), "rewound.json")
    env.save_replay(path)
    actions = json.load(open(path, encoding="utf-8"))["episodes"][0]["actions"]
    check("a replay saved after a rewind holds the future played",
          len(actions) == 20 + len(other) and actions[-len(other):] == other,
          "%d actions recorded" % len(actions))


def vectorised():
    """The vectorised environment is N single ones, seen through the bridge."""
    from pysaga.vec import VecSagaEnv

    print("\nvectorised environment:")
    n = 3
    vec = VecSagaEnv(n, map_name=GREENHAVEN)
    info = vec.get_env_info()
    obs, state, avail = vec.reset(seed=50)
    check("obs is (n_envs, n_agents, obs_shape)", obs.shape == (n, vec.n_agents, info["obs_shape"]), str(obs.shape))
    check("state is (n_envs, state_shape)", state.shape == (n, info["state_shape"]), str(state.shape))
    check("avail is (n_envs, n_agents, n_actions)", avail.shape == (n, vec.n_agents, info["n_actions"]), str(avail.shape))

    singles = [SagaEnv(map_name=GREENHAVEN) for _ in range(n)]
    for i, e in enumerate(singles):
        e.reset(seed=vec.episode_seed(i))
    rng = np.random.default_rng(1)
    over = [False] * n
    mismatch = 0
    steps = 0
    while steps < 1600 and not all(over):
        acts = np.zeros((n, vec.n_agents), dtype=np.int32)
        for i in range(n):
            for a in range(vec.n_agents):
                acts[i, a] = rng.choice(np.flatnonzero(avail[i, a]))
        obs, state, avail, rewards, term, trunc = vec.step(acts)
        steps += 1
        for i, e in enumerate(singles):
            if over[i]:
                # Left alone: the same hash as when it finished, no reward
                if vec.state_hash(i) != e.state_hash() or rewards[i].any():
                    mismatch += 1
                continue
            o, r, t, tr, _ = e.step(acts[i].tolist())
            if vec.state_hash(i) != e.state_hash():
                mismatch += 1
            if not (np.array_equal(obs[i], np.array(o, dtype=np.float32))
                    and np.array_equal(state[i], e.get_state())
                    and np.array_equal(avail[i], np.array(e.get_avail_actions()))
                    and np.allclose(rewards[i], r)
                    and bool(term[i]) == t and bool(trunc[i]) == tr):
                mismatch += 1
            over[i] = t or tr
    check("every world matches its single environment, step for step",
          mismatch == 0 and steps > 0, "%d steps, %d mismatches" % (steps, mismatch))
    check("every world finished and was then left alone", all(over), "%d of %d" % (sum(over), n))

    info = vec.episode_info(0)
    check("a world's episode info holds numbers only", all(
          isinstance(v, (int, float, bool, np.integer, np.floating)) for v in info.values()))

    refused = False
    try:
        VecSagaEnv(2, reward=lambda *a: [0, 0])
    except TypeError:
        refused = True
    check("a Python reward is refused", refused)

    # Auto-reset: the step that ends a world's episode begins the next inside it, and what the world
    # reports speaks of the episode the step's flags speak of (VecEnv.figures): the ended one's info,
    # the running one's seed, and a replay of the episode under way since that reset
    import json
    import os
    import tempfile
    auto = VecSagaEnv(2, map_name=GREENHAVEN, auto_reset=True, time_limit=5, seed=60)
    obs, state, avail = auto.reset()
    ended_info, ended_at = None, None
    for t in range(200):
        acts = np.array([[rng.choice(np.flatnonzero(avail[i, a])) for a in range(auto.n_agents)] for i in range(2)])
        obs, state, avail, rewards, term, trunc = auto.step(acts)
        if (term | trunc)[0]:
            ended_info, ended_at = auto.episode_info(0), t
            break
    check("auto-reset: the step that ends an episode reports that episode's info, not the new one's",
          ended_info is not None and ended_info["decisions"] == ended_at + 1, "%s at step %s" % (ended_info, ended_at))
    check("  and the episode under way has the seed moved on by n_envs", auto.episode_seed(0) == 62, str(auto.episode_seed(0)))
    for _ in range(5):
        acts = np.array([[rng.choice(np.flatnonzero(avail[i, a])) for a in range(auto.n_agents)] for i in range(2)])
        obs, state, avail, rewards, term, trunc = auto.step(acts)
    path = os.path.join(tempfile.mkdtemp(prefix="saga-auto-"), "auto.json")
    auto.save_replay(path)
    with open(path, encoding="utf-8") as f:
        ep = json.load(f)
    again = SagaEnv(**replays.options(path))
    ep = ep["episodes"][0]
    again.reset(seed=ep["seed"])
    for acts in ep["actions"]:
        again.step(acts)
    check("  and a replay saved after it holds that episode alone and replays to its hash",
          ep["seed"] == 62 and len(ep["actions"]) == 5 and again.state_hash() == ep["hash"],
          "seed %s, %d rows, %d against %d" % (ep["seed"], len(ep["actions"]), again.state_hash(), ep["hash"]))
    # A reset without a seed after worlds began episodes inside a step starts past every one of them
    # (pysaga.vec.reset_base): counted by resets alone, it would seed world 0 with 62 again
    begun = set(range(60, 60 + 2)) | {auto.episode_seed(i) for i in range(2)}
    auto.reset()
    fresh = {auto.episode_seed(i) for i in range(2)}
    check("  and a reset after it seeds no episode already begun", not (fresh & begun) and len(fresh) == 2,
          "%s after %s" % (sorted(fresh), sorted(begun)))



def scripted():
    """A bot in a slot, and the learner alone on the runner's side of the bridge."""
    from pysaga.vec import VecSagaEnv

    print("\nscripted opponents:")
    env = SagaEnv(map_name=GREENHAVEN, scripted="melee", reward="ladder")
    check("one learner against the bot", env.n_agents == 1 and env.get_env_info()["n_agents"] == 1)
    check("the ladder reward by name", env.reward_name == "ladder", env.reward_name)
    env.reset(seed=7)
    st = env._env.world().state()
    x0, y0 = int(st.posX[1]), int(st.posY[1])
    info = {}
    for _ in range(env.episode_limit):
        _, _, term, trunc, info = env.step([0])
        if term or trunc:
            break
    check("the bot moved on its own while the learner stood still", (int(st.posX[1]), int(st.posY[1])) != (x0, y0))
    check("the episode ended (a melee bot kills a still learner)", term, "%d decisions" % info.get("decisions", -1))
    check("both sides have a win flag though only one learns", {"win_team1", "win_team2"} <= set(info), ", ".join(sorted(info)))

    other = SagaEnv(map_name=GREENHAVEN, scripted={0: "melee"})
    other.reset(seed=1)                       # types are dealt at reset
    check("the learner may be the second slot", other.n_agents == 1 and other.get_stats()["type_per_agent"] == [1],
          str(other.get_stats()["type_per_agent"]))

    vec = VecSagaEnv(4, map_name=GREENHAVEN, scripted={1: ["melee", "kite"]})
    obs, state, avail = vec.reset(seed=1)
    check("a vectorised batch of one learner against mixed bots", obs.shape == (4, 1, env.get_obs_size())
          and [r[1] for r in vec.scripted] == ["melee", "kite", "melee", "kite"], str([r[1] for r in vec.scripted]))

    refused = False
    try:
        SagaEnv(map_name=GREENHAVEN, scripted={0: "melee", 1: "melee"})
    except Exception:
        refused = True
    check("a scenario with every slot scripted is refused", refused)

    # The command-line form. sacred turns a dict given after "with" into nested
    # keys and refuses any the yaml does not declare, so a string has to carry
    # the same information.
    s = SagaEnv(map_name=GREENHAVEN, scripted="0:melee")
    check("the string form names a slot (\"0:melee\")", s.n_agents == 1 and s.scripted == {0: "melee"}, str(s.scripted))
    vec2 = VecSagaEnv(4, map_name=GREENHAVEN, scripted="1:melee|kite:60:140")
    check("and spreads a | list over the worlds, colons in a name kept",
          [r[1] for r in vec2.scripted] == ["melee", "kite:60:140", "melee", "kite:60:140"], str([r[1] for r in vec2.scripted]))
    refused = False
    try:
        SagaEnv(map_name=GREENHAVEN, scripted="melee,kite")
    except ValueError:
        refused = True
    check("several entries without slots are refused", refused)


def neural():
    """A trained policy's file runs in Java as this side's own forward says.

    The file is written here from random weights through the export's writer, so
    the writer, the reader and the two forwards -- Java's and numpy's -- are held
    to one another on real observations, for the MLP and for the GRU; then the
    file is a bot by name in a scripted slot. A checkpoint is not needed for that,
    and torch is not either.
    """
    import os
    import tempfile
    import jpype
    from pysaga import export as rl_export

    print("\nthe trained policy in Java:")
    env = SagaEnv(map_name=GREENHAVEN)
    jenv = env._env
    obs, actions = int(jenv.obsSize()), int(jenv.totalActions())
    fields = [str(n) for n in jenv.obsFieldNamesOfSlot(0)]
    NeuralPolicy = jpype.JClass("saga.sim.rl.NeuralPolicy")
    rng = np.random.default_rng(3)
    path = None
    for gru in (False, True):
        kind = "gru" if gru else "mlp"
        hidden = 16
        onehot = np.array([1, 0], np.float32)
        last_action = gru
        inputs = obs + (actions if last_action else 0) + len(onehot)
        u = lambda *shape: rng.uniform(-0.3, 0.3, shape).astype(np.float32)
        t = {"fc1.weight": u(hidden, inputs), "fc1.bias": u(hidden), "fc2.weight": u(actions, hidden), "fc2.bias": u(actions)}
        if gru:
            t.update({"rnn.weight_ih": u(3 * hidden, hidden), "rnn.weight_hh": u(3 * hidden, hidden),
                      "rnn.bias_ih": u(3 * hidden), "rnn.bias_hh": u(3 * hidden)})
        else:
            t.update({"rnn.weight": u(hidden, hidden), "rnn.bias": u(hidden)})
        path = os.path.join(tempfile.gettempdir(), "saga-conformance-%s.policy" % kind)
        trained = rl_export.training_of(env, {}, 0)
        rl_export.write_policy(path, t, obs, actions, hidden, gru, 2, False, env.observability, fields, onehot, last_action,
                               "rl_conformance random weights", algorithm="conformance", training=trained)
        p = NeuralPolicy.load(path)
        check("the %s export names what trained it, and Java reads it" % kind,
              str(NeuralPolicy.weights(path).algorithm) == "conformance", str(NeuralPolicy.weights(path).algorithm))
        tr = NeuralPolicy.weights(path).training
        check("%s: the export says how it was trained -- the dealt kit, its type and pace -- and Java reads it" % kind,
              str(tr.kit) == "dealt" and int(tr.type) == trained["type"] and int(tr.frameSkip) == trained["frame_skip"]
              and bool(tr.dealt())
              and [int(v) for v in tr.bar] == trained["bar"], "%s type %d bar %s" % (tr.kit, int(tr.type), trained["bar"]))
        p.bind(jenv.world(), jenv.observability())
        env.reset(seed=4)
        h = np.zeros(hidden, np.float64)
        last, worst, disagree, steps = -1, 0.0, 0, 0
        for _ in range(150):
            o = np.array(jenv.obsOfSlot(0), np.float32)
            av = np.array(jenv.availActionsOfSlot(0), np.int32)
            x = [o]
            if last_action:
                x.append(np.eye(actions, dtype=np.float32)[last] if last >= 0 else np.zeros(actions, np.float32))
            x.append(onehot)
            ref, h = rl_export.forward(t, gru, np.concatenate(x), h)
            legal = np.where(av != 0)[0]
            ref_best = int(legal[np.argmax(ref[legal])])
            a = int(p.act(jpype.JArray(jpype.JFloat)(o.tolist()), jpype.JArray(jpype.JInt)(av.tolist())))
            got = np.array(p.lastLogits(), np.float64)
            worst = max(worst, float(np.abs(got - ref).max()))
            disagree += a != ref_best
            last = a
            steps += 1
            _, _, term, trunc, _ = env.step([a, 0])
            if term or trunc:
                break
        check("%s: the file round-trips and Java's logits match numpy's (%d steps)" % (kind, steps), worst < 1e-4,
              "largest difference %.3g" % worst)
        check("%s: the action is the argmax over the mask" % kind, disagree == 0, "%d disagreements" % disagree)

    basic = SagaEnv(map_name=GREENHAVEN, kit="basic", scripted="melee")
    basic.reset(seed=1)
    bars = list(basic._env.world().state().hotbar)
    stride = int(jpype.JClass("saga.sim.GameState").HOTBAR_STRIDE)
    learn_first = int(jpype.JClass("saga.sim.Actions").learnFirst(1))
    check("kit=basic deals the weapon strike alone, with nothing to learn",
          bars[:stride] == [0] + [-1] * (stride - 1) and bars[stride:2 * stride] == [0] + [-1] * (stride - 1)
          and not any(basic.get_avail_agent_actions(0)[learn_first:learn_first + 20]), str(bars[:stride]))
    refused = False
    try:
        SagaEnv(map_name=GREENHAVEN, kit="fancy")
    except ValueError:
        refused = True
    check("an unknown kit is refused", refused)

    s = SagaEnv(map_name=GREENHAVEN, scripted="neural:" + path)
    s.reset(seed=2)
    ended = False
    for _ in range(s.episode_limit):
        _, _, term, trunc, _ = s.step([0])
        if term or trunc:
            ended = True
            break
    check("a scripted slot takes neural:<file> and plays an episode", ended and s.scripted == {1: "neural:" + path},
          str(s.scripted))
    s = SagaEnv(map_name=GREENHAVEN, scripted="sample:" + path)
    s.reset(seed=2)
    ended = False
    for _ in range(s.episode_limit):
        _, _, term, trunc, _ = s.step([0])
        if term or trunc:
            ended = True
            break
    check("a scripted slot takes sample:<file> and plays an episode", ended, str(s.scripted))


def _page_maps(page):
    """The maps a replay page embeds: its data block, read back."""
    import json
    import os
    if not os.path.exists(page):
        return {}
    html = open(page, encoding="utf-8").read()
    start = html.index('<script id="replay-data" type="application/json">') + len('<script id="replay-data" type="application/json">')
    return json.loads(html[start:html.index("</script>", start)].replace("<\\/", "</"))["maps"]


def _png_size(uri):
    """A PNG data URI's width and height, from its header."""
    import base64
    import struct
    raw = base64.b64decode(uri.split(",", 1)[1])
    return tuple(int(v) for v in struct.unpack(">II", raw[16:24]))


def round_end():
    """The episode's end, the user's: the mode's score limits by default, a time limit that
    terminates with a winner, a cutoff that truncates, the options refused by name, and a
    replay with its own limits reaching its hash in pysaga and read by the game's player."""
    import json
    import os
    import tempfile
    import jpype

    print("\nthe episode's end:")
    limits = {m: int(SagaEnv(map_name=GREENHAVEN, mode=m)._env.scenario().scoreLimit) for m in ("duel", "tdm", "dom")}
    check("the modes' own score limits by default", limits == {"duel": 3, "tdm": 10, "dom": 30}, str(limits))
    env = SagaEnv(map_name=GREENHAVEN, time_limit=10, score_limit=0)
    env.reset(seed=4)
    steps, term, trunc, info = 0, False, False, {}
    while not (term or trunc):
        _, _, term, trunc, info = env.step([0] * env.n_agents)
        steps += 1
    check("time_limit ends it at its clock, terminated, with its winner named", term and not trunc and steps == 50
          and not info.get("episode_limit") and info.get("draw") == 1, "%d decisions, %s" % (steps, info))
    env = SagaEnv(map_name=GREENHAVEN, time_limit=10, cutoff=5)
    env.reset(seed=4)
    steps, term, trunc, info = 0, False, False, {}
    while not (term or trunc):
        _, _, term, trunc, info = env.step([0] * env.n_agents)
        steps += 1
    check("a cutoff truncates, and says so to EPyMARL", trunc and not term and steps == 25 and info.get("episode_limit")
          and env.episode_limit == 25, "%d decisions, limit %d" % (steps, env.episode_limit))
    refused = []
    for bad in ({"time_limit": -1}, {"time_limit": 0.01}, {"cutoff": 0.33}, {"score_limit": -2}, {"lives": 0},
                {"time_limit": 0, "cutoff": None}, {"time_limit": 0.1, "frame_skip": 4}):
        try:
            SagaEnv(map_name=GREENHAVEN, **bad)
        except ValueError:
            refused.append(True)
    check("a bad end is refused by name", len(refused) == 7, "%d of 7" % len(refused))
    env = SagaEnv(map_name=GREENHAVEN, kit="basic", scripted="0:melee", time_limit=20, score_limit=2, lives=3, pool=12)
    env.reset(seed=8)
    rng = np.random.default_rng(5)
    for _ in range(200):
        legal = [a for a, ok in enumerate(env.get_avail_agent_actions(0)) if ok]
        _, _, term, trunc, _ = env.step([int(rng.choice(legal))])
        if term or trunc:
            break
    path = os.path.join(tempfile.gettempdir(), "saga-conformance-round.json")
    env.save_replay(path)
    r = json.load(open(path, encoding="utf-8"))
    options = replays.options(path, 0)
    again = SagaEnv(**options)
    again.reset(seed=r["episodes"][0]["seed"])
    for acts in r["episodes"][0]["actions"]:
        again.step(acts)
    check("a replay records its end and its pool and replays to its hash", r["env"].get("time_limit") == 20
          and r["env"].get("score_limit") == 2 and r["env"].get("lives") == 3 and r["env"].get("pool") == 12
          and again.state_hash() == r["episodes"][0]["hash"],
          str({k: r["env"].get(k) for k in ("time_limit", "score_limit", "cutoff", "lives", "pool")}))
    sc = jpype.JClass("saga.sim.rl.ReplayPlayer").scenarioOf(jpype.JClass("saga.sim.rl.ReplaySources")(
        jpype.JClass("saga.sim.rl.ReplayFile").read(jpype.JClass("java.io.File")(path))))
    check("and the game's own replay player reads it", int(sc.roundTicks) == 400 and int(sc.scoreLimit) == 2
          and int(sc.lives) == 3 and int(sc.cutoffTicks) == 0 and int(sc.poolCapacity) == 12, "%d %d %d" % (int(sc.roundTicks), int(sc.scoreLimit), int(sc.lives)))


def rate():
    """frame_skip: another decision rate is an episode as long in game time, recorded, replayed to its hash."""
    import json
    import os
    import tempfile

    print("\nthe decision rate:")
    four, two = SagaEnv(map_name=GREENHAVEN), SagaEnv(map_name=GREENHAVEN, frame_skip=2)
    check("frame_skip=2 decides twice as often in an episode as long", two.episode_limit == 2 * four.episode_limit
          and int(two._env.frameSkip()) == 2, "%d against %d" % (two.episode_limit, four.episode_limit))
    refused = False
    try:
        SagaEnv(map_name=GREENHAVEN, frame_skip=0)
    except ValueError:
        refused = True
    check("a rate below a tick is refused", refused)
    env = SagaEnv(map_name=GREENHAVEN, kit="basic", scripted="0:melee", frame_skip=2)
    env.reset(seed=7)
    rng = np.random.default_rng(3)
    for _ in range(120):
        legal = [a for a, ok in enumerate(env.get_avail_agent_actions(0)) if ok]
        _, _, term, trunc, _ = env.step([int(rng.choice(legal))])
        if term or trunc:
            break
    path = os.path.join(tempfile.gettempdir(), "saga-conformance-rate.json")
    env.save_replay(path)
    r = json.load(open(path, encoding="utf-8"))
    options = replays.options(path, 0)
    again = SagaEnv(**options)
    again.reset(seed=r["episodes"][0]["seed"])
    for acts in r["episodes"][0]["actions"]:
        again.step(acts)
    check("a replay file says its rate, and replays at it to its hash", r["env"].get("frame_skip") == 2
          and again.state_hash() == r["episodes"][0]["hash"], str(r["env"].get("frame_skip")))
    import jpype
    sc = jpype.JClass("saga.sim.rl.ReplayPlayer").scenarioOf(jpype.JClass("saga.sim.rl.ReplaySources")(
        jpype.JClass("saga.sim.rl.ReplayFile").read(jpype.JClass("java.io.File")(path))))
    check("and the game's own replay player reads the rate from it", int(sc.frameSkip) == 2
          and int(sc.episodeTicks) == int(four._env.scenario().episodeTicks), "%d %d" % (int(sc.frameSkip), int(sc.episodeTicks)))


def replay():
    """A replay file holds everything needed to play the episode again, and says so with a hash."""
    import json
    import os
    import tempfile
    from pysaga.vec import VecSagaEnv

    print("\nreplay files:")
    env = SagaEnv(map_name=GREENHAVEN, kit="basic", scripted="0:melee")
    env.reset(seed=11)
    rng = np.random.default_rng(5)
    for _ in range(60):
        avail = env.get_avail_agent_actions(0)
        legal = [a for a, ok in enumerate(avail) if ok]
        _, _, term, trunc, _ = env.step([int(rng.choice(legal))])
        if term or trunc:
            break
    path = os.path.join(tempfile.gettempdir(), "saga-conformance-replay.json")
    env.set_learner_name("ippo")
    env.save_replay(path)
    r = json.load(open(path, encoding="utf-8"))
    check("the file names its environment, its bots, its learner, and ends on a hash",
          r.get("format") == "saga-replay" and r["env"]["kit"] == "basic" and r["episodes"][0]["scripted"] == {"0": "melee"}
          and r["env"]["learner"] == "ippo" and "hash" in r["episodes"][0], str(r.get("env")))
    options = replays.options(path, 0)
    again = SagaEnv(**options)
    again.reset(seed=r["episodes"][0]["seed"])
    for acts in r["episodes"][0]["actions"]:
        again.step(acts)
    check("replaying it from the file reaches the recorded hash", again.state_hash() == r["episodes"][0]["hash"],
          "%d against %d" % (again.state_hash(), r["episodes"][0]["hash"]))
    import jpype
    dynamics, bots = int(jpype.JClass("saga.sim.World").DYNAMICS), int(jpype.JClass("saga.sim.rl.Bots").VERSION)
    schema = int(jpype.JClass("saga.sim.GameState").SCHEMA)
    check("it names the game's dynamics, the state's schema and, as a built-in bot plays, the bots' version",
          r.get("dynamics") == dynamics and r.get("schema") == schema and r.get("bots") == bots,
          "dynamics %s, schema %s, bots %s" % (r.get("dynamics"), r.get("schema"), r.get("bots")))
    alone = SagaEnv(map_name=GREENHAVEN, kit="basic")
    alone.reset(seed=3)
    alone.step([0] * alone.n_agents)
    alone.save_replay(path + ".alone")
    a = json.load(open(path + ".alone", encoding="utf-8"))
    check("and no bots' version where no bot plays", a.get("dynamics") == dynamics and "bots" not in a, str(sorted(a)))
    # Another bots' version and a hash not reached: pysaga.replay says why, never refusing the file
    import subprocess
    r["bots"] = bots - 1
    r["episodes"][0]["hash"] = int(r["episodes"][0]["hash"]) + 1
    with open(path + ".older", "w", encoding="utf-8", newline="\n") as f:
        json.dump(r, f)
    run = subprocess.run([sys.executable, "-m", "pysaga.replay", path + ".older", "-o", path + ".html"], env=_child_env(),
                         capture_output=True, text=True, encoding="utf-8")
    said = "built-in bots were version %d" % (bots - 1)
    check("a file of another bots' version is replayed, noted, and named as the reason its hash is missed",
          run.returncode == 1 and "note: " in run.stdout and run.stdout.count(said) == 2
          and "did not replay to the recorded hash -- " in run.stdout,
          (run.stdout + run.stderr).strip()[-300:])

    # A melee bot against a learner that stands still, so one world ends inside
    # the loop: its rows must stop at its end, the others' run on to the batch's.
    vec = VecSagaEnv(3, map_name=GREENHAVEN, kit="basic", scripted="1:melee|kite")
    vec.reset(seed=4)
    steps, first_over = 0, None
    for _ in range(2000):
        _, _, _, _, term, trunc = vec.step(np.zeros((3, 1), dtype=np.int32))
        steps += 1
        if first_over is None and (term | trunc).any():
            first_over = int(np.argmax(term | trunc))
            break
    vec.save_replay(path)
    r = json.load(open(path, encoding="utf-8"))
    rows = [len(x["actions"]) for x in r["episodes"]]
    check("a world's rows stop at its episode's end, the others' run on", first_over is not None
          and rows[first_over] == steps and all(n == steps for n in rows), "over %s, rows %s after %d steps" % (first_over, rows, steps))
    for _ in range(5):
        _, _, _, _, term, trunc = vec.step(np.zeros((3, 1), dtype=np.int32))
    over = term | trunc
    vec.save_replay(path)
    r = json.load(open(path, encoding="utf-8"))
    rows = [len(x["actions"]) for x in r["episodes"]]
    # A world still running has five rows more; one that ended meanwhile stopped
    # where it ended (the first run saw world 2 end one step after world 0).
    check("and five steps later the finished world has not grown, the running ones have", rows[first_over] == steps
          and all((rows[w] == steps + 5) if not over[w] else (steps <= rows[w] <= steps + 5) for w in range(3) if w != first_over),
          "rows %s, over %s" % (rows, over.tolist()))
    check("the vectorised environment writes every world's episode, each with its own bot", len(r["episodes"]) == 3
          and [x["world"] for x in r["episodes"]] == [0, 1, 2] and [x["scripted"]["1"] for x in r["episodes"]] == ["melee", "kite", "melee"],
          str([(x.get("world"), x.get("scripted")) for x in r["episodes"]]))
    options = replays.options(path, 1)
    again = SagaEnv(**options)
    again.reset(seed=r["episodes"][1]["seed"])
    for acts in r["episodes"][1]["actions"]:
        again.step(acts)
    check("and a world of it replays to its hash in a single environment", again.state_hash() == r["episodes"][1]["hash"],
          "%d against %d" % (again.state_hash(), r["episodes"][1]["hash"]))

    # A reward of weights: the file records it as text that both readers rebuild (before, it
    # recorded "weighted{...}", which neither could read back)
    from pysaga import bridge
    given = SagaEnv(map_name=GREENHAVEN, kit="basic", reward={"damage_dealt": 0.01, "kill": 5.0})
    text = SagaEnv(map_name=GREENHAVEN, kit="basic", reward="damage_dealt:0.01,kill:5.0")
    check("weights as text are the dict's reward, named by that text",
          given.reward_name == text.reward_name == "damage_dealt:0.01,kill:5.0",
          "%s, %s" % (given.reward_name, text.reward_name))
    given.reset(seed=9)
    text.reset(seed=9)
    rng = np.random.default_rng(9)
    same = True
    for _ in range(40):
        acts = [int(rng.choice(np.flatnonzero(given.get_avail_agent_actions(i)))) for i in range(given.n_agents)]
        same &= bool(np.array_equal(np.asarray(given.step(acts)[1]), np.asarray(text.step(acts)[1])))
    check("  and pays the same rewards", same)
    given.save_replay(path + ".weights")
    run = subprocess.run([sys.executable, "-m", "pysaga.replay", path + ".weights", "-o", path + ".html"],
                         env=_child_env(), capture_output=True, text=True, encoding="utf-8")
    check("  and its replay file is read back by pysaga's replay, to its hash", run.returncode == 0,
          (run.stdout + run.stderr).strip()[-300:])
    with open(path + ".weights", encoding="utf-8") as f:
        played = jpype.JClass("saga.sim.rl.ReplayPlayer")(str(bridge.repo_root()),
                                                          jpype.JClass("saga.sim.rl.ReplayFile").parse(f.read(), "weights"), 0)
    played.start(0)
    check("  and by the game's replay player, whose reward is the file's",
          str(played.env().reward()) == "damage_dealt:0.01,kill:5.0", str(played.env().reward()))


def maps():
    """Where the map comes from: a generated map per episode, a curriculum, and a
    replay file of either that plays its episodes again on their own maps."""
    import json
    import os
    import subprocess
    import tempfile
    from pysaga.vec import VecSagaEnv

    print("\nmaps that change:")
    src = "gen:forest:size=50x40"
    vec = VecSagaEnv(4, map_name=src, map_seed="episode", kit="basic", scripted="1:melee")
    vec.reset(seed=3)
    infos = [vec.map_info(i) for i in range(4)]
    check("a generated map per episode: four worlds, four maps", len(set(m["sim_hash"] for m in infos)) == 4
          and all(m["seed"] >= 0 and m["source"] == src for m in infos), ", ".join(m["name"] for m in infos))
    rng = np.random.default_rng(8)
    for _ in range(60):
        _, _, avail, _, _, _ = vec.step(np.array([[int(rng.choice(np.flatnonzero(avail_w[0])))]
                                                  for avail_w in vec._read()[2]], dtype=np.int32))
    path = os.path.join(tempfile.gettempdir(), "saga-conformance-maps.json")
    vec.save_replay(path)
    r = json.load(open(path, encoding="utf-8"))
    check("the file says each episode's map, and carries no generated one", r["version"] >= 2 and r["maps"] == {}
          and [e["map"]["sim_hash"] for e in r["episodes"]] == [m["sim_hash"] for m in infos]
          and r["env"]["map_seed"] == "episode", str(r["env"].get("map_seed")))
    options = replays.options(path, 2)
    e2 = r["episodes"][2]
    one = SagaEnv(**options)
    one.reset(seed=e2["seed"])
    for acts in e2["actions"]:
        one.step(acts)
    check("a world of it replays in a single environment, on its own map, to its hash",
          one.map_info()["sim_hash"] == e2["map"]["sim_hash"] and one.state_hash() == e2["hash"],
          "%d against %d" % (one.state_hash(), e2["hash"]))
    # A set of two maps, normalised by a file fitted again before the replay is saved: the
    # file names the normaliser by the bytes the environment loaded (pysaga.normalise.named, never
    # the file read again), and a world on the set's other map replays alone from the options of its
    # episode, one map and no normaliser (replays.options, the one door, whole)
    import hashlib
    from pysaga.normalise import Normaliser
    sample = dict(map_name=["gen:arena:size=20x20:shops=0:monsters=0@131", GREENHAVEN], kit="basic")
    obs, state, _ = VecSagaEnv(2, seed=1, **sample).reset()
    norm = os.path.join(tempfile.gettempdir(), "saga-conformance-set-norm.npz")
    Normaliser.fit(obs.reshape(-1, obs.shape[-1]), state).save(norm)
    with open(norm, "rb") as f:
        loaded = "sha256:" + hashlib.sha256(f.read()).hexdigest()
    sv = VecSagaEnv(4, seed=3, normalise=norm, **sample)
    _, _, avail = sv.reset()
    Normaliser.fit(obs.reshape(-1, obs.shape[-1]) + 1, state).save(norm)       # fitted again: other bytes
    for _ in range(8):
        _, _, avail, _, _, _ = sv.step(np.array([[int(rng.choice(np.flatnonzero(a))) for a in w] for w in avail], dtype=np.int32))
    held = os.path.join(tempfile.gettempdir(), "saga-conformance-set.json")
    sv.save_replay(held)
    r = json.load(open(held, encoding="utf-8"))
    check("a replay names the normaliser by the bytes the environment loaded, not the file as it is now",
          r["env"].get("normalise") == loaded, "%s against %s" % (r["env"].get("normalise"), loaded))
    eps = r["episodes"]
    k = next((k for k, e in enumerate(eps) if e["map"]["sim_hash"] != eps[0]["map"]["sim_hash"]), None)
    ok, said = False, "no world on the set's other map"
    if k is not None:
        options = replays.options(held, k)
        one = SagaEnv(**options)
        one.reset(seed=eps[k]["seed"])
        for acts in eps[k]["actions"]:
            one.step(acts)
        ok = one.map_info()["sim_hash"] == eps[k]["map"]["sim_hash"] and one.state_hash() == eps[k]["hash"] \
            and "normalise" not in options
        said = "episode %d: %d against %d" % (k, one.state_hash(), eps[k]["hash"])
    check("a world on a set's other map replays alone from its episode's options, on that map, to its hash", ok, said)
    page = os.path.join(tempfile.gettempdir(), "saga-conformance-maps.html")
    run = subprocess.run([sys.executable, "-m", "pysaga.replay", path, "-o", page], env=_child_env(),
                         capture_output=True, text=True, encoding="utf-8")
    check("rl_replay plays every episode on its own map to its hash", run.returncode == 0
          and run.stdout.count("hash ok") == 4, (run.stdout + run.stderr).strip().splitlines()[-1] if (run.stdout + run.stderr).strip() else "")
    pics = _page_maps(page)
    check("and the page carries each map plain, of its size, and no picture of the game",
          len(pics) == 4 and all(m.get("plain") and _png_size(m["plain"]) == (m["w"], m["h"]) and set(m) == {"w", "h", "plain"}
                                 for m in pics.values()),
          "%d maps" % len(pics))

    named = SagaEnv(map_name=GREENHAVEN, kit="basic", scripted="0:melee")
    named.reset(seed=2)
    named.step([0])
    named.save_replay(path)
    r = json.load(open(path, encoding="utf-8"))
    h = r["episodes"][0]["map"]["sim_hash"]
    check("a map of the game travels in the file, by its simHash", list(r["maps"]) == [h] and r["episodes"][0]["map"]["seed"] == -1
          and '"format": "saga-map"' in r["maps"][h], h[:12])
    run = subprocess.run([sys.executable, "-m", "pysaga.replay", path, "-o", page], env=_child_env(), capture_output=True, text=True, encoding="utf-8")
    check("and replays from the text it carries", run.returncode == 0 and "hash ok" in run.stdout, run.stdout.strip()[-80:])
    # Recorded again from an environment a replay built (replays.options, on the map's text, compiled in
    # memory): the new file names the map by its name and carries its text, never "text:" and its JSON,
    # and replays to the same hash (notes/replays.md, *A map given by its text*)
    options = replays.options(path, 0)
    again = SagaEnv(**options)
    e0 = r["episodes"][0]
    again.reset(seed=e0["seed"])
    for acts in e0["actions"]:
        again.step(acts)
    path2 = os.path.join(tempfile.gettempdir(), "saga-conformance-again.json")
    again.save_replay(path2)
    raw = open(path2, encoding="utf-8").read()
    r2 = json.loads(raw)
    # named by the name the map gives itself, which a text carries (a file's name is not in it)
    own = json.loads(r["maps"][h])["name"]
    held = {"built on the text": str(options["map_name"]).startswith("text:"),
            "named in env": r2["env"]["map_name"] == own,
            "named in its episode": r2["episodes"][0]["map"]["source"] == own,
            "its text carried": list(r2["maps"]) == [h], "no text: written": '"text:' not in raw,
            "the same hash": again.state_hash() == e0["hash"]}
    check("a replay recorded again from a replayed map names it and carries its text, never the text as its name",
          all(held.values()), ", ".join(k for k, v in held.items() if not v) or r2["env"]["map_name"])
    run = subprocess.run([sys.executable, "-m", "pysaga.replay", path2, "-o", page], env=_child_env(), capture_output=True, text=True, encoding="utf-8")
    check("and replays to the same hash", run.returncode == 0 and "hash ok" in run.stdout, run.stdout.strip()[-80:])

    # A map naming a tileset nobody has still replays, plain like any other
    text = json.loads(r["maps"][h])
    text["tileset"] = "nowhere"
    own = os.path.join(tempfile.gettempdir(), "saga-conformance-untiled.json")
    with open(own, "w", encoding="utf-8", newline="\n") as f:
        json.dump(text, f)
    untiled = SagaEnv(map_name=own, kit="basic", scripted="0:melee")
    untiled.reset(seed=2)
    untiled.step([0])
    untiled.save_replay(path)
    run = subprocess.run([sys.executable, "-m", "pysaga.replay", path, "-o", page], env=_child_env(), capture_output=True, text=True, encoding="utf-8")
    pics = _page_maps(page) if run.returncode == 0 else {}
    check("a map naming a tileset nobody has replays, plain",
          run.returncode == 0 and "hash ok" in run.stdout and len(pics) == 1 and all(m.get("plain") for m in pics.values()),
          (run.stdout + run.stderr).strip()[-120:])

    print("\na curriculum over maps:")
    cur = VecSagaEnv(2, map_name=GREENHAVEN, map_schedule="0:gen:arena:size=50x40|100:" + GREENHAVEN + "|300:gen:field:size=60x50")
    cur.advance(0)
    cur.reset(seed=1)
    a = cur.map_info(0)["source"]
    cur.advance(150)
    cur.reset()
    b = cur.map_info(1)["source"]
    cur.advance(10 ** 6)
    cur.reset()
    c = cur.map_info(0)["source"]
    check("each entry from its step on, a file by its name", (a, b, c) == ("gen:arena:size=50x40", "Greenhaven.json", "gen:field:size=60x50"),
          "%s, %s, %s" % (a, b, c))
    for bad, words in (("x:gen:arena", "steps"), ("0:gen:arena:houses=3", "has no setting")):
        try:
            VecSagaEnv(1, map_schedule=bad)
            why = None
        except Exception as e:
            why = str(e)
        check("a schedule entry refused at once: %s" % bad, why is not None and words in why, str(why)[:90])
    try:
        SagaEnv(map_schedule="0:gen:arena")
        why = None
    except ValueError as e:
        why = str(e)
    check("a schedule on a single environment is refused, not ignored", why is not None and "runner=vec" in why, str(why)[:80])
    try:
        SagaEnv(map_name=GREENHAVEN, map_seed="episode")
        why = None
    except Exception as e:
        why = str(e)
    check("a map per episode of one map is refused", why is not None and "only a generated map" in why, str(why)[:90])


def terrain():
    """The terrain round an agent, asked for by name or in a mapping."""
    print("\nthe terrain patch:")
    base = SagaEnv(map_name=GREENHAVEN, observability="los+terrain:0")
    default = SagaEnv(map_name=GREENHAVEN, observability="los")
    named = SagaEnv(map_name=GREENHAVEN, observability="los+terrain:2")
    mapped = SagaEnv(map_name=GREENHAVEN, observability={"mode": "los", "terrain": 2})
    check("by name and in a mapping, 50 numbers more", named.get_obs_size() == mapped.get_obs_size() == base.get_obs_size() + 50,
          "%d, %d, %d" % (base.get_obs_size(), named.get_obs_size(), mapped.get_obs_size()))
    import jpype
    r = int(jpype.JClass("saga.sim.rl.Observability").DEFAULT_TERRAIN)
    patch = 2 * (2 * r + 1) ** 2
    check("a mode that names no radius has the default patch of %d, %d numbers, and records it" % (r, patch),
          default.get_obs_size() == base.get_obs_size() + patch and default.observability == "los+terrain:%d" % r,
          default.observability)
    named.reset(seed=3)
    d = named.describe_obs(0)
    check("named, and the agent's own block walkable", d.get("self:terrain:walk:0,0") == 1.0 and "self:terrain:sight:2,2" in d,
          str(d.get("self:terrain:walk:0,0")))
    check("the environment says which it is, as it was asked", named.observability == "los+terrain:2", named.observability)
    # describe_obs is raw whatever normalise is (the reference's word): the same fields and values
    # with a normaliser as without, while the observation the learner is handed is normalised
    import os, tempfile
    from pysaga.normalise import Normaliser
    norm = os.path.join(tempfile.gettempdir(), "saga-conformance-describe.npz")
    obs = np.stack([named.get_obs_agent(a) for a in range(named.n_agents)])
    Normaliser.fit(obs + np.arange(2, dtype=np.float32)[:, None], None).save(norm)
    scaled = SagaEnv(map_name=GREENHAVEN, observability="los+terrain:2", normalise=norm)
    scaled.reset(seed=3)
    check("describe_obs is raw, the same with a normaliser as without, and the learner's observation is not",
          scaled.describe_obs(0) == d and not np.array_equal(scaled.get_obs_agent(0), named.get_obs_agent(0)),
          "%d fields" % len(d))
    import json, os, tempfile
    named.step([0, 0])
    path = os.path.join(tempfile.gettempdir(), "saga-conformance-terrain.json")
    named.save_replay(path)
    r = json.load(open(path, encoding="utf-8"))
    options = replays.options(path)
    again = SagaEnv(**options)
    again.reset(seed=r["episodes"][0]["seed"])
    for acts in r["episodes"][0]["actions"]:
        again.step(acts)
    check("a replay under it rebuilds its environment and reaches the hash", again.get_obs_size() == named.get_obs_size()
          and again.state_hash() == r["episodes"][0]["hash"], options["observability"])


def monsters():
    """The map's monsters, asked for by number: blocks and targets, a replay of them."""
    import json, os, subprocess, tempfile
    from pysaga.vec import VecSagaEnv
    print("\nmonsters:")
    from pysaga import bridge
    homes = os.path.join(bridge.fixtures(), "homes.json")
    none = SagaEnv(map_name=homes, kit="basic")
    two = SagaEnv(map_name=homes, kit="basic", monsters=2)
    block = len([n for n in two._env.obsFieldNames(0) if str(n).startswith("a1:")])
    check("two monsters add two blocks to the observation and two targets",
          two.get_obs_size() == none.get_obs_size() + 2 * block
          and two.get_total_actions() == none.get_total_actions() + 2 and two.n_agents == none.n_agents,
          "obs %d -> %d, actions %d -> %d" % (none.get_obs_size(), two.get_obs_size(),
                                             none.get_total_actions(), two.get_total_actions()))
    try:
        SagaEnv(map_name=homes, monsters=-1)
        check("a negative number is refused", False)
    except ValueError as e:
        check("a negative number is refused", "monsters" in str(e), str(e))

    vec = VecSagaEnv(2, map_name=homes, kit="basic", monsters=2, scripted="1:melee")
    _, _, avail = vec.reset(seed=7)
    rng = np.random.default_rng(7)
    for _ in range(150):
        acts = np.zeros((2, 1), dtype=np.int32)
        for w in range(2):
            acts[w, 0] = int(rng.choice(np.flatnonzero(avail[w, 0])))
        _, _, avail, _, _, _ = vec.step(acts)
    path = os.path.join(tempfile.gettempdir(), "saga-conformance-monsters.json")
    vec.save_replay(path)
    r = json.load(open(path, encoding="utf-8"))
    check("the replay file records the monsters", r["env"].get("monsters") == 2, str(r["env"].get("monsters")))
    options = replays.options(path, 1)
    again = SagaEnv(**options)
    again.reset(seed=r["episodes"][1]["seed"])
    for acts in r["episodes"][1]["actions"]:
        again.step(acts)
    check("and a world of it replays to its hash, monsters and all", again.state_hash() == r["episodes"][1]["hash"],
          "%d against %d" % (again.state_hash(), r["episodes"][1]["hash"]))
    page = os.path.join(tempfile.gettempdir(), "saga-conformance-monsters.html")
    run = subprocess.run([sys.executable, "-m", "pysaga.replay", path, "-o", page], env=_child_env(), capture_output=True, text=True, encoding="utf-8")
    shown = run.returncode == 0 and "slime (monster)" in open(page, encoding="utf-8").read()
    check("rl_replay plays it to its hash and names the monsters on the page", shown,
          (run.stdout + run.stderr).strip().splitlines()[-1] if (run.stdout + run.stderr).strip() else "")


def zero_sum():
    """zero_sum by name through both environments: the rewards of a duel sum to zero at every
    step, the vectorised worlds match single ones, the refusals, and a replay with it."""
    import json
    import os
    import tempfile
    from pysaga.vec import VecSagaEnv

    print("\nzero_sum:")
    plain = SagaEnv(map_name=GREENHAVEN, kit="basic", reward="ladder")
    zs = SagaEnv(map_name=GREENHAVEN, kit="basic", reward="ladder", zero_sum="opponents")
    plain.reset(seed=21)
    zs.reset(seed=21)
    check("the environment answers its option by name", zs.zero_sum == "opponents" and plain.zero_sum == "none",
          "%s, %s" % (zs.zero_sum, plain.zero_sum))
    rng = np.random.default_rng(21)
    steps, off, apart, moved = 0, 0, 0, 0
    for _ in range(400):
        acts = [int(rng.choice(np.flatnonzero(np.array(plain.get_avail_agent_actions(a))))) for a in range(plain.n_agents)]
        _, r, t, tr, _ = plain.step(acts)
        _, z, t2, tr2, _ = zs.step(acts)
        steps += 1
        r, z = np.array(r, dtype=np.float64), np.array(z, dtype=np.float64)
        if abs(z.sum()) > 1e-5 or not np.allclose(z, [r[0] - r[1], r[1] - r[0]], atol=1e-5):
            off += 1
        if abs(r.sum()) > 1e-6:
            moved += 1
        if plain.state_hash() != zs.state_hash() or (t, tr) != (t2, tr2):
            apart += 1
        if t or tr:
            break
    check("a duel's opponents rewards are r0 - r1 and sum to zero, the game the same",
          steps > 50 and moved > 0 and off == 0 and apart == 0,
          "%d steps, %d raw sums not zero, %d off, %d apart" % (steps, moved, off, apart))

    vec = VecSagaEnv(2, map_name=GREENHAVEN, kit="basic", reward="dense", zero_sum="team", scripted="1:melee|kite")
    _, _, avail = vec.reset(seed=30)
    singles = [SagaEnv(map_name=GREENHAVEN, kit="basic", reward="dense", zero_sum="team",
                       scripted={1: b}) for b in ("melee", "kite")]
    for i, e in enumerate(singles):
        e.reset(seed=vec.episode_seed(i))
    mismatch, over = 0, [False, False]
    for _ in range(300):
        acts = np.zeros((2, 1), dtype=np.int32)
        for w in range(2):
            acts[w, 0] = int(rng.choice(np.flatnonzero(avail[w, 0])))
        _, _, avail, rewards, term, trunc = vec.step(acts)
        for i, e in enumerate(singles):
            if over[i]:
                continue
            _, r, t, tr, _ = e.step(acts[i].tolist())
            if not np.allclose(rewards[i], r) or vec.state_hash(i) != e.state_hash():
                mismatch += 1
            over[i] = t or tr
        if all(over):
            break
    check("a vectorised environment's worlds give a single environment's rewards", mismatch == 0, "%d mismatches" % mismatch)

    refusals = [
        ("an unknown name", dict(zero_sum="zero")),
        ("with common_reward", dict(zero_sum="all", common_reward=True)),
        ("with a Python reward", dict(zero_sum="all", reward=lambda prev, a, nxt, env: [0.0, 0.0])),
        ("in Monster Attack, one side", dict(zero_sum="all", mode="ma", map_name=os.path.join(
            os.path.dirname(GREENHAVEN), "homes.json"))),
    ]
    for what, kw in refusals:
        kw.setdefault("map_name", GREENHAVEN)
        why = None
        try:
            SagaEnv(**kw).reset(seed=1)
        except Exception as e:
            why = str(e)
        check("refused " + what, why is not None and "zero_sum" in why, (why or "not refused")[:90])

    path = os.path.join(tempfile.gettempdir(), "saga-conformance-zerosum.json")
    zs.save_replay(path)
    r = json.load(open(path, encoding="utf-8"))
    options = replays.options(path)
    again = SagaEnv(**options)
    again.reset(seed=r["episodes"][0]["seed"])
    for acts in r["episodes"][0]["actions"]:
        again.step(acts)
    check("the replay file records it, and replays to its hash", r["env"].get("zero_sum") == "opponents"
          and again.state_hash() == r["episodes"][0]["hash"], "%s, %d against %d" % (
          r["env"].get("zero_sum"), again.state_hash(), r["episodes"][0]["hash"]))



def loadout():
    """The loadout option, and the classes beside it: their shape normalised and the game's refusals
    passed on, carried by a replay file through both environments' one writer, read by the game's own
    replay player, the format's version the game's, and a policy export that cannot carry it refused."""
    import json
    import os
    import tempfile
    import jpype
    from pysaga.env import replay_version
    from pysaga.export import training_of
    from pysaga.vec import VecSagaEnv

    print("\nloadout:")
    # Slot 1 of a duel is the magician: the strike, an ice spell (92) and the ice magician's weapon (106)
    spec = {"1": {"abilities": [0, 92], "weapon": 106}}
    # And slot 0, the duel's warrior, named a magician (classes), as a yaml names it
    classes = {"0": "magician"}
    env = SagaEnv(map_name=GREENHAVEN, kit="basic", scripted="0:melee", time_limit=20, loadout=spec, classes=classes)
    check("a yaml's string slots are read as numbers", env.loadout == {1: {"abilities": [0, 92], "weapon": 106}}
          and env.classes == {0: "magician"}, "%s, %s" % (env.loadout, env.classes))
    refused = {}
    for name, kw in (("a command line's string", dict(loadout="1:weapon=106")),
                     ("a key it does not know", dict(loadout={1: {"weapons": 106}})),
                     ("abilities with progression", dict(loadout={1: {"abilities": [0]}}, progression=True, kit="dealt")),
                     ("another type's weapon", dict(loadout={0: {"weapon": 106}})),
                     ("a slot out of range", dict(loadout={5: {"weapon": 75}})),
                     ("a fraction", dict(loadout={1: {"weapon": 106.5}})),
                     ("a bool", dict(loadout={1: {"abilities": [True]}})),
                     ("a slot named twice", dict(loadout={1: {"weapon": 106}, "1": {"weapon": 100}})),
                     ("classes as a string", dict(classes="0:magician")),
                     ("a class of no name", dict(classes={0: "priest"}))):
        try:
            SagaEnv(map_name=GREENHAVEN, kit=kw.pop("kit", "basic"), **kw)
            refused[name] = ""
        except Exception as e:      # pysaga's own ValueError, or the game's IllegalArgumentException passed on
            refused[name] = str(e)
    check("refused with the game's reason", "config file" in refused["a command line's string"]
          and "weapons" in refused["a key it does not know"] and "progression" in refused["abilities with progression"]
          and "other character type" in refused["another type's weapon"] and "slot 5" in refused["a slot out of range"]
          and "whole number" in refused["a fraction"] and "whole number" in refused["a bool"]
          and "named twice" in refused["a slot named twice"]
          and "config file" in refused["classes as a string"] and "warrior, magician" in refused["a class of no name"],
          "; ".join("%s: %s" % kv for kv in refused.items()))

    env.reset(seed=4)
    rng = np.random.default_rng(3)
    for _ in range(150):
        legal = [a for a, ok in enumerate(env.get_avail_agent_actions(0)) if ok]
        _, _, term, trunc, _ = env.step([int(rng.choice(legal))])
        if term or trunc:
            break
    path = os.path.join(tempfile.gettempdir(), "saga-conformance-loadout.json")
    env.save_replay(path)
    r = json.load(open(path, encoding="utf-8"))
    options = replays.options(path, 0)
    again = SagaEnv(**options)
    again.reset(seed=r["episodes"][0]["seed"])
    for acts in r["episodes"][0]["actions"]:
        again.step(acts)
    check("a replay records the loadout and the classes and replays to its hash", r["env"].get("loadout") == spec
          and r["env"].get("classes") == classes and again.state_hash() == r["episodes"][0]["hash"],
          "%s, %s" % (r["env"].get("loadout"), r["env"].get("classes")))
    check("its format is the game's own", r["version"] == replay_version() == int(jpype.JClass("saga.sim.rl.ReplayFile").VERSION),
          str(r["version"]))
    sc = jpype.JClass("saga.sim.rl.ReplayPlayer").scenarioOf(jpype.JClass("saga.sim.rl.ReplaySources")(
        jpype.JClass("saga.sim.rl.ReplayFile").read(jpype.JClass("java.io.File")(path))))
    check("and the game's own replay player deals it", int(sc.weapons[1]) == 106 and list(sc.hotbars[1])[:2] == [0, 92]
          and int(sc.weapons[0]) == -1, str(list(sc.weapons)))
    check("  and makes slot 0 the magician the file names", int(sc.types[0]) == 1 and sc.classesNamed(), str(list(sc.types)))
    vec = VecSagaEnv(2, map_name=GREENHAVEN, kit="basic", scripted="0:melee", time_limit=20, loadout=spec, classes=classes, seed=2)
    vec.reset()
    vec.step(np.zeros((2, 1), dtype=np.int32))
    vpath = os.path.join(tempfile.gettempdir(), "saga-conformance-loadout-vec.json")
    vec.save_replay(vpath)
    v = json.load(open(vpath, encoding="utf-8"))
    check("the vectorised environment records it by the same writer", v["env"].get("loadout") == spec
          and v["env"].get("classes") == classes and set(v["env"]) == set(r["env"]), str(sorted(set(v["env"]) ^ set(r["env"]))))

    plain = SagaEnv(map_name=GREENHAVEN, kit="basic", scripted="0:melee")
    check("a file without a loadout or classes names neither, so an older pysaga still reads it",
          "loadout" not in plain.replay_env() and "classes" not in plain.replay_env()
          and "players" not in plain.replay_env(), str(sorted(plain.replay_env())))

    # Deathmatch's players, carried the same way: recorded where given, replayed to its hash, and the
    # game's replay player builds the episode with them (everyone for themselves at the map's points)
    dm = SagaEnv(map_name="Stoneybridge", mode="dm", players=3, scripted="1:melee,2:melee", time_limit=20)
    dm.reset(seed=6)
    for _ in range(60):
        legal = [a for a, ok in enumerate(dm.get_avail_agent_actions(0)) if ok]
        _, _, term, trunc, _ = dm.step([int(rng.choice(legal))])
        if term or trunc:
            break
    dpath = os.path.join(tempfile.gettempdir(), "saga-conformance-players.json")
    dm.save_replay(dpath)
    d = json.load(open(dpath, encoding="utf-8"))
    dagain = SagaEnv(**replays.options(dpath, 0))
    dagain.reset(seed=d["episodes"][0]["seed"])
    for acts in d["episodes"][0]["actions"]:
        dagain.step(acts)
    dsc = jpype.JClass("saga.sim.rl.ReplayPlayer").scenarioOf(jpype.JClass("saga.sim.rl.ReplaySources")(
        jpype.JClass("saga.sim.rl.ReplayFile").read(jpype.JClass("java.io.File")(dpath))))
    check("a deathmatch's players are recorded, replay to its hash, and the game's replay player builds them",
          d["env"].get("players") == 3 and dagain.state_hash() == d["episodes"][0]["hash"]
          and int(dsc.agents) == 3 and sorted(int(t) for t in dsc.teams) == [1, 2, 3],
          "%s players, %d agents" % (d["env"].get("players"), int(dsc.agents)))

    # The reference's own example is a check of the docs, run from the checkout by rl-test
    # (tools/public/reference_example.py): an installed pysaga holds no docs

    try:
        training_of(env, {"kit": "basic", "loadout": spec}, 0)
        export_refused = ""
    except ValueError as e:
        export_refused = str(e)
    check("a policy trained with a loadout weapon is not exported", "weapon 106" in export_refused, export_refused)
    bar_only = SagaEnv(map_name=GREENHAVEN, kit="basic", scripted="0:melee", loadout={1: {"abilities": [0, 92]}})
    t = training_of(bar_only, {"kit": "basic"}, 0)
    check("its bar is read from what was dealt, whatever the kit's name", t["kit"] == "dealt" and t["bar"][:2] == [0, 92],
          "%s %s" % (t["kit"], t["bar"]))


def macro():
    """The macro layout through pysaga: its options, its masks, the report, a replay, the vectorised
    environment and the macro-level wrapper (pysaga.macro)."""
    import json
    import os
    import tempfile
    from pysaga.vec import VecSagaEnv
    from pysaga.macro import MacroLevel, CONTINUE

    print("\nthe macro layout:")
    opts = dict(action_space="macro", macro_interrupts=["damaged", ("low_health", 0.3)], masks=[("engage_radius", 600)])
    env = SagaEnv(**opts)
    names = env.describe_actions(0)
    check("describe_actions names every action, continue and stop first",
          len(names) == env.get_total_actions() and names[:2] == ["continue", "stop"] and "landmark:shop" in names,
          "%d names, %d actions" % (len(names), env.get_total_actions()))
    check("the options are recorded as the game reads them",
          env.masks == ["engage_radius(600)"] and env.macro_interrupts == ["damaged", "low_health(0.3)"], str((env.masks, env.macro_interrupts)))

    refused = []
    for bad in (dict(action_space="macro", masks=["no_such_mask"]), dict(action_space="macro", macro_interrupts=["in_reach"]),
                dict(masks=["ready_only"]), dict(action_space="keys")):
        try:
            SagaEnv(**bad)
        except Exception:                       # noqa: BLE001 -- the game's refusal, whatever its class
            continue
        refused.append(bad)
    check("an unknown mask, interrupt or layout, and masks on the primitive layout, are refused", not refused, str(refused))

    # A walk begun: CONTINUE alone until it ends, then the agent decides again
    env.reset(seed=3)
    avail = env.get_avail_actions()
    region = next(a for a, n in enumerate(names) if n.startswith("region:") and avail[0][a])
    env.step([region, 1])
    forced = env.get_avail_agent_actions(0)
    check("a macro running: CONTINUE alone, and the report says so",
          int(forced.sum()) == 1 and forced[CONTINUE] == 1 and env.at_decision_point()[0] is False and env.decided()[0] is True
          and env.macro_ticks()[0] > 0, "%d legal, %s %s %s" % (forced.sum(), env.at_decision_point(), env.decided(), env.macro_ticks()))
    _, _, _, _, info = env.step([CONTINUE, 1])
    check("the episode's info carries nothing of it", not any(k for k in info if "macro" in k or "decid" in k), str(sorted(info)))

    # A mask of one's own: walks removed; and one that tries to add is held to the base
    def no_walks(e, agent, mask):
        for a, n in enumerate(names):
            if n.startswith(("step:", "region:", "landmark:")):
                mask[a] = 0
        return mask
    walks = SagaEnv(mask_fn=no_walks, **opts)
    walks.reset(seed=3)
    m = walks.get_avail_agent_actions(0)
    check("mask_fn removes what it names", not any(m[a] for a, n in enumerate(names) if n.startswith(("step:", "region:", "landmark:")))
          and m.sum() >= 2, "%d legal" % m.sum())
    adds = SagaEnv(mask_fn=lambda e, agent, mask: np.ones_like(mask), **opts)
    adds.reset(seed=3)
    plain = SagaEnv(**opts)
    plain.reset(seed=3)
    check("and one that adds is held to what the masks before it allow",
          np.array_equal(adds.get_avail_agent_actions(0), plain.get_avail_agent_actions(0)), "")

    # A replay of a macro episode, rebuilt from its file, reaches its hash
    rng = np.random.default_rng(7)
    rec = SagaEnv(**opts)
    rec.reset(seed=9)
    for _ in range(80):
        acts = [int(rng.choice(np.flatnonzero(m))) for m in rec.get_avail_actions()]
        _, _, term, trunc, _ = rec.step(acts)
        if term or trunc:
            break
    path = os.path.join(tempfile.gettempdir(), "saga-conformance-macro.json")
    rec.save_replay(path)
    r = json.load(open(path, encoding="utf-8"))
    options = replays.options(path)
    again = SagaEnv(**options)
    again.reset(seed=r["episodes"][0]["seed"])
    for acts in r["episodes"][0]["actions"]:
        again.step(acts)
    check("a macro episode's file names its layout and replays to its hash",
          r["env"].get("action_space") == "macro" and r["env"].get("macro_interrupts") == ["damaged", "low_health(0.3)"]
          and "mask_fn_applied" not in r["env"] and again.state_hash() == r["episodes"][0]["hash"],
          "%d against %d" % (again.state_hash(), r["episodes"][0]["hash"]))
    import jpype
    with open(path, encoding="utf-8") as f:
        read = str(jpype.JClass("saga.sim.rl.ReplayFile").parse(f.read(), "macro.json").space.describe())
    check("and the game's reader (the client's replay) reads the same options",
          read == "macro masks=engage_radius(600) interrupts=damaged;low_health(0.3)", read)
    # Recorded with a mask_fn: the file says one was applied; rebuilt without it, it replays alike
    fn = SagaEnv(mask_fn=no_walks, **opts)
    fn.reset(seed=9)
    for _ in range(60):
        acts = [int(rng.choice(np.flatnonzero(m))) for m in fn.get_avail_actions()]
        _, _, term, trunc, _ = fn.step(acts)
        if term or trunc:
            break
    fn.save_replay(path + ".fn")
    r = json.load(open(path + ".fn", encoding="utf-8"))
    options = replays.options(path + ".fn")
    again = SagaEnv(**options)
    again.reset(seed=r["episodes"][0]["seed"])
    for acts in r["episodes"][0]["actions"]:
        again.step(acts)
    check("one recorded with a mask_fn says one was applied, and replays to its hash without it",
          r["env"].get("mask_fn_applied") is True and again.state_hash() == r["episodes"][0]["hash"],
          "%s, %d against %d" % (r["env"].get("mask_fn_applied"), again.state_hash(), r["episodes"][0]["hash"]))

    # The vectorised environment: the same worlds as single ones, its report as arrays; mask_fn refused
    vec = VecSagaEnv(2, **opts)
    vec.reset(seed=20)
    singles = [SagaEnv(**opts) for _ in range(2)]
    for i, e in enumerate(singles):
        e.reset(seed=20 + i)
    same, rng = True, np.random.default_rng(3)
    for _ in range(40):
        _, _, avail = vec._read()
        acts = np.array([[int(rng.choice(np.flatnonzero(m))) for m in avail[w]] for w in range(2)], dtype=np.int32)
        vec.step(acts)
        for w, e in enumerate(singles):
            e.step(list(acts[w]))
            same &= vec.state_hash(w) == e.state_hash() and list(vec.at_decision_point()[w]) == e.at_decision_point()
    check("vectorised, every world steps and reports as a single environment", same, "")
    try:
        VecSagaEnv(2, mask_fn=no_walks, **opts)
        vrefused = False
    except TypeError:
        vrefused = True
    check("and refuses a Python mask_fn", vrefused, "")

    try:
        MacroLevel(VecSagaEnv(2, **opts))
        vec_refused = ""
    except TypeError as e:
        vec_refused = str(e)
    check("MacroLevel refuses a vectorised environment, by name", "VecSagaEnv" in vec_refused, vec_refused[:80])

    # A dataset's summary counts walk labels alone: an attack's distance is -1, never a walk of 0
    from pysaga.dataset import write_round

    class _Names(object):
        def of(self, who):
            return "player-0001"
    tr = dict(who="p", bot=False, type=0, actions=np.array([3, 90, 12, 0]), terminated=True, truncated=False,
              observations=np.zeros((4, 1), np.float32), masks=np.ones((4, 2), np.int8), rewards=np.zeros(4, np.float32),
              ticks=np.arange(4, dtype=np.int64) * 4, dynamics=np.zeros(4, np.int32), seen_distance=np.full(4, -1, np.int16),
              diverged=np.zeros(4, np.int8), elapsed_ms=np.full(4, -1, np.int32), late_label=np.zeros(4, np.int8),
              input_source=np.full(4, -1, np.int8), label_distance=np.array([10, -1, 30, -1], np.int16))
    out_dir = tempfile.mkdtemp(prefix="saga-conformance-")
    write_round([tr], {}, dict(fields=["x"]), out_dir, "round", _Names())
    summary = json.load(open(os.path.join(out_dir, "round.json"), encoding="utf-8"))["episodes"][0]
    check("a dataset's summary counts walk labels alone, their distances' largest and mean",
          summary["walk_labels"] == 2 and summary["max_label_distance"] == 30 and summary["mean_label_distance"] == 20.0,
          str({k: summary[k] for k in ("walk_labels", "max_label_distance", "mean_label_distance")}))

    # The wrapper: one transition per macro, its steps tiling the episode for each agent
    level = MacroLevel(SagaEnv(cutoff=20, **opts), gamma=0.9)
    obs, _ = level.reset(seed=5)
    rng = np.random.default_rng(11)
    steps, got = 0, []
    while True:
        point, avail = level.at_decision_point(), level.get_avail_actions()
        acts = [int(rng.choice(np.flatnonzero(avail[i]))) if point[i] else CONTINUE for i in range(level.env.n_agents)]
        obs, rewards, term, trunc, _, done = level.step(acts)
        steps += 1
        got += done
        if term or trunc or steps > 2000:
            break
    per = [sum(t["steps"] for t in got if t["agent"] == i) for i in range(level.env.n_agents)]
    longer = sum(1 for t in got if t["steps"] > 1)
    check("MacroLevel: one transition per macro, their steps tiling each agent's episode",
          (term or trunc) and all(p == steps for p in per) and longer > 0 and all(abs(t["discount"] - 0.9 ** t["steps"]) < 1e-9 for t in got),
          "%d steps, per agent %s, %d transitions of more than one step" % (steps, per, longer))


    # A trained macro policy: its file says its actions, Java reads them, and it plays as a bot
    import jpype
    from pysaga import export as rl_export
    NeuralPolicy = jpype.JClass("saga.sim.rl.NeuralPolicy")
    menv = SagaEnv(map_name=GREENHAVEN, **opts)
    jenv = menv._env
    obs, actions, hidden = int(jenv.obsSize()), int(jenv.totalActions()), 8
    fields = [str(n) for n in jenv.obsFieldNamesOfSlot(0)]
    rng = np.random.default_rng(13)
    u = lambda *shape: rng.uniform(-0.3, 0.3, shape).astype(np.float32)
    t = {"fc1.weight": u(hidden, obs + 1), "fc1.bias": u(hidden), "fc2.weight": u(actions, hidden), "fc2.bias": u(actions),
         "rnn.weight": u(hidden, hidden), "rnn.bias": u(hidden)}
    ppath = os.path.join(tempfile.gettempdir(), "saga-conformance-macro.policy")
    rl_export.write_policy(ppath, t, obs, actions, hidden, False, 2, False, menv.observability, fields, np.array([1.0], np.float32),
                           False, "conformance macro", training=rl_export.training_of(menv, {}, 0))
    tr = NeuralPolicy.weights(ppath).training
    check("a macro policy's file says its actions, the layout's and the bots' versions, and Java reads them",
          str(tr.space.describe()) == "macro masks=engage_radius(600) interrupts=damaged;low_health(0.3)"
          and int(tr.layoutVersion) == int(jpype.JClass("saga.sim.rl.MacroActions").VERSION)
          and int(tr.botsVersion) == int(jpype.JClass("saga.sim.rl.Bots").VERSION) and not bool(tr.maskDropped)
          and NeuralPolicy.refusal(NeuralPolicy.weights(ppath)) is None,
          "%s, %d, %d" % (tr.space.describe(), tr.layoutVersion, tr.botsVersion))
    ended = False
    for scripted_in in (SagaEnv(map_name=GREENHAVEN, scripted="neural:" + ppath, cutoff=30),
                        SagaEnv(map_name=GREENHAVEN, scripted="neural:" + ppath, cutoff=30, **opts)):
        scripted_in.reset(seed=6)
        for _ in range(scripted_in.episode_limit):
            _, _, term, trunc, _ = scripted_in.step([1 if scripted_in.action_space == "macro" else 0])
            if term or trunc:
                ended = True
                break
        if not ended:
            break
    check("and plays as a bot, beside a learner of either layout", ended, "")
    with open(ppath, encoding="utf-8") as f:
        text = f.read()
    with open(ppath + ".newer", "w", encoding="utf-8", newline="\n") as f:
        f.write(text.replace("layout_version %d" % int(tr.layoutVersion), "layout_version %d" % (int(tr.layoutVersion) + 1)))
    why = NeuralPolicy.refusal(NeuralPolicy.weights(ppath + ".newer"))
    check("a file of a newer macro layout is refused, saying so", why is not None and "newer than this game's" in str(why), str(why))
    # An older layout's file: append-only, its indices keep their meaning, but its network has fewer
    # outputs than this layout has actions. Refused by the count, as any file of another size is
    short = {k: (v[:-9] if k.startswith("fc2.") else v) for k, v in t.items()}
    rl_export.write_policy(ppath + ".older", short, obs, actions - 9, hidden, False, 2, False, menv.observability, fields,
                           np.array([1.0], np.float32), False, "conformance macro", training=rl_export.training_of(menv, {}, 0))
    why = NeuralPolicy.refusal(NeuralPolicy.weights(ppath + ".older"))
    check("a file of fewer actions than the layout (an older version's) is refused, naming both counts",
          why is not None and ("%d actions" % (actions - 9)) in str(why) and str(actions) in str(why), str(why))
    fenv = SagaEnv(map_name=GREENHAVEN, mask_fn=no_walks, **opts)
    try:
        rl_export.training_of(fenv, {}, 0)
        export_refused = ""
    except ValueError as e:
        export_refused = str(e)
    dropped = rl_export.training_of(fenv, {}, 0, drop_mask_fn=True)
    rl_export.write_policy(ppath + ".dropped", t, obs, actions, hidden, False, 2, False, fenv.observability, fields,
                           np.array([1.0], np.float32), False, "conformance macro", training=dropped)
    check("one trained with a mask_fn is not exported, but with drop_mask_fn its file says a mask was dropped",
          "drop_mask_fn=True" in export_refused and bool(NeuralPolicy.weights(ppath + ".dropped").training.maskDropped),
          export_refused[:80])


def epymarl_config():
    """EPyMARL's side of the contract: saga.yaml declares every option the environment takes,
    since sacred refuses a key it lacks (training.md), and the macro layout comes through the
    wrapper as a command line hands it over -- its lists as strings."""
    import inspect
    import os
    import re
    import pysaga
    from pysaga.epymarl.saga_wrapper import SagaWrapper

    print("\nEPyMARL's config:")
    yaml_path = os.path.join(os.path.dirname(pysaga.__file__), "epymarl", "saga.yaml")
    keys, inside = set(), False
    for line in open(yaml_path, encoding="utf-8"):
        if re.match(r"^env_args:\s*$", line):
            inside = True
            continue
        if inside and re.match(r"^\S", line):
            break
        m = re.match(r"^  (\w+):", line)
        if inside and m:
            keys.add(m.group(1))
    params = set(inspect.signature(SagaEnv.__init__).parameters) - {"self", "kwargs"}
    # A function cannot be written in a config; the two EPyMARL hands every environment itself
    missing = sorted(params - keys - {"mask_fn", "common_reward", "reward_scalarisation"})
    check("saga.yaml declares every option the environment takes", not missing, "missing: %s" % missing)
    # EPyMARL hands every key of the yaml to the environment its runner makes: the parallel
    # runner's SagaEnv (through the wrapper) and the vec runner's VecSagaEnv alike
    from pysaga.vec import VecSagaEnv
    for cls in (SagaEnv, VecSagaEnv):
        taken = set(inspect.signature(cls.__init__).parameters)
        refused = sorted(keys - taken)
        check("every option saga.yaml declares is taken by %s" % cls.__name__, not refused, "refused: %s" % refused)
    w = SagaWrapper(map_name=GREENHAVEN, action_space="macro", masks="ready_only;engage_radius(600)",
                    macro_interrupts="damaged;low_health(0.3)", macro_check=0, common_reward=False, reward_scalarisation="sum")
    w.reset(seed=2)
    steps = 0
    for _ in range(30):
        acts = [int(np.flatnonzero(m)[-1]) for m in w.get_avail_actions()]
        _, _, term, trunc, _ = w.step(acts)
        steps += 1
        if term or trunc:
            break
    check("the macro layout through the wrapper, its masks and interrupts as one string each",
          w.masks == ["ready_only", "engage_radius(600)"] and w.macro_interrupts == ["damaged", "low_health(0.3)"] and steps > 0,
          "%s %s" % (w.masks, w.macro_interrupts))


if __name__ == "__main__":
    sys.exit(main())
