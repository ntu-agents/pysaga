"""Large models play characters: a VLA, VLM or LLM, local or behind an API, as a player.

Such a model is far slower than the game decides (a tick is 50 ms, a decision a few ticks), so
pysaga gives it two layers:

- ModelEnv, the game with every learner played by a model. It never reads a clock: an answer
  comes with the tick it was asked on and its latency in ticks, and lands on the first decision
  at or after that tick plus the latency. Until then the character does its fallback:
  "continue" (the default: the running macro runs on, or the latched movement holds), "stop"
  (stop once, then continue), or, with the primitive actions, a built-in bot's name.
- ModelRunner, which calls the models and is the one reader of a clock (one function, handed
  in). Its clock decides what an answer's latency is:
    "paused"       the world waits for every answer (latency 0);
    "fixed:<ms>"   every answer takes that long, whatever the model took;
    "measured"     every answer takes as long as the model took, at the game's speed.
  Each mode replays exactly: the episode is the actions applied on each decision.

Every observation is the RL observation (vector, mask), its fields by name, a summary drawn
mechanically from them, the legal actions by name, and the time it is given (budget). With
`image=dict(...)` it carries the agent's frame too, and the frames of the decisions since its
last question, each with its tick (pysaga.frames: drawn from the observation alone).
"""
import concurrent.futures
import math
import time

import numpy as np

from .env import SagaEnv
from .frames import GameLook, PlainLook, VIEW

#: A tick of the game, in milliseconds.
TICK_MS = 50

#: Why ModelEnv.advance returned.
ENDED, BOUND, ASK = 0, 1, 2


class Observation(object):
    """What an agent is asked on: one tick's observation of it, and its time.

    tick           the world tick it shows
    since_last     ticks since this agent's last observation (None for its first)
    vector, mask   the RL observation and action mask (numpy)
    fields         {field name: value}, the same numbers as vector
    summary        the fields that are not zero, one "name: value" a line
    legal          the names of the actions the mask allows, in index order
    budget         {"tick_ms", "decision_ticks", "decision_ms", "clock", "latency_ms",
                    "latency_ticks", "last_latency_ms", "last_latency_ticks"}: the decision
                   grid, what an answer costs under this clock, and the last answer's cost
    image          the agent's frame of this tick (numpy uint8, height x width x 3), or None
                   where the env draws none
    frames         [(tick, image), ...]: the frames kept since the agent's last question, in
                   tick order, this one last ([] where the env draws none)
    """

    def __init__(self, agent, tick, since_last, vector, mask, names, field_names, budget, image=None, frames=()):
        self.agent = agent
        self.tick = tick
        self.since_last = since_last
        self.vector = vector
        self.mask = mask
        self._names = names
        self.fields = dict(zip(field_names, (float(v) for v in vector)))
        self.summary = "\n".join("%s: %g" % (k, v) for k, v in self.fields.items() if v != 0)
        self.legal = [names[i] for i in range(len(names)) if mask[i]]
        self.budget = budget
        self.image = image
        self.frames = list(frames)

    def parse(self, answer):
        """The action an answer names, or None.

        An int is an index, kept where the mask allows it. A string is read in this order: the
        whole answer (trimmed of spaces, quotes and a final full stop) a legal action's name;
        else exactly one legal name standing as a word in it (the longest, where one contains
        another); else nothing. A name the mask refuses is not read as an action.
        """
        if answer is None:
            return None
        if isinstance(answer, (int, np.integer)):
            a = int(answer)
            return a if 0 <= a < len(self.mask) and self.mask[a] else None
        text = str(answer).strip().strip("'\"`").rstrip(".").strip()
        legal = set(self.legal)
        if text in legal:
            return self._names.index(text)
        found = [n for n in self.legal if _word_in(n, text)]
        found = [n for n in found if not any(n != m and n in m for m in found)]
        return self._names.index(found[0]) if len(found) == 1 else None


def _word_in(name, text):
    """Whether `name` stands in `text` as a word: no letter, digit, colon or comma on either side."""
    start = 0
    while True:
        i = text.find(name, start)
        if i < 0:
            return False
        before = text[i - 1] if i > 0 else " "
        after = text[i + len(name)] if i + len(name) < len(text) else " "
        if not _part(before) and not _part(after):
            return True
        start = i + 1


def _part(c):
    return c.isalnum() or c in ":,_"


class ModelEnv(object):
    """The game with each learner played by a model (see the module's text).

    Takes every option SagaEnv takes (map_name, mode, team_size, scripted, action_space,
    observability, frame_skip, ...): the slots `scripted` names are bots, and every other
    slot is a model's. `fallback` is one name for every model, or {agent: name}. The
    decision grid is frame_skip, one for every model. A Python reward is refused: the
    rewards are summed in the game, decision by decision.

    `image`: None (no image), or a dict of
      look   "plain": drawn from the observation (pysaga.frames.PlainLook); "game": the game's own
             pictures of the state the agent observes, drawn by the game client in a child
             process (pysaga.frames.GameLook; installed, python -m pysaga.fetch_client first)
      view   (width, height) of the game's pixels around the agent, (800, 600) by default
      size   (width, height) of the image handed out, scaled by nearest pixel; None: the view
      every  keep each agent's frame every that many decisions between its questions, handed
             over with the next one (Observation.frames); None keeps none but the question's own
      hud    True (the game look alone): the agent's own HUD over its view, as a player's window
             shows it (pysaga.frames.GameLook); False by default
      weather  one kind of weather drawn over the view (the game look alone): "cloudy", "fog", "rain",
             "thunder" or "snow"; None by default, no weather
    """

    def __init__(self, fallback="continue", image=None, **options):
        if callable(options.get("reward")):
            raise ValueError("ModelEnv sums the game's rewards decision by decision; a Python reward "
                             "would need a call each decision: give a named reward")
        if "awaits" in options:
            raise ValueError("every model awaits its decisions: ModelEnv sets awaits itself")
        self.env = SagaEnv(awaits="all", **options)
        n = self.env.n_agents
        if isinstance(fallback, dict):
            unknown = sorted(set(fallback) - set(range(n)))
            if unknown:
                raise ValueError("fallback names agents %s; the models are agents 0 to %d" % (unknown, n - 1))
            fallbacks = [str(fallback.get(k, "continue")) for k in range(n)]
        else:
            fallbacks = [str(fallback)] * n
        from saga.sim.rl import ModelPlay
        self.fallbacks = fallbacks
        self._jpype = self.env._jpype
        self._look, every = _image(self.env, image)
        # What a kept frame holds is the look's to name (its keep), so a look is never handed what it cannot draw
        keep = ModelPlay.Keep.valueOf("ROWS" if self._look is None else self._look.keep)
        self._play = ModelPlay(self.env._env, self._jpype.JArray(self._jpype.JString)(fallbacks), every, keep)
        self._names = [self.env.describe_actions(k) for k in range(n)]
        self._fields = [[str(f) for f in self.env._env.obsFieldNames(k)] for k in range(n)]
        self._seen = [None] * n
        self._last = [None] * n

    @property
    def n_agents(self):
        return self.env.n_agents

    @property
    def frame_skip(self):
        return self.env.frame_skip

    def action_names(self, agent=0):
        """Every action's name by index, for `agent`: the game's one list (describe_actions)."""
        return list(self._names[agent])

    def reset(self, seed):
        """A fresh episode of seed `seed`: nothing asked, nothing in flight."""
        self._play.reset(int(seed))
        from .env import _map_entry
        self._map = _map_entry(self.env._env)
        self._seen = [None] * self.n_agents
        self._last = [None] * self.n_agents
        self._seed = int(seed)

    def tick(self):
        return int(self._play.tick())

    def advance(self, bound=None):
        """Steps decisions until the episode ends (ENDED), the next would begin at or past `bound`
        (BOUND), or an agent is to be asked (ASK: due() names them)."""
        b = (1 << 62) if bound is None else int(bound)
        return int(self._play.run(b))

    def over(self):
        return bool(self._play.over())

    def due(self):
        """The agents to be asked now."""
        return [int(k) for k in self._play.due()]

    def ask(self, agent, budget=None):
        """Asks `agent`, due now: returns its Observation of this tick."""
        k = int(agent)
        tick = int(self._play.ask(k))
        since = None if self._seen[k] is None else tick - self._seen[k]
        self._seen[k] = tick
        e = self.env._env
        vector = np.asarray(e.obs(k), dtype=np.float32).copy()
        mask = np.asarray(e.availActions(k), dtype=np.int64).copy()
        b = {"tick_ms": TICK_MS, "decision_ticks": self.frame_skip, "decision_ms": TICK_MS * self.frame_skip}
        last = self._last[k]
        b["last_latency_ms"] = None if last is None else last[0]
        b["last_latency_ticks"] = None if last is None else last[1]
        b.update(budget or {})
        image, frames = None, []
        if self._look is not None:
            kept = self._play.kept(k)
            ticks = [int(t) for t in kept.ticks]
            rows = np.asarray(kept.rows, dtype=np.float32).reshape(len(ticks), -1) if ticks else []
            frames = [(t, self._look.kept(k, kept, i, rows[i])) for i, t in enumerate(ticks) if t < tick]
            image = self._look.now(k, vector, self._play)
            frames.append((tick, image))
        return Observation(k, tick, since, vector, mask, self._names[k], self._fields[k], b, image, frames)

    def answer(self, agent, action, latency_ticks, latency_ms=None):
        """`agent`'s answer: an action index, or None for none, after `latency_ticks` ticks.
        Returns the tick it is to land on (the first decision at or after it lands)."""
        k = int(agent)
        a = -1 if action is None else int(action)       # ActionRunner.NODECISION
        self._last[k] = (latency_ms, int(latency_ticks))
        return int(self._play.answer(k, a, int(latency_ticks)))

    def returns(self):
        """Each agent's return over the episode so far: its rewards summed over the decisions stepped."""
        rows = np.asarray(self._play.rewards(), dtype=np.float64).reshape(-1, self.n_agents)
        return [float(r) for r in rows.sum(axis=0)]

    def landings(self):
        """Each answer that landed: agent, asked tick, tick it was to land on, tick it landed on,
        the action given (-1: none) and the action applied."""
        flat = [int(x) for x in self._play.landings()]
        n = int(self._jpype.JClass("saga.sim.rl.ModelPlay").LANDING)
        names = [str(o) for o in self._jpype.JClass("saga.sim.rl.ModelPlay").OUTCOMES]
        keys = ("agent", "asked", "due", "landed", "given", "applied")
        return [dict(zip(keys, flat[i:i + 6]), outcome=names[flat[i + 6]]) for i in range(0, len(flat), n)]

    def counts(self):
        """Each outcome's landings over the episode: ok, no_answer, made_legal, refused, not_begun (only those met)."""
        return {str(k): int(v) for k, v in self._play.counted().items()}

    def rows(self):
        """The episode's joint actions, one row a decision, as stepped."""
        return [[int(a) for a in row] for row in self._play.rows()]

    def winner(self):
        return int(self.env._env.winner())

    def close(self):
        """Ends what the environment started beside it (the game look's render child)."""
        if self._look is not None:
            self._look.close()

    def save_replay(self, path="saga_replay.json"):
        """The episode since the last reset as a saga-replay file: the options (every model's
        learner awaits its decisions), the seed and the actions applied on each decision, a
        decision with no answer landed as -1. pysaga.replay plays it again with no model and
        checks the hash it reached."""
        self.env._replay = {"seed": self._seed, "actions": self.rows(), "map": self._map, "placement": None}
        self.env.save_replay(path)


def _image(env, image):
    """An image option read: (the look that draws it or None, every how many decisions a frame is kept or 0)."""
    if image is None:
        return None, 0
    if not isinstance(image, dict):
        raise ValueError("image is a dict (look, view, size, every, hud, weather), not %r" % (image,))
    unknown = sorted(set(image) - {"look", "view", "size", "every", "hud", "weather"})
    if unknown:
        raise ValueError("image has no option %s: look, view, size, every, hud, weather" % ", ".join(unknown))
    look = image.get("look", "plain")
    if look not in ("plain", "game"):
        raise ValueError("image look %r: plain or game" % (look,))
    every = image.get("every")
    if every is not None and (not isinstance(every, (int, np.integer)) or int(every) < 1):
        raise ValueError("image every %r: a whole number of decisions, 1 or more, or None" % (every,))
    hud = image.get("hud", False)
    if not isinstance(hud, bool):
        raise ValueError("image hud %r: True or False" % (hud,))
    if hud and look != "game":
        raise ValueError("image hud: the game look's alone (look=\"game\"); the plain look draws no HUD")
    weather = image.get("weather")
    if weather is not None and look != "game":
        raise ValueError("image weather: the game look's alone (look=\"game\"); the plain look draws none")
    if look == "plain":
        return PlainLook(env, image.get("view", VIEW), image.get("size")), (0 if every is None else int(every))
    return GameLook(env, image.get("view", VIEW), image.get("size"), hud=hud, weather=weather), (0 if every is None else int(every))


class Agent(object):
    """A model as a player: `fn(observation) -> action` (an index, a name or the model's reply,
    read by Observation.parse; None for none), or an async def. `max_latency` (seconds): an
    answer that takes longer is dropped and counted, and lands as none at that latency.
    `on_error`: "raise" stops the run, "fallback" counts it and lands as none (the default:
    raise when paused, fallback otherwise)."""

    def __init__(self, fn, max_latency=None, on_error=None):
        if not callable(fn):
            raise TypeError("an agent is a function of an observation")
        if on_error not in (None, "raise", "fallback"):
            raise ValueError("on_error is 'raise' or 'fallback', not %r" % (on_error,))
        self.fn = fn
        self.max_latency = None if max_latency is None else float(max_latency)
        self.on_error = on_error


class Result(object):
    """An episode played: its seed, returns and winner, every decision of every agent (asked,
    landed, latency, what was given and applied), the counts of answers refused or dropped,
    and the decisions each agent's fallback played."""

    def __init__(self, seed, returns, winner, decisions, counts, fallback_decisions, rows):
        self.seed = seed
        self.returns = returns
        self.winner = winner
        self.decisions = decisions
        self.counts = counts
        self.fallback_decisions = fallback_decisions
        self.rows = rows


def _clock_mode(clock):
    """("paused", None), ("fixed", ms) or ("measured", None), from the clock's word."""
    c = str(clock)
    if c in ("paused", "measured"):
        return c, None
    if c.startswith("fixed:"):
        try:
            ms = float(c[len("fixed:"):])
        except ValueError:
            ms = -1
        if ms >= 0:
            return "fixed", ms
    raise ValueError("clock is 'paused', 'fixed:<ms>' or 'measured', not %r" % (clock,))


def _ticks(ms):
    """The ticks an answer of `ms` milliseconds takes: whole ticks, rounded up."""
    return int(math.ceil(ms / TICK_MS - 1e-9)) if ms > 0 else 0


class ModelRunner(object):
    """Plays a ModelEnv's agents with their models, under a clock (see the module's text).

    agents: {agent: Agent or function}, one for every model of the env. clock: "paused",
    "fixed:<ms>" or "measured". now: the clock, a function returning seconds (time.monotonic);
    the one reading of time, handed in so a test can script it. It must never go back: a reading
    below the one before is refused, since an answer's landing behind the world is ruled out by it.

    Several models think at once, each on its own thread; the world runs ahead only to the
    earliest tick an unanswered model could still land on (the tick it was asked plus the time
    it has taken so far), so every answer lands on its asked tick plus its own latency however
    long the world takes to step, and the episode replays exactly.
    """

    def __init__(self, env, agents, clock="paused", now=time.monotonic):
        self.env = env
        self.mode, self.fixed_ms = _clock_mode(clock)
        self.clock = str(clock)
        self.now = now
        self._clock_last = None
        missing = [k for k in range(env.n_agents) if k not in agents]
        extra = sorted(set(agents) - set(range(env.n_agents)))
        if missing or extra:
            raise ValueError("one agent for every model: agents %s have none%s"
                             % (missing, "" if not extra else "; %s are no model's" % extra))
        self.agents = {k: (a if isinstance(a, Agent) else Agent(a)) for k, a in agents.items()}

    def _budget(self):
        if self.mode == "paused":
            return {"clock": "paused", "latency_ms": 0, "latency_ticks": 0}
        if self.mode == "fixed":
            return {"clock": self.clock, "latency_ms": self.fixed_ms, "latency_ticks": _ticks(self.fixed_ms)}
        return {"clock": "measured", "latency_ms": None, "latency_ticks": None}

    def _call(self, agent, obs):
        """The model's reply, or the exception it raised. It reads no clock: a latency is read by
        the runner's own thread when it takes the answer (_land), in the one sequence of readings
        the world's bound comes from, so an answer never lands before a tick the world has passed."""
        try:
            reply = agent.fn(obs)
            if hasattr(reply, "__await__"):
                import asyncio
                reply = asyncio.run(_awaited(reply))
            return reply, None
        except Exception as e:                     # noqa: BLE001 -- the agent's own error, handled by on_error
            return None, e

    def run_episode(self, seed):
        env = self.env
        env.reset(seed)
        pending = {}                               # agent -> (asked tick, start by the clock, future, obs)
        records = []
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(self.agents)))
        try:
            while True:
                bound = self._bound(pending)
                why = env.advance(bound)
                if why == ENDED:
                    break
                if why == ASK:
                    for k in env.due():
                        obs = env.ask(k, self._budget())
                        pending[k] = (obs.tick, self._read(), pool.submit(self._call, self.agents[k], obs), obs)
                    continue
                self._land(pending, records)
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        landed = {(l["agent"], l["asked"]): l for l in env.landings()}
        for r in records:
            r.update(landed.get((r["agent"], r["asked"]), {"landed": None}))
        rows = env.rows()
        played = [sum(1 for r in records if r["agent"] == k) for k in range(env.n_agents)]
        return Result(seed, env.returns(), env.winner(), records, env.counts(),
                      [len(rows) - p for p in played], rows)

    def _bound(self, pending):
        """The earliest tick an unanswered question could still land on, or None with none."""
        if not pending:
            return None
        now = self._read()
        best = None
        for k, (asked, start, _f, _o) in pending.items():
            if self.mode == "paused":
                low = asked
            elif self.mode == "fixed":
                low = asked + _ticks(self.fixed_ms)
            else:
                low = asked + int((now - start) * 1000 // TICK_MS)
                limit = self.agents[k].max_latency
                if limit is not None:              # never past the tick a dropped answer lands on
                    low = min(low, asked + _ticks(limit * 1000.0))
            best = low if best is None else min(best, low)
        return best

    def _land(self, pending, records):
        """Waits for the answer the world is held for (the one whose bound it reached), or, measured,
        for any answer or the next tick of time; answers every one that came, in asked order."""
        if self.mode == "measured":
            futures = [p[2] for p in pending.values()]
            concurrent.futures.wait(futures, timeout=TICK_MS / 1000.0, return_when=concurrent.futures.FIRST_COMPLETED)
        else:
            held = min(pending, key=lambda k: (pending[k][0], k))
            agent = self.agents[held]
            try:
                pending[held][2].result(timeout=agent.max_latency)
            except concurrent.futures.TimeoutError:
                pass                               # past its limit by the reading below: dropped there
        now = self._read()                         # read once: every answer taken or dropped now goes by this reading
        for k in sorted(pending, key=lambda k: (pending[k][0], k)):
            asked, start, fut, obs = pending[k]
            limit = self.agents[k].max_latency
            if limit is not None and now - start > limit:
                # Past the limit is dropped, done or not, so max_latency means one thing
                del pending[k]
                self._answer(k, (asked, start, fut, obs), records, None, None, "dropped: past max_latency", limit)
            elif fut.done():
                reply, err = fut.result()
                del pending[k]
                self._answer(k, (asked, start, fut, obs), records, reply, err, None, now - start)

    def _read(self):
        """The clock, read: the one door to `now`, which refuses a clock that goes back (the bound's
        invariant, that an answer never lands behind the world, rests on it)."""
        t = self.now()
        if self._clock_last is not None and t < self._clock_last:
            raise ValueError("the clock went back, from %r to %r: a ModelRunner's clock must never go back" % (self._clock_last, t))
        self._clock_last = t
        return t

    def _answer(self, k, entry, records, reply, err, note, took):
        asked, start, fut, obs = entry
        agent = self.agents[k]
        if err is not None:
            on_error = agent.on_error or ("raise" if self.mode == "paused" else "fallback")
            if on_error == "raise":
                raise err
            note = "error: %s: %s" % (type(err).__name__, err)
        action = None if note is not None else obs.parse(reply)
        took_ms = None if took is None else took * 1000.0
        if self.mode == "paused":
            ticks = 0
        elif self.mode == "fixed":
            ticks = _ticks(self.fixed_ms)
        else:
            ticks = _ticks(took_ms)
        self.env.answer(k, action, ticks, took_ms)
        records.append({"agent": k, "asked": asked, "latency_ms": took_ms, "latency_ticks": ticks,
                        "reply": None if note is not None else reply, "parsed": action is not None, "note": note})


async def _awaited(x):
    return await x
