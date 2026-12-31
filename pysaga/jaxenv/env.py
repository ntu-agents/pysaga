"""The environment: a reset from the bank, and a decision of frame-skip ticks, for one world.

A decision is the game's: the learners' actions made the world's on the decision's first tick and
nothing new on the rest, and each actor (a trained opponent, at its own rate) deciding on the ticks
its rate gives it, on what that tick hands it (on the first, what the decision before handed); the
world stepped frame-skip ticks, then the reward of the decision, the round's end (terminated), the
cutoff's (truncated), and the winner. A world whose episode ended is reset inside the same
decision, as the vector environment with auto-reset does: its seed moves on by the number of
worlds, its start is the bank's entry of that seed, every slot's record (records) and the
opponents' hidden states are fresh, and what the learners are handed is of the new start, the
flags of the episode that ended.

Every function takes the environment's static part and data (split), never the export. There are
two doors, each with its own rule for an episode's seed, and one decision behind both:

- The game's: a batch of the count split fixed, through reset and decision. World k of a reset
  from a seed takes that seed plus k, and each reset moves a world's seed on by the count, as the
  game's vector environment seeds its worlds, so the batch cannot be made of another size than
  the seeds assume.
- One world's, for a library that batches worlds itself and resets them from its own keys (the
  adapters): split with no count, then reset_one from an episode's two words, and decision_one,
  which resets inside from the next episode's words where the episode ended, or
  decision_one_unreset, which leaves the ended episode for the library to reset. Its episodes are
  exact game episodes, each reproducible from its words, not the vector environment's sequence
  for a seed.

Each door refuses a split made for the other, by name.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from . import bots, core, encode, jmath, macro, maps, policy, reward, step
from .core import Refused, Static

#: The winner as the game reports it: none while the round runs, a draw, a team overrun.
WINNER_NONE, WINNER_DRAW = 0, -1


def split(export, count=None, hit_chunk=None, own_records=None, critic=True):
    """The environment's (static, data): for the game's door, `count` worlds stepped together
    (their seeds move on by count at each reset); with no count, one world for the one world's
    door. Each slot is a learner, a trained opponent (policy_actor) or a built-in bot the package
    plays (bot_actor), each opponent an actor of its own rate; any other role is refused here by its
    name, as the reach refuses it. A trained opponent of the macro layout is two actors on its slot:
    its policy at its rate (policy_actor with its runner), and its runner every tick (runner_actor),
    the decider before its runner (tick_actors). In the macro layout the learners' macro runner is an
    actor of every tick, and a trained opponent of the primitive layout plays beside them, encoding its
    own observation and mask in its layout from the tick's facts (policy_actor's encodes). critic: whether
    the critic's state is made and handed; without it no program holds it, and what is handed names none."""
    # A built-in bot the package does not take, by its name: an export read with its reach unchecked
    # (a test's) is refused here as the reach refuses it
    missing = core.unported(None, None, export.scenario["roles"])
    if missing:
        raise Refused("%s: %s, built-in bots the package does not take yet (it takes %s)" % (
            export.path, ", ".join("%s is played by %r" % m for m in missing), ", ".join(core.PORTED["bots"])), missing)
    w, wd = export.split(hit_chunk, own_records)
    o, od = encode.split(export)
    r, rd = reward.split(export)
    runner = macro.split(export) if export.scenario["actionSpace"]["layout"] == "macro" else None
    learners, opponents, opponent_data, actors, bots_of = [], [], [], [], {}
    for slot, role in enumerate(export.scenario["roles"]):
        if role == "learner":
            learners.append(slot)
        elif isinstance(role, dict) and "sha256" in role:
            facts = export.policies[role["sha256"]][0]
            record = export.memory[slot] if export.memory else None
            own = None
            if macro.of_policy(export.policies, role):
                if not isinstance(facts.get("actionSpace"), dict):
                    raise Refused("%s: slot %d's trained policy carries no action space of its own: export it again" % (export.path, slot))
                own = macro.runner(export.path, export.scenario, facts["actionSpace"], [(slot, record)], policy.RECORD)
            p, pd = policy.split(export, role["sha256"])
            opponent, pd = policy_actor(slot, role, len(opponents), p, pd, record, facts["progression"] is True,
                                     export.scenario["frameSkip"], export.path, own, encodes=runner is not None)
            opponents.append([slot, p])
            opponent_data.append(pd)
            actors.append(opponent)
            if own is not None:
                actors.append(runner_actor((slot,), own, of_policy=True))
        elif isinstance(role, dict) and "policy" in role:
            a = bot_actor(slot, role, export.memory[slot] if export.memory else None,
                          export.scenario["frameSkip"], export.path)
            bots_of.setdefault((a.name, a.rate, a.first), []).append(a)
        else:
            raise Refused("%s: slot %d is played by %r, which the package does not take" % (export.path, slot, role))
    # One actor a bot's body (bots.body_of) over all the slots it plays (its rate, fresh words and reads
    # theirs too), each with its master: its part one body, mapped over them (bots.act)
    for (name, rate, first), group in bots_of.items():
        actors.append(actor("bot", tuple(a.slots[0] for a in group), rate, group[0].reads, name=name, first=first,
                            masters=tuple(a.masters[0] for a in group)))
    if runner is not None:
        actors.append(runner_actor(tuple(learners), runner))
    static = Static(world=w, observation=o, reward=r, learners=learners, opponents=opponents, actors=actors,
                    runner=runner, count=None if count is None else int(count), critic=bool(critic))
    data = {"world": wd, "observation": od, "reward": rd, "opponents": tuple(opponent_data)}
    return static, data


#: The modes whose winner is the team with the most points alone, a team holding points compared
#: though none of its players is present (World.result).
POINTS_ALONE = ("dom", "ctf")


# ---- The actors: what decides for a slot inside a decision ----

class Tick(NamedTuple):
    """What the actors of a tick read of the state as it stands before that tick's orders, computed
    once and shared by every actor and by the tick's orders (sees): the state's facts (encode.facts),
    the observation as floats [readers, obs] and the mask [readers, actions] of the slots whose actor
    reads them (readers), each None where no actor of the decision reads it, and who sees whom. The
    rows lie in the readers' order, not by slot, and JAX clamps an index past them without a word, so
    slot_rows alone takes one (check_jaxenv's READ_ROWS). On a decision's first tick each is what the
    decision before made (the carry, first_tick), never computed again."""
    facts: object
    read_obs: object
    read_mask: object
    sees: object


def actor(kind, slots, rate, reads, **fields):
    """An actor, a static part: its kind (ACTS names what acts for it), the slots it plays, the ticks
    between its decisions, what it reads of a tick (Tick's facts, obs, mask), and its kind's own
    static fields."""
    unknown = sorted(set(reads) - {"facts", "obs", "mask"})
    if kind not in ACTS or unknown or not isinstance(rate, int) or rate < 1:
        raise Refused("an actor of kind %r, reading %s, every %s ticks: no such actor" % (kind, sorted(reads), rate))
    return Static(kind=kind, slots=tuple(slots), rate=rate, reads=tuple(sorted(reads)), **fields)


def policy_actor(slot, role, j, p, pd, record, progression, frame_skip, where, own=None, encodes=False):
    """A trained opponent of slot `slot` (its role, the j-th opponent, its policy's static part p and
    data pd) as an actor, and its data. It decides every `rate` ticks (its file's frame skip, as the
    game reads it; frame_skip, the environment's, where the role names none), on its observation in
    its file's layout (a lenient bind's projection, the role's "project") and its mask as its own
    encoder opens progression's blocks (progression, its file's flag); greedy, or drawing from its own
    generator where its spec is sample:, seeded with the role's "salt". Its record is the export's
    memory layout for its slot (record), which must name policy.RECORD. A policy of the macro layout
    (own, its runner's static part, macro.runner, whose record follows policy.RECORD in the slot's)
    is of kind macro_policy: it reads the tick's facts and makes its observation and mask itself. So
    does one of the primitive layout where the environment's is the macro layout (encodes), whose
    tick hands the macro layout's: the primitive layout's observation and mask of the tick's facts,
    as its own encoder makes them."""
    spec = str(role.get("policy", ""))
    sampling, lenient = spec.startswith("sample:"), spec.endswith(":lenient")
    rate = role.get("rate", frame_skip)
    if own is None and (record is None or tuple(record.names) != policy.RECORD):
        raise Refused("%s: slot %d's record is %s, not a trained policy's %s"
                      % (where, slot, None if record is None else list(record.names), list(policy.RECORD)))
    pd = dict(pd)
    if sampling:
        if not isinstance(role.get("salt"), int):
            raise Refused("%s: slot %d samples and its role carries no salt" % (where, slot))
        pd["salt"] = jnp.int32(role["salt"])
    if lenient:
        project = role.get("project")
        if not isinstance(project, list) or len(project) != p.obs:
            raise Refused("%s: slot %d binds by name and its role carries no projection of its %d fields" % (where, slot, p.obs))
        pd["project"] = jnp.asarray(project, jnp.int32)
    if own is not None:
        return actor("macro_policy", (slot,), rate, ("facts",), opponent=j, sampling=sampling, lenient=lenient,
                     progression=progression, runner=own, encodes=True), pd
    return actor("policy", (slot,), rate, ("facts",) if encodes else ("obs", "mask"), opponent=j, sampling=sampling,
                 lenient=lenient, progression=progression, encodes=encodes), pd


def bot_actor(slot, role, record, frame_skip, where):
    """A built-in bot of slot `slot` (its role names it, as Bots.byName takes it) as an actor: one of
    core.PORTED's bots (split refused any other, core.unported), each a part of bots.py. It decides at its
    role's rate, the environment's (the game asks a built-in bot at no other), on the tick's sight
    and what its bot reads besides (bots.reads). Its record is the export's memory layout for its slot
    (record), whose names must be the bot's own words (bots.words: skillup's followed by its inner bot's), none where it keeps none;
    the layout's first values are its fresh words. Its name is the bot's body and its masters the slot
    the role names (bots.body_of)."""
    name, master = bots.body_of(str(role["policy"]))
    words = bots.words(name)
    names = () if record is None else tuple(record.names)
    if names != words:
        raise Refused("%s: slot %d's record is %s, not the %s bot's %s" % (where, slot, list(names), name, list(words)))
    return actor("bot", (slot,), int(role.get("rate", frame_skip)), bots.reads(name), name=name, masters=(master,),
                 first=() if record is None else tuple(int(v) for v in record.first))


def _bot_act(a, s, d, state, tick, memory, hidden, k):
    """A built-in bot's decisions on a tick for every slot it plays (bots.act), from the state before
    it, the tick's sight and, where the bot reads them, its facts: their world actions, and their
    records after it where it keeps one."""
    recs = (jnp.stack([memory[slot] for slot in a.slots]) if a.first
            else jnp.zeros((len(a.slots), 0), jnp.int32))
    actions, recs = bots.act(s.world, d["world"], state, tick.sees, s.world.scenario["frameSkip"], a.name, a.slots, a.masters, recs,
                             tick.facts)
    if a.first:
        memory = {**memory, **{slot: recs[i] for i, slot in enumerate(a.slots)}}
    return memory, hidden, {slot: actions[i] for i, slot in enumerate(a.slots)}


def _policy_act(a, s, d, state, tick, memory, hidden, k):
    """A trained opponent's decision on a tick (policy.decide): its world action, its record and
    hidden state after it."""
    slot, o, od = a.slots[0], s.observation, d["observation"]
    t, who = d["opponents"][a.opponent], (slot,)
    if a.encodes:
        seen, allowed = encode.floats(*encode.observation(o, od, state, tick.facts, who)), encode.mask(o, od, state, tick.facts, who)
    else:
        seen, allowed = slot_rows(s, tick, slot)
    obs = policy.in_file_layout(seen[0], t["project"] if a.lenient else None)
    mask = encode.mask_as(o, od, state, allowed, who, a.progression)[0]
    choice, words, h = policy.decide(s.opponents[a.opponent][1], t, a.sampling, obs, mask, memory[slot], hidden[slot],
                                     state["tick"])
    return {**memory, slot: words}, {**hidden, slot: h}, {slot: encode.to_world_action(s.observation, state, slot, choice)}


def _macro_policy_act(a, s, d, state, tick, memory, hidden, k):
    """A trained opponent of the macro layout on its decision's tick, as its runner's step takes it
    (ActionRunner.step): the runner's record ended on the tick's state (macro.end, of its observation
    in the macro layout), the network's choice on that observation in its file's layout and the
    runner's final mask (policy.decide, its own words the record's first), and that macro taken
    (macro.decide). No world action: its runner's actor gives the slot's on every tick, after it."""
    slot, m = a.slots[0], a.runner
    o, od, f = s.observation, d["observation"], tick.facts
    t = d["opponents"][a.opponent]
    rec = memory[slot]
    # The observation before end: it reads the goal's words (macro.observed_words), which end does not
    # write (macro.end_words; macro_test holds them apart)
    num, den = macro.slot_observation(m, o, od, state, f, slot, rec)
    rec = macro.end(m, o.world, rec, num, den, slot)
    who = (slot,)
    v, ids = macro.observed_view(o, od, state, f, slot), encode.others(o, state, who)[0]
    b = macro.base(o, od, state, f, who, a.progression)[0]
    mask = macro.final_mask(m, o, od, state, v, ids, b, slot, rec)
    obs = policy.in_file_layout(encode.floats(num, den), t["project"] if a.lenient else None)
    n = len(policy.RECORD)
    choice, words, h = policy.decide(s.opponents[a.opponent][1], t, a.sampling, obs, mask, rec[:n], hidden[slot],
                                     state["tick"])
    rec = macro.decide(m, o, od, state, v, ids, b, slot, rec.at[:n].set(words), choice)
    return {**memory, slot: rec}, {**hidden, slot: h}, {}


def runner_actor(slots, m, of_policy=False):
    """A macro runner (macro.py, MacroRunner; m its static part) for these slots as an actor: every
    tick it gives each slot's world action (macro.tick) on the facts of the state before that tick.
    The learners' (their macro action taken before the decision's first tick, _decided, their
    records ended on the state the decision reaches, _observed), or a trained opponent's own
    (of_policy: its record its decider's, which ends it and takes its choice, _macro_policy_act)."""
    return actor("runner", slots, 1, ("facts",), m=m, of_policy=of_policy)


def _runner_act(a, s, d, state, tick, memory, hidden, k):
    """The macro runner's tick for each of its slots (macro.tick), each on its observed view of the
    tick's facts: their world actions and records after it. One program for every slot, mapped over
    them."""
    m, o, od = a.m, s.observation, d["observation"]

    def one(slot, rec):
        return macro.tick(m, o, od, state, macro.observed_view(o, od, state, tick.facts, slot), slot, rec)
    acts, recs = jax.vmap(one)(jnp.asarray(a.slots, jnp.int32), jnp.stack([memory[slot] for slot in a.slots]))
    return ({**memory, **{slot: recs[i] for i, slot in enumerate(a.slots)}}, hidden,
            {slot: acts[i] for i, slot in enumerate(a.slots)})


#: What acts for an actor, by its kind: act(a, s, d, state, tick, memory, hidden, k) gives (memory,
#: hidden, {slot: world action}), a the actor, d the data with its episode's map (world_view), state
#: the state before the tick's orders, tick its Tick, memory the records by slot, hidden the trained
#: policies' hidden states by slot, k the tick's index in the decision (static in the segments laid
#: out one by one, traced in the later segments' scan, env._later).
ACTS = {"policy": _policy_act, "macro_policy": _macro_policy_act, "bot": _bot_act, "runner": _runner_act}


def layout(s):
    """The decision's segments, ((first tick, ticks), ...), static: a segment begins where an actor
    may decide, and its ticks step the joint action of its first and nothing new after. Where every
    actor's rate divides the frame skip, the ticks an actor decides on are its rate's multiples from
    the decision's first (which is a multiple of the frame skip, an episode starting at tick 0): a
    segment begins at each, and an actor at the environment's rate makes one segment, a decision as
    it always was. Otherwise every tick is a segment, and an actor of a rate that does not divide the
    frame skip decides where the world's tick is a multiple of its rate (due), as the game's
    tickDecision decides it."""
    fs = s.world.scenario["frameSkip"]
    rates = [a.rate for a in s.actors]
    if all(divides(r, fs) for r in rates):
        starts = sorted({0} | {k for r in rates for k in range(0, fs, r)})
    else:
        starts = list(range(fs))
    return tuple((k, end - k) for k, end in zip(starts, starts[1:] + [fs]))


def divides(rate, fs):
    """Whether a rate divides the frame skip, both static: fs is one of the rate's multiples. The one
    statement of it: env.layout and env.due lay a decision out by it, and the comparisons' reach
    (env_test) counts by it."""
    return fs in range(0, fs + 1, rate)


def once_a_decision(rate, fs):
    """Whether an actor of this rate decides on a decision's first tick and on no other tick of it
    (its rate the frame skip), both static: due (env.due) at tick 0 alone. A comparison that holds a
    decision's first state alone judges such an actor (corpus.judged_slots)."""
    return divides(rate, fs) and tuple(range(0, fs, rate)) == (0,)


def due(s, a, k, state):
    """Whether actor a decides on tick k of the decision (state the state before it): static (True or
    False) where its rate divides the frame skip, else whether the world's tick is a multiple of its
    rate."""
    fs = s.world.scenario["frameSkip"]
    if divides(a.rate, fs):
        return k in range(0, fs, a.rate)
    return jmath.rem(state["tick"], a.rate) == 0


def scans(s):
    """Whether a decision's later segments (layout's after the first) are one scan (_later), a static
    choice: more than one, all of one length. Otherwise each is laid out on its own (_decision). The
    one statement of it: _decision steps by it, and the comparisons' reach (env_test) counts by it."""
    later = layout(s)[1:]
    return len(later) > 1 and len({ticks for _, ticks in later}) == 1


def due_later(s, a):
    """Whether actor a, its rate dividing the frame skip, decides at the later segments' starts, a
    static fact: False at none, True at all, None at some and not others, where the scanned start's
    own tick k decides (_later, k a multiple of a's rate). The one statement of it: _later steps by
    it, and the comparisons' reach (env_test) counts its None."""
    on = [due(s, a, k, None) for k, _ in layout(s)[1:]]
    return False if not any(on) else True if all(on) else None


def _reads(s):
    """What the decision's actors read of a tick, together."""
    return frozenset(r for a in s.actors for r in a.reads)


def readers(s):
    """The slots whose actor reads a tick's observation or mask (its reads), in slot order: whose rows a
    Tick holds, on every tick, and so whose the next decision's first tick takes from this one's end."""
    return tuple(sorted(slot for a in s.actors if {"obs", "mask"} & set(a.reads) for slot in a.slots))


def observed(s):
    """The slots whose observation and mask are made of the state a decision leaves: the learners, who
    are handed them, and the readers of the next decision's first tick. Nobody reads another's."""
    return tuple(sorted({*s.learners, *readers(s)}))


def places(who, slots):
    """Where these slots' rows lie among the observers who (encode's)."""
    return tuple(who.index(slot) for slot in slots)


def slot_rows(s, tick, slot):
    """The observation and the mask a Tick holds of one slot, each its one row, [1, ...]. The one place that takes a
    row of a Tick: the slot is found among the readers while the program is traced, so a slot whose
    actor reads none fails there."""
    row = encode.rows_of(places(readers(s), (slot,)))
    return tick.read_obs[row], tick.read_mask[row]


def first_tick(carry):
    """The Tick of a decision's first tick: what the decision before made of the state (_begin)."""
    return Tick(carry.get("facts"), carry.get("read_obs"), carry.get("read_mask"), carry["sees"])


def tick_of(s, d, state):
    """A later tick's Tick (a segment's that is not the decision's first), of the state before its
    orders: the facts made once (encode.facts, their one owner: who sees whom, which the orders
    take, among them), and what the actors read of them."""
    o, od = s.observation, d["observation"]
    reads, who = _reads(s), readers(s)
    f = encode.facts(o, od, state)
    return Tick(f if "facts" in reads else None,
                encode.floats(*encode.observation(o, od, state, f, who)) if "obs" in reads else None,
                encode.mask(o, od, state, f, who) if "mask" in reads else None, f.sees)


def winner(s, st):
    """Who won the round as it stands (the round over): the team of the one best player in
    deathmatch, the one best team in team deathmatch, by score, then kills, then fewer deaths; in
    domination and capture the flag the one team with the most points, a team holding points
    compared though none of its players is present; in Monster Attack every agent lost where the team
    was overrun, else the team won; a draw where several are best, none where nobody plays."""
    w = s.world
    mode = w.scenario["modeName"]
    players = (st["present"] != 0) & (st["kind"] == 0)
    if mode == "ma":
        # Monster Attack (World.result): overrun, every agent lost; else the one team held, the first
        # present player's of a team, team 1 where none is
        sided = players & (st["team"] > 0)
        held = jnp.where(sided.any(), st["team"][jnp.argmax(sided)], 1)
        return jnp.where(st["overrun"] != 0, w("SagaEnv.WINNER_LOST"), held).astype(jnp.int32)
    if mode == "dm":
        sides = players
        score, kills, deaths, team = st["score"], st["kills"], st["deaths"], st["team"]
    else:
        n = st["teamScore"].shape[0]
        team = jnp.arange(n)
        sides = jnp.stack([(t > 0) & (players & (st["team"] == t)).any() for t in range(n)])
        score = jnp.stack([step.score_of(w, st, t) for t in range(n)])
        kills, deaths = (jnp.stack([step.team_sum(w, st, t, f) for t in range(n)]) for f in ("kills", "deaths"))
        if mode in POINTS_ALONE:
            sides = sides | ((team > 0) & (st["teamScore"] != 0))
    top = jnp.max(jnp.where(sides, score, jnp.iinfo(jnp.int32).min))
    best = sides & (score == top)
    if mode not in POINTS_ALONE:
        most = jnp.max(jnp.where(best, kills, jnp.iinfo(jnp.int32).min))
        best = best & (kills == most)
        fewest = jnp.min(jnp.where(best, deaths, jnp.iinfo(jnp.int32).max))
        best = best & (deaths == fewest)
    count = best.astype(jnp.int32).sum()
    one = team[jnp.argmax(best)]
    return jnp.where(count == 0, WINNER_NONE, jnp.where(count == 1, one, WINNER_DRAW)).astype(jnp.int32)


def observe(s, d, st, memory=None):
    """What a state hands every agent: the observation's floats [agents, obsPairs], the mask
    [agents, actions], the critic's floats [criticPairs] (None where the split makes none), and who
    sees whom, which the order block of the decision's first tick judges the agents' casts by. The state's facts (who sees whom,
    what each perceives of each, the casts) are made once here and handed to all four, on the map
    the state's episode plays (world_view). memory: the records by slot, which the macro layout's
    observation and mask are of (_observed); a start's where it is None."""
    obs, mask, critic, f, _ = _observed(s, d, st, encode.everyone(s.world), memory)
    return obs, mask, critic, f.sees


def _observed(s, d, st, who, memory=None, ending=None):
    """observe's four of the observers who (the learners among them), with the state's facts whole in
    place of who sees whom, and the records by slot after them. In the macro layout the runners' records (a start's fresh ones where memory is
    None) are ended on this state (macro.end, MacroRunner.end: whether the next decision is a
    decision point), where ending says or every one where it is None, and each observer is handed the
    macro layout's observation and final mask of them. The observation end compares is the one
    handed: end writes no word the observation's macro block reads (macro.observe, the goal's)."""
    o, od = s.observation, world_view(s, d, st)["observation"]
    f = encode.facts(o, od, st)
    critic = encode.floats(*encode.critic(o, od, st, f)) if s.critic else None
    if s.runner is None:
        obs = encode.floats(*encode.observation(o, od, st, f, who))
        return obs, encode.mask(o, od, st, f, who), critic, f, memory
    m, w = s.runner, o.world
    if memory is None:
        memory = {slot: fresh(s, d, st) for slot, fresh in records(s)}
    learners = tuple(s.learners)
    # A slot no learner plays is handed what the environment's runner for it hands, made and ended at
    # the reset and never decided after (SagaEnv's runners): no goal, at a decision point, a fresh
    # record's; its own player's runner is its actor's
    recs = jnp.stack([memory[a] if a in learners else macro.fresh(m) for a in who])
    num, den = macro.observation(m, o, od, st, f, who, recs)
    ended = jnp.stack([macro.end(m, w, recs[k], num[k], den[k], a) if a in learners else recs[k] for k, a in enumerate(who)])
    if ending is not None:
        ended = jnp.where(ending, ended, recs)
    b, ids = macro.base(o, od, st, f, who), encode.others(o, st, who)
    mask = jax.vmap(lambda k, a, rec: macro.final_mask(m, o, od, st, macro.observed_view(o, od, st, f, a), ids[k], b[k], a, rec))(
        jnp.arange(len(who), dtype=jnp.int32), jnp.asarray(who, jnp.int32), ended)
    return encode.floats(num, den), mask, critic, f, {**memory, **{a: ended[k] for k, a in enumerate(who) if a in learners}}


def _decided(s, d, st, f, memory, actions):
    """Each learner's macro action taken by its runner before the decision's first tick
    (macro.decide, MacroRunner.decide), on the decision's state and its facts f: the records after
    it. The learners' own slots step no action of theirs; the runner gives their world actions
    (runner_actor)."""
    m, o, od = s.runner, s.observation, d["observation"]
    who = tuple(s.learners)
    b, ids = macro.base(o, od, st, f, who), encode.others(o, st, who)

    def one(k, slot, rec, a):
        return macro.decide(m, o, od, st, macro.observed_view(o, od, st, f, slot), ids[k], b[k], slot, rec, a)
    slots = jnp.asarray(who, jnp.int32)
    recs = jax.vmap(one)(jnp.arange(len(who), dtype=jnp.int32), slots, jnp.stack([memory[slot] for slot in who]),
                         jnp.asarray(actions, jnp.int32))
    return {**memory, **{slot: recs[k] for k, slot in enumerate(s.learners)}}


def records(s):
    """The slots that keep a record of int words, each (slot, fresh): fresh(s, d, st) the record's
    words at a start st, an int32 array in the export's memory layout's order. A trained policy's slot
    keeps one (policy.RECORD, seeded from the start where it samples); a built-in bot's where it keeps
    words (its layout's first values); a macro learner's its runner's (macro.fresh, ended on the start
    where what it hands is made, _observed); a trained policy of the macro layout its own words and
    then its runner's, the runner's ended once on the start (NeuralPolicy.remember(self) makes the
    runner with the slot's memory, and runner() ends a runner it makes: the game's first decision is
    ended twice, there and at its first step). An export with none carries an empty memory, which
    adds nothing to a decision's program. Static: a slot's record is its role's."""
    out = []
    for a in s.actors:
        if a.kind in ("policy", "macro_policy"):
            def fresh(s, d, st, a=a):
                salt = d["opponents"][a.opponent]["salt"] if a.sampling else 0
                own = policy.record_fresh(a.sampling, salt, st["seed_low"], st["seed_high"], st["tick"])
                if a.kind == "policy":
                    return own
                m, slot = a.runner, a.slots[0]
                rec = jnp.concatenate([own, jnp.asarray(m.first[len(policy.RECORD):], jnp.int32)])
                o, od = s.observation, world_view(s, d, st)["observation"]
                num, den = macro.slot_observation(m, o, od, st, encode.facts(o, od, st), slot, rec)
                return macro.end(m, o.world, rec, num, den, slot)
            out.append((a.slots[0], fresh))
        elif a.kind == "bot" and a.first:
            out += [(slot, lambda s, d, st, first=a.first: jnp.asarray(first, jnp.int32)) for slot in a.slots]
        elif a.kind == "runner" and not a.of_policy:
            out += [(slot, lambda s, d, st, m=a.m: macro.fresh(m)) for slot in a.slots]
    return tuple(out)


def tick_actors(s):
    """What decides for a slot inside a decision, each an actor (actor): a trained opponent or a
    built-in bot, at its rate (policy_actor, bot_actor), and a macro runner, every tick (runner_actor).
    The decision is laid out in segments by their rates (layout): at a segment's first tick each actor
    due acts (ACTS) on the tick's Tick, its world actions joined to the tick's joint action, then the
    tick's orders with that tick's sight and the segment's ticks (tick_body); the later segments of
    one length are one scan (_later). The runners act last, after every decider: a trained policy of
    the macro layout takes its macro before its runner ticks it, on one tick (ActionRunner.step), and
    the actors carry the records from one to the next. With none, a decision steps the learners' joint
    action on its first tick and nothing new on the rest. Static, as records is."""
    return tuple(a for a in s.actors if a.kind != "runner") + tuple(a for a in s.actors if a.kind == "runner")


def _begin(s, d, st, seed_low, seed_high, memory=None, ending=None):
    """A world's carry at a start, or after a decision, and what its learners are handed there, both of
    one observing of the state (_observed). The carry: the state, the seed, who sees whom for the next
    decision's order block, what the actors read of the state on that decision's first tick (the rows
    of its observation and mask for the slots that read them, readers; its facts whole where an actor
    reads them) and nothing where none reads, every record by slot (records' fresh words at a start, else
    memory, the macro runners' ended on the state where ending says, _observed) and each trained
    opponent's fresh hidden state by slot. Every program of the doors traces it, so a compile cache
    JAX would serve wrong is refused here too, when it was set after the split
    (core.refuse_untrusted_cache)."""
    core.refuse_untrusted_cache()
    obs, mask, critic, f, memory = _observed(s, d, st, observed(s), memory, ending)
    carry = {"state": st, "seed_low": seed_low, "seed_high": seed_high,
             "sees": f.sees, "memory": {slot: fresh(s, d, st) for slot, fresh in records(s)} if memory is None else memory,
             "hidden": {slot: policy.hidden_fresh(p) for slot, p in s.opponents}}
    if "facts" in _reads(s):
        carry["facts"] = f
    if readers(s):
        row = encode.rows_of(places(observed(s), readers(s)))
        carry["read_obs"], carry["read_mask"] = obs[row], mask[row]
    return carry, _handed(s, observed(s), obs, mask, critic)


def start_entry(s, d, seed_low, seed_high):
    """Where an episode of this seed starts: (the map of the set it plays, the bank's entry). One
    map: map 0, entry floorMod(seed, the bank's size). A set: map m of the seed (maps.index_of, the
    one rule of a seed's map), and its own part of the bank's entry floorMod(floorDiv(seed, the
    set's count), its count) (MapSource.entryOf), so every map is as likely as another and every
    start of a map as another, as the game's reset takes them. start_of starts from it, and a
    replay file records its entry's placement (replay.episode)."""
    w, wd = s.world, d["world"]
    count = maps.count(w)
    if count == 1:
        return jnp.int32(0), jmath.floor_mod_long(seed_low, seed_high, w.bank)
    m = maps.index_of(w, seed_low, seed_high)
    q_low, q_high = jmath.floor_div_long(seed_low, seed_high, count)
    return m, wd["bank_offset"][m] + jmath.floor_mod_long(q_low, q_high, wd["bank_count"][m])


def won_by_first(s, carry, back):
    """Whether a decision ended the episode with the first learner's side winning: the one rule the
    libraries' adapters report a win by (Mava's won_episode, JaxMARL's infos). carry is the decision's
    own (the state before it), back what it handed back."""
    mine = carry["state"]["team"][s.learners[0]]
    return back["terminated"] & (back["winner"] > 0) & (back["winner"] == mine)


def start_of(s, d, seed_low, seed_high):
    """The start of an episode of this seed: the bank's entry (start_entry) and the seed."""
    _, entry = start_entry(s, d, seed_low, seed_high)
    return core.start(s.world, d["world"], entry, seed_low, seed_high)


def _batch(s):
    if s.count is None:
        raise Refused("the game's door steps a batch of worlds: split with a count (env.split(export, count))")


def _one(s):
    if s.count is not None:
        raise Refused("the one world's door takes a split with no count; this one was made for a batch of %d" % s.count)


def reset(s, d, seed_low, seed_high):
    """A fresh episode in each of the count's worlds from one seed (two words), world k's seed
    the seed plus k: the worlds' carry, and what their learners are handed, each [count, ...]."""
    _batch(s)
    seed_low, seed_high = jnp.asarray(seed_low, jnp.uint32), jnp.asarray(seed_high, jnp.uint32)
    low, high = jmath.add_long(seed_low, seed_high, jnp.arange(s.count, dtype=jnp.int32))
    return jax.vmap(lambda lo, hi: _reset(s, d, lo, hi))(low, high)


def decision(s, d, carry, actions):
    """One decision of every world: actions [count, learners] in their layout. The worlds' carry
    after it, and what each hands back (_decision), each [count, ...]. A world whose episode ended
    starts the next from its seed moved on by the count."""
    _batch(s)

    def one(c, a):
        low, high = jmath.add_long(c["seed_low"], c["seed_high"], s.count)
        return _decision(s, d, c, a, (low, high))
    return jax.vmap(one)(carry, actions)


def decision_unreset(s, d, carry, actions):
    """One decision of every world, an episode that ended left as it ended, for the host to reset
    the batch (reset): what each hands back is of the state its decision reached, as the game's
    vector environment leaves a finished world without auto-reset."""
    _batch(s)
    return jax.vmap(lambda c, a: _decision(s, d, c, a, None))(carry, actions)


def reset_one(s, d, seed_low, seed_high):
    """A fresh episode of one world from its two words: the carry, and what the learners are handed."""
    _one(s)
    return _reset(s, d, jnp.asarray(seed_low, jnp.uint32), jnp.asarray(seed_high, jnp.uint32))


def decision_one(s, d, carry, actions, next_low, next_high):
    """One decision of one world: actions [learners]. Where the episode ended, the next starts
    inside the decision from its two words (next_low, next_high), what the state hands the agents
    computed once, of the new start. The carry after it and what it hands back (_decision)."""
    _one(s)
    return _decision(s, d, carry, actions, (jnp.asarray(next_low, jnp.uint32), jnp.asarray(next_high, jnp.uint32)))


def decision_one_unreset(s, d, carry, actions):
    """One decision of one world, the ended episode left as it ended, for the library to reset (from
    reset_one): what it hands back is of the state the decision reached."""
    _one(s)
    return _decision(s, d, carry, actions, None)


def world_view(s, d, st):
    """The data one world reads in state st, d with its map named: the one place a world's map is
    chosen for every reader of the step and the observation (maps.py). A state holds its episode's
    seed, so it names its own map: a set gives the world's and the observation's data the index of
    that map (maps.at_seed), and a reset inside a decision reads the new episode's map from the new
    start's seed; with one map it is d itself."""
    if maps.count(s.world) == 1:
        return d
    return dict(d, world=maps.at_seed(s.world, d["world"], st["seed_low"], st["seed_high"]),
                observation=encode.at_seed(s.observation, d["observation"], st["seed_low"], st["seed_high"]))


def _reset(s, d, seed_low, seed_high):
    """A fresh episode of one world's seed (two words): the carry, and what the learners are handed."""
    return _begin(s, d, start_of(s, d, seed_low, seed_high), seed_low, seed_high)


def _handed(s, who, obs, mask, critic):
    """What the learners are handed of an observing of the observers who: their observations and masks,
    and the critic's state where the split makes it."""
    row = encode.rows_of(places(who, s.learners))
    hand = {"obs": obs[row], "mask": mask[row]}
    return dict(hand, critic=critic) if s.critic else hand


def handed(s, d, carry):
    """What a carry's state hands the learners, observed afresh: what the reset or the decision that
    gave the carry handed beside it, which the carry does not hold. A macro runner's record was ended
    on the state when it was reached, so none is ended here again (_observed's ending)."""
    who = tuple(s.learners)
    obs, mask, critic, _, _ = _observed(s, d, carry["state"], who, carry["memory"], jnp.bool_(False))
    return _handed(s, who, obs, mask, critic)


def tick_body(s, w, wd, joint):
    """A segment's ticks (layout), the scan's body over (state, memory) and the tick's index k in
    the segment: the tick's phases on the joint action at k == 0 and nothing new after. The
    segment's orders were given on its first tick before the scan (_decision); a no-op is no order,
    so the later ticks' order blocks would change nothing (World.applyOrders) and are left out, and
    the phases are one program the scan runs. The actors decide between segments, never inside one."""
    nothing = jnp.full((w.capacity,), w("Actions.NOOP"), jnp.int32)

    def body(c, k):
        state, memory = c
        return (step.phases(w, wd, state, jnp.where(k == 0, joint, nothing))[0], memory), None
    return body


def _act(s, dv, k, state, tick, given, memory, hidden, due_of):
    """A segment's first tick's actors: each due (due_of(a): True, False, or a flag of the tick)
    acts on the tick's Tick (ACTS), its world actions joined to given, its record and hidden state
    kept where it was due. (given, memory, hidden) after them."""
    noop = s.world("Actions.NOOP")
    for a in tick_actors(s):
        now = due_of(a)
        if now is False:
            continue
        m, h, acts = ACTS[a.kind](a, s, dv, state, tick, memory, hidden, k)
        if now is not True:
            m = jax.tree_util.tree_map(lambda n, c: jnp.where(now, n, c), m, memory)
            h = jax.tree_util.tree_map(lambda n, c: jnp.where(now, n, c), h, hidden)
            acts = {slot: jnp.where(now, x, noop) for slot, x in acts.items()}
        memory, hidden = m, h
        for slot, x in acts.items():
            given = given.at[slot].set(x)
    return given, memory, hidden


def _segment_ticks(s, w, wd, state, memory, given, sees, ticks):
    """A segment's orders, judged by its first tick's sight, then its ticks (tick_body), the records
    carried through them: (state, memory) after them."""
    state, _ = step.orders(w, wd, state, given, sees)
    (state, memory), _ = lax.scan(tick_body(s, w, wd, given), (state, memory), jnp.arange(ticks))
    return state, memory


def _later(s, w, wd, dv, later, state, memory, hidden):
    """The decision's later segments (layout's after the first), all of one length, as one scan over
    their first ticks: each a Tick made from the state (tick_of), the actors due, the orders and the
    segment's ticks, the body compiled once with the records and the hidden states in its carry. An
    actor is due by its rate as due says it, read here of the scanned tick k, never of the static
    one: an actor of a dividing rate due at none of the later starts is left out, due at all of them
    acts in every one, else where k is its rate's multiple (equal to due's, the decision's first tick
    a multiple of the frame skip); one of another rate where the world's tick is."""
    fs = w.scenario["frameSkip"]
    starts = [k for k, _ in later]
    ticks = later[0][1]
    noop = jnp.full((w.capacity,), w("Actions.NOOP"), jnp.int32)

    def due_of(a, k, state):
        if not divides(a.rate, fs):
            return due(s, a, k, state)
        at = due_later(s, a)
        return jmath.rem(k, a.rate) == 0 if at is None else at

    def body(c, k):
        state, memory, hidden = c
        tick = tick_of(s, dv, state)
        given, memory, hidden = _act(s, dv, k, state, tick, noop, memory, hidden, lambda a: due_of(a, k, state))
        state, memory = _segment_ticks(s, w, wd, state, memory, given, tick.sees, ticks)
        return (state, memory, hidden), None
    (state, memory, hidden), _ = lax.scan(body, (state, memory, hidden), jnp.asarray(starts, jnp.int32))
    return state, memory, hidden


def _truncated(w, wd, state, terminated):
    """Whether the episode is cut off in this state: not terminated, and its decisions reach the
    scenario's cutoff."""
    fs = w.scenario["frameSkip"]
    cutoff = wd["scenario"]["cutoffTicks"]
    return ~terminated & (cutoff > 0) & (jmath.mul(jmath.div(state["tick"], fs), fs) >= cutoff)


def _over(s, w, wd, state):
    """Whether the episode is over in this state: (terminated, truncated). Terminated where the
    round is (step.round_over); truncated where it is not and the decisions reach the cutoff
    (_truncated)."""
    terminated = step.round_over(w, wd, state)
    return terminated, _truncated(w, wd, state, terminated)


def _decision(s, d, carry, actions, following):
    """One decision of one world: actions [learners] in their layout. The carry after it, and
    what it hands back: the learners' observations, masks and rewards, the critic's state, and
    terminated, truncated, done and the winner (of the episode that ended, where one did), and the
    figures of the episode the flags speak of (ended: each learner's kills, deaths, damage dealt,
    team and type, and the decisions), taken from the reached state before any reset.
    following is the next episode's two words, from which a world whose episode ended starts
    inside the decision, or None, where it is left as it ended (a static choice)."""
    st = carry["state"]
    w, wd, o = s.world, world_view(s, d, st)["world"], s.observation
    dv = world_view(s, d, st) if s.actors else d                                 # the actors' data, on the episode's map
    joint = jnp.full((w.capacity,), w("Actions.NOOP"), jnp.int32)                # every slot's world action
    for k, slot in enumerate(s.learners if s.runner is None else ()):            # a macro learner's: its runner's
        joint = joint.at[slot].set(encode.to_world_action(o, st, slot, actions[k]))
    fs = w.scenario["frameSkip"]
    state, memory, hidden = st, carry["memory"], carry["hidden"]
    if s.runner is not None:
        memory = _decided(s, dv, st, carry["facts"], memory, actions)
    segments = layout(s)
    later = segments[1:]
    # The later segments of one length are one scan, its body compiled once (_later); of lengths
    # that differ (two dividing rates, as 2 and 3 in 6) each is laid out on its own, a static choice
    scanned = scans(s)
    for k, ticks in (segments[:1] if scanned else segments):
        # The segment's first tick: the actors due decide on what the tick hands them (the
        # decision's first, what the decision before handed), their actions joined to the tick's
        if k == 0:
            tick = first_tick(carry)
            given = joint
        else:
            tick, given = tick_of(s, dv, state), jnp.full((w.capacity,), w("Actions.NOOP"), jnp.int32)
        given, memory, hidden = _act(s, dv, k, state, tick, given, memory, hidden, lambda a: due(s, a, k, state))
        if k == 0:
            first = memory                                                       # what the trace writes of the decision
        state, memory = _segment_ticks(s, w, wd, state, memory, given, tick.sees, ticks)
    if scanned:
        state, memory, hidden = _later(s, w, wd, dv, later, state, memory, hidden)
    nxt = state
    waiting = None
    if following is None:
        # A world whose episode was already over before this decision waits unchanged, as the game
        # leaves a finished world (VecEnv steps none): its state, its records and its opponents' kept
        terminated_before, truncated_before = _over(s, w, wd, st)
        waiting = terminated_before | truncated_before
        hold = lambda old, new: jnp.where(waiting, old, new)
        nxt = jax.tree_util.tree_map(hold, st, nxt)
        memory = jax.tree_util.tree_map(hold, carry["memory"], memory)
        hidden = jax.tree_util.tree_map(hold, carry["hidden"], hidden)
        first = jax.tree_util.tree_map(hold, carry["memory"], first)
    # _over's two parts, in the order they had around the winner: the resetting doors lower as before
    terminated = step.round_over(w, wd, nxt)
    won = jnp.where(terminated, winner(s, nxt), WINNER_NONE)
    truncated = _truncated(w, wd, nxt, terminated)
    done = terminated | truncated
    rewards = reward.decision(s.reward, d["reward"], st, nxt, terminated, won)
    if waiting is not None:
        rewards = jnp.where(waiting, jnp.zeros_like(rewards), rewards)
    if following is None and s.runner is None:
        # The ended episode left for the library: what the reached state hands, the memory carried
        out, hand = _begin(s, d, nxt, carry["seed_low"], carry["seed_high"])
        out["hidden"], out["memory"] = hidden, memory
    elif following is None:
        # The same, the runners' records ended on the reached state, a waiting world's kept
        out, hand = _begin(s, d, nxt, carry["seed_low"], carry["seed_high"], memory, ~waiting)
        out["hidden"] = hidden
    else:
        # The reset inside the decision that ended the episode, from the next episode's words
        low, high = following
        low, high = jnp.where(done, low, carry["seed_low"]), jnp.where(done, high, carry["seed_high"])
        after = jax.tree_util.tree_map(lambda a, b: jnp.where(done, a, b), start_of(s, d, low, high), nxt)
        if s.runner is None:
            out, hand = _begin(s, d, after, low, high)                           # the records and hidden states fresh
            out["hidden"] = jax.tree_util.tree_map(lambda f, c: jnp.where(done, f, c), out["hidden"], hidden)
            out["memory"] = jax.tree_util.tree_map(lambda f, c: jnp.where(done, f, c), out["memory"], memory)
        else:
            # The runners' records fresh where the episode ended, carried where not, then the learners'
            # ended on the state handed (_observed); a trained opponent's hidden state fresh where it ended
            fresh = {slot: f(s, d, after) for slot, f in records(s)}
            out, hand = _begin(s, d, after, low, high, jax.tree_util.tree_map(lambda f, c: jnp.where(done, f, c), fresh, memory))
            out["hidden"] = jax.tree_util.tree_map(lambda f, c: jnp.where(done, f, c), out["hidden"], hidden)
    learners = jnp.asarray(s.learners, jnp.int32)
    # Each trained opponent's choice as its record holds it after the decision's first tick, as the
    # trace writes a decision's
    chose = jnp.stack([first[slot][policy.LAST] for slot, _ in s.opponents]) if s.opponents else jnp.zeros((0,), jnp.int32)
    ended = {"kills": nxt["kills"][learners], "deaths": nxt["deaths"][learners], "damage": nxt["dmgDealtTotal"][learners],
             "team": nxt["team"][learners], "type": nxt["type"][learners], "decisions": jmath.div(nxt["tick"], fs)}
    back = dict(hand, reward=rewards[learners], terminated=terminated, truncated=truncated, done=done,
                winner=won, opponents=chose, ended=ended)
    return out, back
