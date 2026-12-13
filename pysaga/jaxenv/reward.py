"""R(s, a, s'): each agent's reward for one decision, from the state before it and the state after.

Every named reward is a set of weights (dense, sparse, zero and ladder alike), so one formula
serves them all: each weight times the change in what it measures, made a 32-bit float, summed in
the game's own order, one rounding at a time. Nothing is summed by a reduction, whose order is
the compiler's; each sum is written out term by term, so the result is the game's to the bit.
Then the win, at the decision that ended the episode, and the zero-sum option, in floats in the
game's order.

The reward is no part of the dynamics: nothing in a step reads it.
"""
import jax.numpy as jnp
import numpy as np

from . import gates, jmath
from .core import Refused, Static

#: Every term a weight may name, in the order the game adds them.
TERMS = ("damage_dealt", "damage_taken", "kill", "death", "experience", "level_up", "ability_learned",
         "score", "time")

#: Terms added after the sum only where weighted, so a reward without them is the same to the bit.
LATE_TERMS = ("npc_kill", "capture")

#: The win's weight, priced at the decision that ends the episode.
WIN = "win"

#: The zero-sum options.
ZERO_SUM = ("none", "opponents", "all", "team")


def split(export):
    """The reward's (static, data): its weights rounded to 32-bit floats as the game's are.

    static: which late terms are weighted and whether the win is (a term not weighted is not
    added, so its code does not run: a sum with +0 added is not always the sum), the zero-sum
    option, the agents, the standard frame skip, the overrun's winner. data: every weight by its
    term, the same set in every export, so rewards of one structure share a program.
    """
    spec = export.scenario.get("reward")
    if not isinstance(spec, dict) or "weights" not in spec:
        raise Refused("%s: the reward is %r; this package takes a reward given as weights" % (export.path, spec))
    unknown = sorted(set(spec["weights"]) - set(TERMS) - set(LATE_TERMS) - {WIN})
    if unknown:
        raise Refused("%s: the reward weights %s, which no term of the game's is" % (export.path, ", ".join(unknown)))
    # Double.floatValue: the nearest float, ties to even, which NumPy's conversion is
    weights = {k: np.float32(spec["weights"].get(k, 0.0)) for k in TERMS + LATE_TERMS + (WIN,)}
    zero = export.scenario.get("zeroSum", "none")
    if zero not in ZERO_SUM:
        raise Refused("%s: zero-sum %r is none of %s" % (export.path, zero, ", ".join(ZERO_SUM)))
    static = Static(late=[t for t in LATE_TERMS if weights[t] != 0], win=bool(weights[WIN] != 0), zero_sum=zero,
                    agents=int(export.scenario["agents"]), frame_skip=int(export.constant("Scenario", "FRAME_SKIP")),
                    lost=int(export.constant("SagaEnv", "WINNER_LOST")))
    return static, {"weights": {k: jnp.float32(v) for k, v in weights.items()}}


def _change(prev, nxt, name):
    return jmath.sub(nxt[name], prev[name])


def per_decision(reward, prev, nxt):
    """The game time between the two states in decisions of the standard frame skip: 1 at four ticks."""
    return jmath.fdiv(jmath.sub(nxt["tick"], prev["tick"]), reward.frame_skip)


def learned(state):
    """Each character's abilities learned: the sum of its rows' depths, a whole number."""
    depth = state["rowDepth"]
    total = depth[:, 0]
    for r in range(1, depth.shape[1]):
        total = total + depth[:, r]
    return total


def terms(reward, prev, nxt):
    """Each term's change for every agent, in the game's order: {term: int array [agents]}."""
    n = reward.agents
    team_prev, team_next = prev["team"][:n], nxt["team"][:n]
    return {
        "damage_dealt": _change(prev, nxt, "dmgDealtTotal")[:n],
        "damage_taken": _change(prev, nxt, "dmgTakenTotal")[:n],
        "kill": _change(prev, nxt, "kills")[:n],
        "death": _change(prev, nxt, "deaths")[:n],
        "experience": _change(prev, nxt, "experience")[:n],
        "level_up": _change(prev, nxt, "level")[:n],
        "ability_learned": jmath.sub(learned(nxt), learned(prev))[:n],
        "score": jmath.sub(nxt["teamScore"][team_next], prev["teamScore"][team_prev]),
        "npc_kill": _change(prev, nxt, "npcKills")[:n],
        "capture": _change(prev, nxt, "flagCaptures")[:n],
    }


def rewards(reward, data, prev, nxt):
    """Each agent's reward for the decision, before the win and zero-sum: float32 [agents].

    weight times change, each change made a float as the game converts an int, added left to
    right; the time term's change is per_decision. The late terms only where their weight is not 0.
    Each product is jmath.fmul's, rounded once as Java rounds it, never fused with the sum.
    """
    changes = terms(reward, prev, nxt)
    w = data["weights"]
    zero = jmath.float_zero(nxt["tick"])
    out = None
    for term in TERMS:
        value = per_decision(reward, prev, nxt) if term == "time" else changes[term]
        part = jmath.fmul(w[term], value, zero)
        out = part if out is None else out + part
    for term in reward.late:
        out = out + jmath.fmul(w[term], changes[term], zero)
    return out


def terminal(reward, data, out, winner, state):
    """The win added at the decision that ended the episode: its side the weight, the others its negative.

    Every agent loses it where the team was overrun; nothing for a draw or a time limit with no winner.
    """
    if not reward.win:
        return out
    win = data["weights"][WIN]
    team = state["team"][:reward.agents]
    signed = jnp.where(team == winner, win, -win)
    out = jnp.where(winner > 0, out + signed, out)
    return jnp.where(winner == reward.lost, out - win, out)


def zero_sum(reward, out, state):
    """The zero-sum option applied by side, in floats, in the game's order (sides as gates.sides finds them)."""
    if reward.zero_sum == "none":
        return out
    n = reward.agents
    if reward.zero_sum == "all":
        total = out[0]
        for i in range(1, n):
            total = total + out[i]
        return out - jmath.fdiv(total, n)
    side, count = gates.sides(state, n)
    totals, sizes = [], []
    for s in range(n):
        mine = side == s
        t = jnp.float32(0)
        for i in range(n):
            t = jnp.where(mine[i], t + out[i], t)
        totals.append(t)
        sizes.append(mine.astype(jnp.int32).sum())
    totals, sizes = jnp.stack(totals), jnp.stack(sizes)
    others = jmath.sub(count, 1)
    mean = jmath.fdiv(totals, jnp.maximum(sizes, 1))
    if reward.zero_sum == "opponents":
        means = jnp.float32(0)
        for s in range(n):
            means = jnp.where(s < count, means + mean[s], means)
        return out - jmath.fdiv(means - mean[side], others)
    whole = jnp.float32(0)
    for s in range(n):
        whole = jnp.where(s < count, whole + totals[s], whole)
    return totals[side] - jmath.fdiv(whole - totals[side], others)


def decision(reward, data, prev, nxt, terminated, winner):
    """The reward each agent is handed for one decision: the terms, the win where it ended, then
    zero-sum. reward and data the export's (split)."""
    out = rewards(reward, data, prev, nxt)
    out = jnp.where(terminated, terminal(reward, data, out, winner, nxt), out)
    return zero_sum(reward, out, nxt)
