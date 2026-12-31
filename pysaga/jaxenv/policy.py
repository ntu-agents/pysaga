"""A trained policy's forward pass and its choice, greedy or sampled: the opposing side a learner plays against.

The network is the one a policy file holds and the game reads: the observation (standardised
where the file says so), the last action as a one-hot where it was trained with it, the agent's
own one-hot; a layer with a ReLU; a GRU cell or a second layer with a ReLU; the logits. A greedy
choice is the best available action, the first of equals, the no-op where none is available; a
sampling one draws from the available actions' softmax by the game's generator, its words in the
policy's record (RECORD).

The game accumulates each sum in double precision; this pass computes in 32-bit floats with the
matrix products at their highest precision. The two differ in the last places of a logit, held
within a stated measure, and a choice differs only where two logits are that close.

A policy's memory after a decision depends on its inputs alone, never on which door of the
environment computed it: the gates' products, which a compiler may fuse with their sums otherwise
in every program, are each rounded once (jmath.fmul).
"""
import jax.numpy as jnp
import numpy as np
from jax import lax

from . import jmath
from .core import Refused, Static

#: The tensors of each kind of network, by the names the game gives them.
TENSORS = {True: ("fc1.weight", "fc1.bias", "rnn.weight_ih", "rnn.weight_hh", "rnn.bias_ih", "rnn.bias_hh",
                  "fc2.weight", "fc2.bias"),
           False: ("fc1.weight", "fc1.bias", "rnn.weight", "rnn.bias", "fc2.weight", "fc2.bias")}

HIGHEST = lax.Precision.HIGHEST


def split(export, key):
    """A policy's (static, data), the policy the export carries by its sha256.

    static: whether it is a GRU, its sizes, whether it reads its last action, whether it is
    standardised and clipped; never which policy, so policies of one shape share a program. data: its tensors by name, its agent one-hot, and where standardised
    its mean, spread and clip.
    """
    if key not in export.policies:
        raise Refused("%s carries no policy %s" % (export.path, key))
    facts, arrays = export.policies[key]
    gru = bool(facts["gru"])
    if tuple(facts["tensors"]) != TENSORS[gru]:
        raise Refused("%s: policy %s holds %s, not a %s's tensors" % (
            export.path, key, facts["tensors"], "GRU" if gru else "layer"))
    normalised = bool(facts["normalised"])
    clip = facts["inputClip"] if normalised else None
    static = Static(gru=gru, obs=int(facts["obs"]), actions=int(facts["actions"]),
                    hidden=int(facts["hidden"]), last_action=bool(facts["lastAction"]),
                    normalised=normalised, clipped=clip is not None)
    data = {n: jnp.asarray(arrays[n], jnp.float32) for n in TENSORS[gru]}
    data["one_hot"] = jnp.asarray(np.asarray(facts["agentOneHot"], np.float32))
    if normalised:
        data["mean"] = jnp.asarray(arrays["input_mean"], jnp.float32)
        data["std"] = jnp.asarray(arrays["input_std"], jnp.float32)
        if clip is not None:
            data["clip"] = jnp.float32(clip)
    return static, data


def _dot(w, x):
    return jnp.dot(w, x, precision=HIGHEST)


def _sigmoid(s):
    return jmath.fdiv(1, 1 + jnp.exp(-s))


def forward(p, t, obs, last, hidden, tick):
    """The logits for one observation (floats) and the hidden state after it.

    p and t the policy's static part and data (split); obs [obs] float32, last the index of the
    policy's previous choice (-1 before any), hidden [hidden], tick the state's, whose float zero
    keeps the gates' products rounded (jmath.fmul).
    """
    x = obs
    if p.normalised:
        x = jmath.fdiv(obs - t["mean"], t["std"])
        if p.clipped:
            x = jnp.clip(x, -t["clip"], t["clip"])
    parts = [x]
    if p.last_action:
        parts.append((jnp.arange(p.actions) == last).astype(jnp.float32))
    parts.append(t["one_hot"])
    x = jnp.concatenate(parts)
    z = jnp.maximum(_dot(t["fc1.weight"], x) + t["fc1.bias"], 0)
    if p.gru:
        h = hidden
        n = p.hidden
        gi = _dot(t["rnn.weight_ih"], z) + t["rnn.bias_ih"]
        gh = _dot(t["rnn.weight_hh"], h) + t["rnn.bias_hh"]
        r = _sigmoid(gi[:n] + gh[:n])
        u = _sigmoid(gi[n:2 * n] + gh[n:2 * n])
        zero = jmath.float_zero(tick)
        c = jnp.tanh(gi[2 * n:] + jmath.fmul(r, gh[2 * n:], zero))
        h = jmath.fmul(1 - u, c, zero) + jmath.fmul(u, h, zero)
    else:
        h = jnp.maximum(_dot(t["rnn.weight"], z) + t["rnn.bias"], 0)
    logits = _dot(t["fc2.weight"], h) + t["fc2.bias"]
    return logits, h


def choose(logits, mask):
    """The best available action, the first of equals; the no-op (0) where none is available: the
    game's Actions.NOOP, which core.Export holds to 0 where the export carries a trained policy."""
    return jnp.argmax(jnp.where(mask != 0, logits, -jnp.inf)).astype(jnp.int32)


def running(logits, mask):
    """The best available action (choose) and the running sums a draw is judged against: each
    available action's exp(logit - the best's), summed in the actions' order, [actions] (an
    unavailable action adds nothing). The last is the total."""
    best = choose(logits, mask)
    weight = jnp.where(mask != 0, jnp.exp(logits - logits[best]), jnp.float32(0))
    return best, jnp.cumsum(weight)


def sample(logits, mask, u):
    """A draw from the softmax over the available actions, as NeuralPolicy.act samples: u (in [0, 1))
    times the total, the first available action whose running sum passes it; the best where none
    does (only by rounding at the total)."""
    best, sums = running(logits, mask)
    passed = (mask != 0) & (u * sums[-1] < sums)
    return jnp.where(passed.any(), jnp.argmax(passed), best).astype(jnp.int32)


def in_file_layout(obs, project):
    """The observation in its policy's file's layout (a lenient bind, NeuralPolicy.inFileLayout): the
    file's field i is this observation's project[i], fed 0 where it is -1. project is None where the
    layouts agree, and the observation is the file's as it is."""
    if project is None:
        return obs
    return jnp.where(project < 0, jnp.float32(0), obs[jnp.maximum(project, 0)])


#: The largest 32-bit float below 1: a draw rounded up to 1 is taken as it, as Java's double is below 1.
BELOW_ONE = 1.0 - 2.0 ** -24


def draw(low, high):
    """Random.nextDouble from the generator's state (low, high): (the value in [0, 1) as a 32-bit
    float, and the state after it as two ints). Java's double is (next(26) * 2^27 + next(27)) * 2^-53
    (jmath.random_parts); here each part is scaled exactly and their sum rounded to a float, below 1:
    within a unit of the last place of Java's double rounded once, which a sampled draw is judged by
    (decision_test's near draws)."""
    a, b, low, high = jmath.random_parts(low, high)
    value = a.astype(jnp.float32) * jnp.float32(2.0 ** -26) + b.astype(jnp.float32) * jnp.float32(2.0 ** -53)
    return jnp.minimum(value, jnp.float32(BELOW_ONE)), low, high


def hidden_fresh(p):
    """A policy's hidden state at an episode's start: zeros."""
    return jnp.zeros((p.hidden,), jnp.float32)


#: A trained policy's record (NeuralPolicy's memory): its words' names, in the record's order, as the
#: export's memory layout names them. An export whose layout names others is refused by name.
RECORD = ("policy.last", "policy.draws.low", "policy.draws.high")

#: Each word's place in the record, by its name.
LAST, LOW, HIGH = (RECORD.index(n) for n in RECORD)


def record_fresh(sampling, salt, seed_low, seed_high, tick):
    """A policy's record at an episode's start: no last action, and the generator's state. A sampling
    policy is seeded at its bind, at the start, from the world's seed, the tick and its file's salt,
    ((seed * 31 + tick) * 31 + salt), scrambled as Random's constructor scrambles a seed
    (NeuralPolicy.seed); a greedy one's two words stay 0. [3] int32, RECORD's order."""
    words = jnp.zeros((len(RECORD),), jnp.int32).at[LAST].set(-1)
    if not sampling:
        return words
    low, high = jmath.mul_long(seed_low, seed_high, 31)
    low, high = jmath.add_long(low, high, tick)
    low, high = jmath.mul_long(low, high, 31)
    low, high = jmath.add_long(low, high, salt)
    low, high = jmath.random_seeded(low, high)
    return words.at[LOW].set(low).at[HIGH].set(high)


def decide(p, t, sampling, obs, mask, words, hidden, tick):
    """One decision of a trained policy: (its choice, its record after it, its hidden state after it).
    obs is in its file's layout, mask its own (its progression's), words its record (RECORD), hidden
    its hidden state, tick the state's (forward). A sampling policy draws one double from its
    generator, its two words moving on by its two steps; a greedy one takes the best."""
    logits, hidden = forward(p, t, obs, words[LAST], hidden, tick)
    if sampling:
        u, low, high = draw(words[LOW], words[HIGH])
        choice = sample(logits, mask, u)
        return choice, words.at[LAST].set(choice).at[LOW].set(low).at[HIGH].set(high), hidden
    choice = choose(logits, mask)
    return choice, words.at[LAST].set(choice), hidden
