"""The game's integer arithmetic on 32-bit arrays, as named operations.

The game computes in 32-bit integers the way Java does, and these operations give exactly its
results, element by element, on any machine JAX runs on:

- a division cuts toward zero and a remainder takes the dividend's sign (`div`, `rem`), with
  the floor's division and modulus beside them (`floor_div`, `floor_mod`);
- a shift takes its count modulo 32 (`shl`, `sra`, `srl`), a value narrowed to 16 or 8 bits
  keeps its low bits with their sign (`to_short`, `to_byte`);
- a sum, difference, product or negation past the int's ends wraps around (`add`, `sub`,
  `mul`, `neg`, `absolute`);
- the game's own: a share rounded half up (`rnd`, `share`), a product divided (`mul_div`), the
  integer square roots (`isqrt`, `rsqrt`, `csqrt`) and the distances (`dist2`, `distance`,
  `within`).

Where an XLA program leaves a result to the machine, the operation chooses it: the quotient
of the int's smallest value by -1, a shift by 32 or more, a conversion out of range and a
signed sum that overflows (StableHLO's specification calls each implementation-defined). A
wrap is computed in unsigned words, whose sums and products are taken modulo 2^32, and a
narrowing by two shifts. A divisor of zero, which the game never divides by, gives 0 here,
so that a lane a mask discards computes safely.

The source check of this package refuses a bare //, %, /, >> or << outside this module: each
has a meaning in Python or JAX that is not the game's on some value.
"""
import jax.numpy as jnp
from jax import lax
import numpy as np

I32 = jnp.int32
U32 = jnp.uint32

#: The largest whole root of an int, isqrt(2^31 - 1): a square of a larger one passes 2^31.
ROOT_MOST = 46340

#: The largest divisor floor_mod_long and floor_div_long take: their partial products and dividends
#: stay below 2^32 for n up to 2^16. A divisor known when a program is made is checked by
#: _long_divisor; one that is data (a set's part of the bank) is bounded where the export is read
#: (core.Export refuses a bank larger).
LONG_DIVISOR_MOST = 2 ** 16

#: What a fraction of a table is counted in: a share of 150 is 1.5.
HUNDRED = 100

#: A square root walks the int's bit pairs from the top, 2^30 down to 2^0.
_ROOT_PAIRS = 16


def _int(a):
    return jnp.asarray(a, I32)


def _unsigned(a):
    return lax.bitcast_convert_type(_int(a), U32)


def _signed(u):
    return lax.bitcast_convert_type(u, I32)


def _count(n):
    """A shift's count as the game takes it: its low five bits."""
    return jnp.bitwise_and(_int(n), 31)


# ---- Wrapping arithmetic ----

def add(a, b):
    """a + b, wrapped around at the int's ends."""
    return _signed(_unsigned(a) + _unsigned(b))


def sub(a, b):
    """a - b, wrapped around at the int's ends."""
    return _signed(_unsigned(a) - _unsigned(b))


def mul(a, b):
    """a * b, its low 32 bits: the same in signed and in unsigned words."""
    return _signed(_unsigned(a) * _unsigned(b))


def neg(a):
    """-a; the int's smallest value is its own negation."""
    return _signed(jnp.zeros((), U32) - _unsigned(a))


def absolute(a):
    """|a|; the int's smallest value stays as it is."""
    a = _int(a)
    return jnp.where(a < 0, neg(a), a)


# ---- Division ----

def _divisor(b):
    """A divisor the machine divides by safely: 1 where the game's result is chosen apart."""
    return jnp.where((b == 0) | (b == -1), 1, b)


def div(a, b):
    """a / b cut toward zero. By -1 it is the negation, which wraps the int's smallest value."""
    a, b = _int(a), _int(b)
    q = lax.div(a, _divisor(b))
    return jnp.where(b == -1, neg(a), jnp.where(b == 0, 0, q))


def rem(a, b):
    """The remainder of a / b, with the dividend's sign: a - div(a, b) * b."""
    a, b = _int(a), _int(b)
    r = lax.rem(a, _divisor(b))
    return jnp.where((b == -1) | (b == 0), 0, r)


def floor_div(a, b):
    """a / b rounded toward negative infinity."""
    a, b = _int(a), _int(b)
    r = rem(a, b)
    q = div(a, b)
    return jnp.where((r != 0) & (jnp.bitwise_xor(r, b) < 0), q - 1, q)


def ceil_div(a, b):
    """a / b rounded toward positive infinity."""
    a, b = _int(a), _int(b)
    q = div(a, b)
    return jnp.where((rem(a, b) != 0) & (jnp.bitwise_xor(a, b) >= 0), q + 1, q)


def floor_mod(a, b):
    """a - floor_div(a, b) * b, with the divisor's sign."""
    a, b = _int(a), _int(b)
    r = rem(a, b)
    return r + jnp.where((r != 0) & (jnp.bitwise_xor(r, b) < 0), b, 0)


def remainder_unsigned(a, b):
    """The remainder of a by b, both read as unsigned words."""
    b = _int(b)
    r = lax.rem(_unsigned(a), _unsigned(jnp.where(b == 0, 1, b)))
    return jnp.where(b == 0, 0, _signed(r))


# ---- A long held as two words ----
#
# A 64-bit number (an episode's seed) is two unsigned words, low and high, its bits as Java's long
# holds them: the sign is the high word's top bit.

def add_long(low, high, b):
    """long + int: the int b sign-extended, the sum wrapped to 64 bits, as two words."""
    low, high = jnp.asarray(low, U32), jnp.asarray(high, U32)
    b = _int(b)
    sum_low = low + _unsigned(b)
    carry = (sum_low < low).astype(U32)
    extend = jnp.where(b < 0, jnp.asarray(0xFFFFFFFF, U32), jnp.asarray(0, U32))
    return sum_low, high + extend + carry


def _long_divisor(n):
    """n as floor_mod_long and floor_div_long take it: a divisor known now (a Python or numpy int)
    refused outside 1 to LONG_DIVISOR_MOST, where their products would pass 2^32; one that is data
    passed on, its bound held where it is read."""
    if isinstance(n, (int, np.integer)) and not 1 <= n <= LONG_DIVISOR_MOST:
        raise ValueError("a long's divisor of %d, outside 1 to %d" % (n, LONG_DIVISOR_MOST))
    return n


def floor_mod_long(low, high, n):
    """Math.floorMod(long, int) for 1 <= n <= LONG_DIVISOR_MOST: the remainder with the divisor's sign, in [0, n).

    The long's words, read unsigned, give U = high * 2^32 + low; each product below stays under
    2^32 for such n. A negative long is U - 2^64, so 2^64 mod n is taken off where the sign is set.
    """
    low, high = jnp.asarray(low, U32), jnp.asarray(high, U32)
    m = _unsigned(jnp.maximum(_int(_long_divisor(n)), 1))
    r32 = lax.rem(jnp.asarray(0, U32) - m, m)                                    # 2^32 mod n
    u = lax.rem(lax.rem(high, m) * r32 + lax.rem(low, m), m)
    r64 = lax.rem(r32 * r32, m)                                                  # 2^64 mod n
    negative = high >= jnp.asarray(0x80000000, U32)
    return _signed(jnp.where(negative, lax.rem(u + m - r64, m), u))


def floor_div_long(low, high, n):
    """Math.floorDiv(long, int) for 1 <= n <= LONG_DIVISOR_MOST, the quotient as two words.

    A non-negative long is divided as an unsigned one, digit by digit of 16 bits, each partial
    remainder below n so each step's dividend stays under 2^32. A negative long S gives
    -1 - floor((-1 - S) / n), and -1 - S is S's bits inverted, non-negative, so no value overflows:
    the quotient of the inverted bits, inverted.
    """
    low, high = jnp.asarray(low, U32), jnp.asarray(high, U32)
    m = _unsigned(jnp.maximum(_int(_long_divisor(n)), 1))
    negative = high >= jnp.asarray(0x80000000, U32)
    flip = jnp.where(negative, jnp.asarray(0xFFFFFFFF, U32), jnp.asarray(0, U32))
    low, high = low ^ flip, high ^ flip
    mask = jnp.asarray(0xFFFF, U32)
    r = jnp.asarray(0, U32)
    digits = []
    for word, shift in ((high, 16), (high, 0), (low, 16), (low, 0)):
        cur = lax.shift_left(r, jnp.asarray(16, U32)) | (lax.shift_right_logical(word, jnp.asarray(shift, U32)) & mask)
        digits.append(lax.div(cur, m))
        r = lax.rem(cur, m)
    q_high = lax.shift_left(digits[0], jnp.asarray(16, U32)) | digits[1]
    q_low = lax.shift_left(digits[2], jnp.asarray(16, U32)) | digits[3]
    return q_low ^ flip, q_high ^ flip


def _wide(a, b):
    """The full 64-bit product of two unsigned words, as (low, high): four products of 16-bit halves,
    each under 2^32, their middle sums carried."""
    low16, sixteen = jnp.asarray(0xFFFF, U32), jnp.asarray(16, U32)
    a0, a1 = a & low16, lax.shift_right_logical(a, sixteen)
    b0, b1 = b & low16, lax.shift_right_logical(b, sixteen)
    lo, mid_a, mid_b, hi = a0 * b0, a1 * b0, a0 * b1, a1 * b1
    cross = lax.shift_right_logical(lo, sixteen) + (mid_a & low16) + (mid_b & low16)    # under 3 * 2^16
    low = (lo & low16) | lax.shift_left(cross, sixteen)
    high = (hi + lax.shift_right_logical(mid_a, sixteen) + lax.shift_right_logical(mid_b, sixteen)
            + lax.shift_right_logical(cross, sixteen))
    return low, high


def mul_long(low, high, b):
    """long * int: the int b sign-extended, the product wrapped to 64 bits, as two words."""
    low, high = jnp.asarray(low, U32), jnp.asarray(high, U32)
    b = _int(b)
    b_low = _unsigned(b)
    b_high = jnp.where(b < 0, jnp.asarray(0xFFFFFFFF, U32), jnp.asarray(0, U32))
    p_low, p_high = _wide(low, b_low)
    return p_low, p_high + low * b_high + high * b_low


# ---- java.util.Random's generator ----
#
# The 48-bit linear congruential generator java.util.Random's documentation specifies, its state two
# ints as a trained policy's record holds them (NeuralPolicy.Draws): the low 32 bits, and the high 16
# as an int from 0 to 65535. Each step is exact in unsigned words, and so are the double's two whole
# parts (random_parts); the double as a float is the policy's (policy.draw).

#: The generator's multiplier 0x5DEECE66D as (its high word, its low word), its addend, and the bits
#: its state's high word keeps.
RANDOM_MULTIPLIER = (0x5, 0xDEECE66D)
RANDOM_ADDEND = 0xB
RANDOM_HIGH_MASK = 0xFFFF


def random_seeded(low, high):
    """The generator's state from a long seed (two words), as Random's constructor scrambles it,
    (seed ^ multiplier) & (2^48 - 1): two ints (low, high)."""
    low, high = jnp.asarray(low, U32), jnp.asarray(high, U32)
    m_high, m_low = RANDOM_MULTIPLIER
    return (_signed(low ^ jnp.asarray(m_low, U32)),
            _signed((high ^ jnp.asarray(m_high, U32)) & jnp.asarray(RANDOM_HIGH_MASK, U32)))


def random_next(low, high):
    """The state after one step, (state * multiplier + addend) mod 2^48: two ints (low, high)."""
    low, high = _unsigned(low), _unsigned(high)
    m_high, m_low = RANDOM_MULTIPLIER
    p_low, p_high = _wide(low, jnp.asarray(m_low, U32))
    p_high = p_high + low * jnp.asarray(m_high, U32) + high * jnp.asarray(m_low, U32)
    s_low = p_low + jnp.asarray(RANDOM_ADDEND, U32)
    s_high = p_high + (s_low < p_low).astype(U32)
    return _signed(s_low), _signed(s_high & jnp.asarray(RANDOM_HIGH_MASK, U32))


def _random_bits(low, high, bits):
    """next(bits)'s value from the state it stepped to: the state's top `bits` of 48 (bits > 16)."""
    return _signed(lax.shift_left(_unsigned(high), jnp.asarray(bits - 16, U32))
                   | lax.shift_right_logical(_unsigned(low), jnp.asarray(48 - bits, U32)))


def random_parts(low, high):
    """Random.nextDouble's two whole parts from the state (low, high): (next(26), next(27), the state
    after its two steps as two ints). The double is (next(26) * 2^27 + next(27)) * 2^-53."""
    low, high = random_next(low, high)
    a = _random_bits(low, high, 26)
    low, high = random_next(low, high)
    return a, _random_bits(low, high, 27), low, high


# ---- Shifts and narrowing ----

def shl(a, n):
    """a << n, the count taken modulo 32."""
    return _signed(lax.shift_left(_unsigned(a), _unsigned(_count(n))))


def sra(a, n):
    """a >> n, filling with the sign, the count taken modulo 32."""
    return lax.shift_right_arithmetic(_int(a), _count(n))


def srl(a, n):
    """a >>> n, filling with zeros, the count taken modulo 32."""
    return _signed(lax.shift_right_logical(_unsigned(a), _unsigned(_count(n))))


def rotl_words(u, n):
    """An unsigned word rotated left by n bits, the count taken modulo 32."""
    k = _unsigned(_count(n))
    back = jnp.bitwise_and(jnp.asarray(32, U32) - k, jnp.asarray(31, U32))
    return jnp.bitwise_or(lax.shift_left(u, k), lax.shift_right_logical(u, back))


def rotate_left(a, n):
    """The int's bits rotated left by n, the count taken modulo 32."""
    return _signed(rotl_words(_unsigned(a), n))


#: The largest value a short holds (Short.MAX_VALUE), at which the game holds a value before it
#: writes it to a 16-bit field (a stroll's wait, a hit's damage).
SHORT_MOST = 2 ** 15 - 1


def to_short(a):
    """The low 16 bits of a, with their sign, as a write to a 16-bit field keeps them."""
    return sra(shl(a, 16), 16)


def to_byte(a):
    """The low 8 bits of a, with their sign, as a write to an 8-bit field keeps them."""
    return sra(shl(a, 24), 24)


# ---- The float operations: Java's, one rounding each ----

def float_zero(witness):
    """-0.0, made of a whole number that is never negative and whose sign the compiler cannot see.

    The witness is a value of the state (the tick), so the zero is computed at run time and the
    compiler cannot drop an addition of it, as it drops x + (-0.0) when it knows the -0.0.
    """
    return jnp.float32(-0.0) * jnp.asarray(witness).astype(jnp.float32)


def fmul(a, b, zero):
    """a * b rounded once to a 32-bit float, as Java rounds a product, whatever is added to it after.

    XLA's CPU fuses a product with the sum it feeds into one multiply-add, rounded once where
    Java rounds twice: measured, 38% of the reward's sums differed. Adding the run-time -0.0
    (float_zero) changes no product, -0.0 included, and makes it rounded: either the compiler
    fuses the product with this addition, which is round(a * b + -0.0), the product rounded,
    or it does not and the product is rounded on its own. The sum it then feeds is of rounded
    values. a and b are made 32-bit floats first, as Java converts a whole number. A caller with
    no state at hand takes its zero from its caller; a literal -0.0 would be dropped.
    """
    return jnp.asarray(a).astype(jnp.float32) * jnp.asarray(b).astype(jnp.float32) + zero


def fdiv(a, b):
    """a / b as Java divides two floats, each a whole number or a float made a 32-bit float first.

    The conversion rounds to the nearest float, ties to even, and the quotient is IEEE's, rounded
    the same way: one rounding each, as Java's (float) a / (float) b. A device may divide
    approximately (a GPU's float division is within a unit or two of the last place), so the
    device's quotient is corrected to the correctly rounded one (correct_quotient), with no
    setting asked of anyone. The observation's one division and the reward's are this; nothing
    else in the package divides in floats.
    """
    a, b = jnp.asarray(a).astype(jnp.float32), jnp.asarray(b).astype(jnp.float32)
    return correct_quotient(a, b, a / b)


#: The steps correct_quotient takes, each moving the quotient a unit. NVIDIA's PTX ISA (9.5, section
#: 9.7.3.8) states for the GPU's float division, div.full.f32: "The maximum ulp error is 2 across the
#: full range of inputs." The GPU on NTU showed it: the raw quotient a unit off on most of the rows
#: that differed, two on a few (fdiv 4 of 1,044, fdiv_hard 15 of 2,040), never more. Three steps keep
#: a unit of margin; the tests hand the correction quotients two units off on every device.
QUOTIENT_STEPS = 3


def correct_quotient(a, b, q):
    """The correctly rounded quotient a / b of two 32-bit floats, from q, a quotient within a few
    units of the last place of it, with no product of floats (no fusion can touch it).

    For normal floats, with m the 24-bit significands and E the biased exponents, a / b lies
    D / mb units of q's last place from q, where D = ma * 2^k - mq * mb and k = Ea - Eq - Eb + 150.
    Within a few units D is below 2^27, so it is computed exactly in 32-bit words that wrap (the
    true D and its value modulo 2^32 agree). q is the nearest float where 2|D| <= mb, else it moves
    a unit toward a / b; below a power of two, where the float under q is half as far, the test
    is 4|D| <= mb. A quotient of two floats is never halfway between two floats, so there is no
    tie. A zero, a subnormal, an infinity or a NaN, among the operands or the quotient, is left
    as the device gives it: the observation divides whole numbers, whose quotients are normal.
    """
    a, b, q = (jnp.asarray(x).astype(jnp.float32) for x in (a, b, q))
    bits_a = lax.bitcast_convert_type(jnp.abs(a), I32)
    bits_b = lax.bitcast_convert_type(jnp.abs(b), I32)
    bits = lax.bitcast_convert_type(jnp.abs(q), I32)
    ea, eb = srl(bits_a, 23), srl(bits_b, 23)
    ma, mb = (bits_a & 0x7FFFFF) | 0x800000, (bits_b & 0x7FFFFF) | 0x800000
    for _ in range(QUOTIENT_STEPS):
        eq = srl(bits, 23)
        mq = (bits & 0x7FFFFF) | 0x800000
        k = ea - eq - eb + 150
        normal = (ea > 0) & (ea < 255) & (eb > 0) & (eb < 255) & (eq > 0) & (eq < 255) & (k >= 0) & (k < 31)
        d = sub(shl(ma, k), mul(mq, mb))
        up = normal & (d > 0) & (shl(d, 1) > mb)
        under = jnp.where(mq == 0x800000, shl(neg(d), 2), shl(neg(d), 1))
        down = normal & (d < 0) & (under > mb)
        bits = bits + up.astype(I32) - down.astype(I32)
    out = lax.bitcast_convert_type(bits, jnp.float32)
    return jnp.where(jnp.signbit(q), -out, out)


# ---- The game's own operations ----

def rnd(n, d):
    """n / d rounded half up, toward positive infinity; d > 0.

    With n = q d + r and 0 <= r < d (the floor's quotient and modulus), the half rounds up
    exactly when 2r >= d, written r >= d - r so that nothing is doubled: so it holds for
    every int n and every positive d, with no wider number.
    """
    n, d = _int(n), _int(d)
    r = floor_mod(n, d)
    return floor_div(n, d) + (r >= d - r).astype(I32)


def share(v, hundredths):
    """v times a share counted in hundredths (150 is 1.5), rounded half up.

    v is split into whole hundreds and a rest, v = 100 q + r: the hundreds' part is whole, and
    only the rest's is rounded. A product past the int's ends wraps as the game's does.
    """
    v, h = _int(v), _int(hundredths)
    q, r = floor_div(v, HUNDRED), floor_mod(v, HUNDRED)
    return add(mul(q, h), rnd(mul(r, h), HUNDRED))


def mul_div(a, b, c):
    """a * b / c cut toward zero, for 0 <= b <= c, 0 < c <= 2^29 and a above the int's smallest.

    a's bits are walked from the top, keeping the quotient and the remainder of the product so
    far apart (q c + r is a's bits so far times b, and r < c), so no value is wider than 2c. A
    fixed 31 steps, written out so the compiler fuses them. Outside its domain the result means nothing.
    """
    a, b, c = jnp.broadcast_arrays(_int(a), _int(b), _int(c))
    m = absolute(a)
    q, r = jnp.zeros_like(a), jnp.zeros_like(a)
    for bit in range(30, -1, -1):
        q, r = q + q, r + r
        over = r >= c
        q, r = q + over.astype(I32), jnp.where(over, r - c, r)
        take = jnp.bitwise_and(sra(m, bit), 1) != 0
        r = jnp.where(take, r + b, r)
        over = take & (r >= c)
        q, r = q + over.astype(I32), jnp.where(over, r - c, r)
    return jnp.where(a < 0, neg(q), q)


def isqrt(v):
    """The integer square root: the largest r with r * r <= v, and 0 for v <= 0.

    Digit by digit over the int's sixteen bit pairs, with no division and no floating point. The
    game's Ints.isqrt takes a long; this takes an int, so a caller shows its v below 2^31 (a squared
    distance on a map is below 2^29), and a product the game takes in 64 bits goes through
    scaled_root. The root is at most ROOT_MOST (46340).
    """
    v = _int(v)
    left = jnp.where(v > 0, v, 0)
    root = jnp.zeros_like(left)
    for k in range(_ROOT_PAIRS):
        bit = 1 << (30 - 2 * k)
        t = root + bit
        fits = left >= t
        left = jnp.where(fits, left - t, left)
        root = jnp.where(fits, sra(root, 1) + bit, sra(root, 1))
    return root


def rsqrt(v):
    """The square root rounded half up: r, or r + 1 past r * r + r. The game's Ints.rsqrt takes a
    long, this an int (isqrt's caller's range). r is at most 46340, so r * r + r is at most
    2,147,441,940, below 2^31: the plain products hold."""
    v = _int(v)
    r = isqrt(v)
    return jnp.where(v > r * r + r, r + 1, r)


def csqrt(v):
    """The smallest r with r * r >= v, and 0 for v <= 0. An int, as isqrt; r * r is at most
    46340 * 46340 = 2,147,395,600, below 2^31."""
    v = _int(v)
    r = isqrt(v)
    return jnp.where(v <= 0, 0, jnp.where(r * r == v, r, r + 1))


#: The largest |b| scaled_root takes for any v below 2^31: 2 b^2 isqrt(v) + b^2 stays below 2^31.
SCALED_ROOT_MOST = 151


def scaled_root(b, v, most):
    """The root of b * b * v as the game takes it in 64 bits: rounded up for b >= 0, rounded down
    and negated below (a push's falloff times its distance, b the falloff, v the squared distance).

    Exactly in 32 bits: with i = isqrt(v) and r = v - i * i, |b| sqrt(v) lies in [|b| i, |b| (i + 1)],
    and the root rounded up is |b| i + t, t the count of steps s < |b| with 2 |b| i s + s * s < b * b r;
    rounded down it is one less where v is no square (b * b * v is a square exactly where v is). For
    |b| <= most <= SCALED_ROOT_MOST and 0 <= v below 2^31, so every part stays below 2^31; most sets
    the steps, written out.
    """
    b, v = jnp.broadcast_arrays(_int(b), _int(v))
    m = absolute(b)
    i = isqrt(v)
    r = v - i * i
    need = m * m * r
    t = jnp.zeros_like(v)
    for s in range(most):
        t = t + ((s < m) & (2 * m * i * s + s * s < need)).astype(I32)
    up = m * i + t
    down = up - jnp.where((r != 0) & (m != 0), 1, 0)
    return jnp.where(b >= 0, up, neg(down))


def dist2(ax, ay, bx, by):
    """The squared distance between two points, where it is below 2^31 (any two on a map)."""
    dx, dy = sub(ax, bx), sub(ay, by)
    return dx * dx + dy * dy


def distance(ax, ay, bx, by):
    """The distance between two points, its fraction cut off."""
    return isqrt(dist2(ax, ay, bx, by))


def within(ax, ay, bx, by, r):
    """Whether two points are at most r apart; a negative r holds nothing.

    A whole r's square is compared with the squared distance. A radius past the int's largest
    root holds every distance below 2^31, so its square is never needed.
    """
    r = _int(r)
    return (r >= 0) & ((r > ROOT_MOST) | (dist2(ax, ay, bx, by) <= mul(r, r)))
