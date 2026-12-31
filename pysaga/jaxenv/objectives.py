"""Phase 9: a mode's objectives, after phase 8's deaths and before the tick's count, as the game's
World.stepObjectives and World.stepFlags run them.

Domination's capture points (capture), capture the flag's flags (flags) and Monster Attack's
spawner (spawner) each have their own function here, each run only in its mode, which is static. Their points are read through maps.py (maps.capture_points, maps.flag_bases). In
deathmatch and team deathmatch a death writes the scores and phase 9 writes nothing.

The flags' helpers (bases, in_play, place, carried) are the one reading of where a flag is and who
carries which (World.flagBase, flagInPlay, flagAt, carriedFlag), which the observation, the critic
(encode) and the bots' view (view._flags) read. Each is a function of the flags' arrays (_in_play,
_place, _carried), so phase 9 asks the same rule of the flags as its passes have left them.
"""
import jax.numpy as jnp

from . import draws, jmath, maps, npcs
from . import step as steps

I32 = jnp.int32


def _pixels(w, state):
    """Every character's pixel, x and y (step.pixel of its position)."""
    return steps.pixel(w, state["posX"]), steps.pixel(w, state["posY"])


def phase9(w, d, state, found):
    """Phase 9: the mode's objectives stepped; the state as it was in deathmatch and team deathmatch.
    found: the monsters' targets as phase 0 found them (step.from_pool's), which the spawner reads."""
    mode = w.scenario["modeName"]
    if mode == "dom":
        return capture(w, d, state)
    if mode == "ctf":
        return flags(w, d, state)
    if mode == "ma":
        return spawner(w, d, state, found)
    return state


# --- domination ----------------------------------------------------------------------------------

def capture(w, d, state):
    """Domination (World.stepObjectives): each capture point k of the map's first spawn rows. Exactly
    one team standing on it (a present, living player within CAPTURE_RADIUS, standsOnPoint) counts
    toward taking it; none, two teams, or its owner alone clears the count. A new team restarts the
    count, which rises by the tick's milliseconds and at CAPTURE_MILLIS passes the point to that
    team. A held point pays its owner a point on each tick that is a whole second, the take's tick
    included. No point reads another's result, so every point is computed at once."""
    out = dict(state)
    b = w.settings["balance"]
    rows = state["capOwner"].shape[0]
    point = maps.capture_points(w, d, rows)                                   # [K]
    px, py = _pixels(w, state)
    player = (state["present"] != 0) & (state["alive"] != 0) & (state["kind"] == 0)
    stands = player[None, :] & jmath.within(px[None, :], py[None, :], point["x"][:, None], point["y"][:, None],
                                            b["CAPTURE_RADIUS"])               # [K, C]
    team = state["team"].astype(I32)
    big = jnp.iinfo(jnp.int32).max
    low = jnp.min(jnp.where(stands, team[None, :], big), axis=1)
    high = jnp.max(jnp.where(stands, team[None, :], -big), axis=1)
    only = jnp.where(stands.any(axis=1) & (low == high), low, -1)             # -1: nobody, or two teams

    owner, counting, count = state["capOwner"].astype(I32), state["capTeam"].astype(I32), state["capProgress"]
    clear = (only < 0) | (only == owner)
    restart = ~clear & (counting != only)
    counting = jnp.where(clear, -1, jnp.where(restart, only, counting))
    count = jnp.where(clear | restart, 0, count)
    count = jnp.where(clear, count, jmath.add(count, w.settings["tickMillis"]))
    taken = ~clear & (count >= b["CAPTURE_MILLIS"])
    owner = jnp.where(taken, only, owner)
    count = jnp.where(taken, 0, count)
    counting = jnp.where(taken, -1, counting)

    on = point["present"] != 0
    steps.put(w, out, "capOwner", jnp.where(on, owner, state["capOwner"]))
    steps.put(w, out, "capTeam", jnp.where(on, counting, state["capTeam"]))
    steps.put(w, out, "capProgress", jnp.where(on, count, state["capProgress"]))

    teams = state["teamScore"].shape[0]
    second = jmath.rem(state["tick"], jmath.div(1000, w.settings["tickMillis"])) == 0
    pays = on & (owner > 0) & (owner < teams) & second
    paid = jnp.sum(pays[None, :] & (owner[None, :] == jnp.arange(teams, dtype=I32)[:, None]), axis=1).astype(I32)
    steps.put(w, out, "teamScore", jmath.add(state["teamScore"], paid))
    return out


# --- capture the flag ----------------------------------------------------------------------------

def bases(w, d, state):
    """Each team's flag base (World.flagBase), teams 0 to FLAGSTATE_SIZE - 1: present, x, y."""
    return maps.flag_bases(w, d, state["flagState"].shape[0])


def in_play(w, d, state):
    """Whether each team's flag is in the round (World.flagInPlay): the round is capture the flag's (a
    map may hold flags and be played in another mode), the map gives it one (team > 0), and it is
    away from home or its team has a player present. [teams]."""
    return _in_play(w, d, state, state["flagState"])


def _in_play(w, d, state, s):
    """in_play with the flags' states s, as phase 9's passes have left them: the one body of
    World.flagInPlay."""
    n = s.shape[0]
    if w.scenario["modeName"] != "ctf":
        return jnp.zeros((n,), bool)
    t = jnp.arange(n, dtype=I32)
    players = (state["present"] != 0) & (state["kind"] == 0)
    present = (players[None, :] & (state["team"][None, :] == t[:, None])).any(axis=1)
    return (bases(w, d, state)["present"] != 0) & (t > 0) & ((s != w("World.FLAG_HOME")) | present)


def place(w, d, state):
    """Where each team's flag is now (World.flagAt): its carrier's pixel, where it lies, or its base;
    x, y [teams], and whether it is in the round at all (where it is not, the game has no place)."""
    x, y = _place(w, d, state, state["flagState"], state["flagCarrier"], state["flagX"], state["flagY"])
    return x, y, in_play(w, d, state)


def _place(w, d, state, s, carrier, fx, fy):
    """place's x and y from the flags' states, carriers and lying places as given (phase 9's as its
    passes have left them): the one body of World.flagAt's place."""
    at = bases(w, d, state)
    px, py = _pixels(w, state)
    c = jnp.clip(carrier.astype(I32), 0, state["present"].shape[0] - 1)
    carried, dropped = s == w("World.FLAG_CARRIED"), s == w("World.FLAG_DROPPED")
    x = jnp.where(carried, px[c], jnp.where(dropped, fx, at["x"]))
    y = jnp.where(carried, py[c], jnp.where(dropped, fy, at["y"]))
    return x, y


def point_holder(state):
    """The team that holds each of the map's start points, 0 for nobody (World.pointHolder). [the state's
    capOwner]. Which of them a team can take is maps.capture_points' to say, and that any is, the
    mode's: domination alone."""
    return jnp.maximum(0, state["capOwner"].astype(I32))


def carried(w, state):
    """The team whose flag each character carries, 0 for none (World.carriedFlag): the lowest team
    from 1 whose flag is carried by it. [characters]"""
    return _carried(w, state["flagState"], state["flagCarrier"], state["present"].shape[0])


def _carried(w, s, carrier, characters):
    """carried from the flags' states and carriers as given: the one body of World.carriedFlag."""
    holds = (s[1:, None] == w("World.FLAG_CARRIED")) & (carrier[1:, None] == jnp.arange(characters)[None, :])
    return jnp.where(holds.any(axis=0), jnp.argmax(holds, axis=0) + 1, 0).astype(I32)


def _ticks_of(w, ms):
    """World.ticksOf: a span in ticks, rounded up, at least one."""
    tm = w.settings["tickMillis"]
    return jnp.maximum(1, jmath.div(jmath.add(ms, jmath.sub(tm, 1)), tm))


def _dropped(w, px, py, drop, s, fx, fy, timer, carrier, carrier_team):
    """The flags `drop` holds dropped where their carriers stand (World.dropFlag): the one drop,
    which phase 9's second pass and a slot's release (drop_carried) both make. A carrier below 0
    stands where slot 0 does, as the game's reads it."""
    c = jnp.clip(carrier, 0, px.shape[0] - 1)
    s = jnp.where(drop, w("World.FLAG_DROPPED"), s)
    fx, fy = jnp.where(drop, px[c], fx), jnp.where(drop, py[c], fy)
    timer = jnp.where(drop, _ticks_of(w, w.settings["balance"]["CTF_DROP_MS"]), timer)
    return s, fx, fy, timer, jnp.where(drop, -1, carrier), jnp.where(drop, -1, carrier_team)


def drop_carried(w, state, by):
    """Each flag carried by a slot `by` names ([flags], one a team), dropped where it stands: a
    released slot's (step.release). Nothing moves where no flag is carried."""
    out = dict(state)
    px, py = _pixels(w, state)
    real = jnp.arange(state["flagState"].shape[0], dtype=I32) > 0
    drop = real & (state["flagState"] == w("World.FLAG_CARRIED")) & by
    names = ("flagState", "flagX", "flagY", "flagTimer", "flagCarrier", "flagCarrierTeam")
    for name, value in zip(names, _dropped(w, px, py, drop, *(state[n] for n in names))):
        steps.put(w, out, name, value)
    return out


def flags(w, d, state):
    """Capture the flag (World.stepFlags), in four passes, each reading what the last left: a
    dropped or scored flag whose time is up goes home; a carrier absent, dead, unseen or on another
    team than it took the flag on drops it where it stands; a carrier within CTF_REACH of its own
    base, its own flag at home, scores; then by team number, a dropped flag its own team reaches goes
    home, else the nearest player of another team carrying none takes it (a tie the lower slot),
    a taker of one team's flag carrying it for the teams after. The first three passes compute every
    team at once (no flag's result reads another's); the fourth is the game's loop over teams."""
    out = dict(state)
    b = w.settings["balance"]
    n = state["flagState"].shape[0]
    C = state["present"].shape[0]
    HOME, CARRIED, DROPPED, AWAY = (w("World.FLAG_" + s) for s in ("HOME", "CARRIED", "DROPPED", "AWAY"))
    t = jnp.arange(n, dtype=I32)
    real = t > 0
    slots = jnp.arange(C, dtype=I32)
    px, py = _pixels(w, state)
    team = state["team"].astype(I32)
    hand = (state["present"] != 0) & (state["alive"] != 0) & (state["kind"] == 0) & (state["visible"] != 0)

    # 1. Timers: a dropped or scored flag counts down and goes home at 0
    s, timer = state["flagState"].astype(I32), state["flagTimer"]
    carrier, carrier_team = state["flagCarrier"].astype(I32), state["flagCarrierTeam"].astype(I32)
    fx, fy = state["flagX"], state["flagY"]
    waiting = real & ((s == DROPPED) | (s == AWAY))
    timer = jnp.where(waiting, timer - 1, timer)
    home = waiting & (timer <= 0)
    s = jnp.where(home, HOME, s)
    carrier, carrier_team = jnp.where(home, -1, carrier), jnp.where(home, -1, carrier_team)
    timer, fx, fy = jnp.where(home, 0, timer), jnp.where(home, 0, fx), jnp.where(home, 0, fy)

    # 2. Drops: where the carrier stands (slot 0's place for a carrier below 0, as the game's)
    c = jnp.clip(carrier, 0, C - 1)
    gone = (carrier < 0) | (carrier >= C) | ~hand[c] | (team[c] != carrier_team)
    drop = real & (s == CARRIED) & gone
    s, fx, fy, timer, carrier, carrier_team = _dropped(w, px, py, drop, s, fx, fy, timer, carrier, carrier_team)

    # 3. Scores: a carrier at its own base, its own flag at home
    at = bases(w, d, state)
    c = jnp.clip(carrier, 0, C - 1)
    own = team[c]
    o = jnp.clip(own, 0, n - 1)
    scores = (real & (s == CARRIED) & (own > 0) & (own < n) & (at["present"][o] != 0) & (s[o] == HOME)
              & jmath.within(px[c], py[c], at["x"][o], at["y"][o], b["CTF_REACH"]))
    # Summed over teamScore's own length: the flags' count and the scores' agree by nothing
    teams = jnp.arange(state["teamScore"].shape[0], dtype=I32)
    points = jnp.sum(scores[None, :] & (own[None, :] == teams[:, None]), axis=1).astype(I32)
    steps.put(w, out, "teamScore", jmath.add(state["teamScore"], points))
    captured = jnp.sum(scores[:, None] & (c[:, None] == slots[None, :]), axis=0).astype(I32)
    steps.put(w, out, "flagCaptures", jmath.add(state["flagCaptures"], captured))
    s = jnp.where(scores, AWAY, s)
    carrier, carrier_team = jnp.where(scores, -1, carrier), jnp.where(scores, -1, carrier_team)
    timer = jnp.where(scores, _ticks_of(w, b["CTF_RETURN_MS"]), timer)

    # 4. Takes and returns, by team number: each step reads the flags and hands the last left
    taken, returned, guard = state["flagsTaken"], state["flagsReturned"], state["guardTicks"]
    for k in range(1, n):
        # The flag's place where it is in the round (World.flagAt: null where it is not), and who
        # carries a flag already (World.carriedFlag), as the passes before have left the flags
        open_ = ((s[k] == HOME) | (s[k] == DROPPED)) & _in_play(w, d, state, s)[k]
        place_x, place_y = _place(w, d, state, s, carrier, fx, fy)
        ax, ay = place_x[k], place_y[k]
        near = hand & jmath.within(px, py, ax, ay, b["CTF_REACH"])
        dist = jmath.dist2(px, py, ax, ay)
        holds = _carried(w, s, carrier, C) != 0

        def nearest(may):
            ok = near & may
            best = jnp.argmin(jnp.where(ok, dist, jnp.iinfo(jnp.int32).max)).astype(I32)
            return jnp.where(ok.any(), best, -1)

        back = jnp.where(open_ & (s[k] == DROPPED), nearest(team == k), -1)
        takes = jnp.where(open_ & (back < 0), nearest((team != k) & (team > 0) & ~holds), -1)
        went_home, took = back >= 0, takes >= 0
        returned = jnp.where(slots == back, returned + 1, returned)
        taken = jnp.where(slots == takes, taken + 1, taken)
        guard = jnp.where(slots == takes, 0, guard)                 # nobody carries a flag protected
        tc = jnp.clip(takes, 0, C - 1)
        s = s.at[k].set(jnp.where(went_home, HOME, jnp.where(took, CARRIED, s[k])))
        carrier = carrier.at[k].set(jnp.where(went_home, -1, jnp.where(took, takes, carrier[k])))
        carrier_team = carrier_team.at[k].set(jnp.where(went_home, -1, jnp.where(took, team[tc], carrier_team[k])))
        timer = timer.at[k].set(jnp.where(went_home | took, 0, timer[k]))
        fx = fx.at[k].set(jnp.where(went_home, 0, fx[k]))
        fy = fy.at[k].set(jnp.where(went_home, 0, fy[k]))

    steps.put(w, out, "flagsTaken", taken)
    steps.put(w, out, "flagsReturned", returned)
    steps.put(w, out, "guardTicks", guard)
    for name, value in (("flagState", s), ("flagCarrier", carrier), ("flagCarrierTeam", carrier_team),
                        ("flagTimer", timer), ("flagX", fx), ("flagY", fy)):
        steps.put(w, out, name, value)
    return out


# --- Monster Attack ------------------------------------------------------------------------------

def _pressure(d, start, end, tick):
    """A start value moved toward its end by the share of the round played at the tick (World.pressure)."""
    ticks = d["scenario"]["roundTicks"]
    played = jnp.clip(tick, 0, jnp.maximum(ticks, 0))
    return jnp.where(ticks <= 0, start, jmath.add(start, jmath.mul_div(end - start, played, jnp.maximum(ticks, 1))))


#: The fields a spawn writes from its moment, here, never from the export's rows: the position, the
#: home, the map's points under it (step.placed) and the pick. core.read_monster_attack refuses an
#: export whose moments (Export.MOMENTS) are not these, so a field is written here or taken from a row.
SPAWN_WRITES = ("posX", "posY", "spawnX", "spawnY", "onBounce", "onTeleport", "npcTarget")


def spawner(w, d, state, found):
    """Monster Attack's spawner (World.spawnMonsters): on each whole interval of the world's clock
    (the interval of the moment, shortened as the round is played), while fewer monsters than the cap
    are up in the pool (corpses counted) and a player lives, the pool's lowest free slot is filled.
    Its draws, keyed by no character: the home, the kind (the export's kinds, NpcTable.monsters), and
    whether a Mega; then the player it hunts (npcs.pick, at SPAWN_TARGET, keyed by the slot).

    The spawn is World.spawnMonster's whole: the slot released (step.release), then every
    per-character field from the export's spawned row of the kind and Mega, but the moments, which
    are written here (SPAWN_WRITES, the moments the export's reading holds it to): the position and
    home where it comes from, the map's points under it (step.placed), and the pick (notes/jax-modes.md,
    *M2*)."""
    # The export writes the spawner only where the world has its slots (Export: maSlots > 0), so a
    # Monster Attack round with no monsters, which the game admits, holds none and spawns nothing, as
    # World.spawnMonsters returns at once with no slots
    ma = getattr(w, "ma", None)
    own = SPAWN_WRITES
    if ma is None or ma["kinds"] == 0:
        return state
    homes = maps.homes(w, d)
    tm = w.settings["tickMillis"]
    tick = state["tick"]
    interval = jnp.maximum(tm, _pressure(d, ma["intervalMs"], ma["intervalEndMs"], tick))
    period = jnp.maximum(1, jmath.rnd(interval, tm))
    cap = jnp.clip(_pressure(d, ma["cap"], ma["capEnd"], tick), 0, ma["slots"])
    slots = jnp.arange(ma["first"], ma["first"] + ma["slots"], dtype=I32)
    up = jnp.sum(state["present"][slots] != 0).astype(I32)
    empty = state["present"][slots] == 0
    free = slots[jnp.argmax(empty)]
    alive = ((state["present"] != 0) & (state["alive"] != 0) & (state["kind"] == 0)).any()
    n_homes = jnp.sum(homes["present"] != 0).astype(I32)
    go = (jmath.rem(tick, period) == 0) & empty.any() & (up < cap) & alive & (n_homes > 0)

    key = lambda site, bound: draws.below(state["seed_low"], state["seed_high"], tick, w("Draws.Site." + site), -1, bound)
    home = key("SPAWN_HOME", jnp.maximum(n_homes, 1))
    kind = key("SPAWN_KIND", ma["kinds"])
    mega = (key("SPAWN_MEGA", 100) < ma["megaPercent"]).astype(I32)
    # The present homes are the list's first n_homes rows (the export's reader refuses any other, core.read_map)
    hx, hy = homes["x"][home], homes["y"][home]

    C = state["present"].shape[0]
    at = go & (jnp.arange(C, dtype=I32) == free)
    out = steps.release(w, d, state, at)
    for name, rows in ma["rows"].items():
        if name in own:
            continue
        row = jnp.asarray(rows, I32)[kind, mega]
        value = row if row.ndim == 0 else row[None, :]
        steps.put(w, out, name, jnp.where(at if row.ndim == 0 else at[:, None], value, out[name]))
    for name, value in (("posX", steps.fixed(w, hx)), ("posY", steps.fixed(w, hy)),
                        ("spawnX", steps.fixed(w, hx)), ("spawnY", steps.fixed(w, hy))):
        steps.put(w, out, name, jnp.where(at, value, out[name]))
    out = steps.placed(w, d, out, at)
    one = free[None]
    may = npcs.huntable(w, d, out, one, hx[None], hy[None])
    hunted = npcs.pick(w, out, w("Draws.Site.SPAWN_TARGET"), one, may, found)[0]
    steps.put(w, out, "npcTarget", jnp.where(at, hunted, out["npcTarget"]))
    return out
