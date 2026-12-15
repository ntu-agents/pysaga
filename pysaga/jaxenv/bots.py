"""The game's built-in bots, each as the game plays it in a slot: one part a name, deciding once a
decision from the view of the state before its first tick, as the game's environment asks a bot of
its own rate (its action on the decision's first tick, nothing new on the rest).

A bot is a pure function of the world's static part w, its data d (the episode's map, world_view's),
a view (view.View, the environment's own: no lag, deciding every frame skip), its slot, its record
(int32 [words], the export's layout's order) and its name as the scenario gives it (static: kite's
band is in it), giving (world action, record, branch). A world action is the game's own number
(Actions), or DONE, which the bot's tick gives as NOOP (Policy.onTick; act). The branch is the way
the decision went, its index in BRANCHES under the bot's form (0 for a form that lists none): each
part names its conditions once and makes both the action and the branch of them (_branch), so the
two cannot part. The environment's door (act) drops the branch, and JAX leaves what nothing reads
out of the program, so the environment's programs are those the action alone makes; a test reads it
through decide (decision_test's counts, jax_cases_test's crafted bot_branch rows). The parts an
attack is made of are goals.py's; what is here is which a bot plays and at whom.

A bot is found by its form (core.bot_form, the game's Bots.form: "kite:40:120" is "kite:"). A new bot
is a part in PARTS with its words in WORDS, each under its form, the form in core.PORTED's "bots",
and its traces. Nothing in env names a bot, and nothing here says which walking tables it reads: the export
says each walker's set (core.Export.walked).
"""
import jax
import jax.numpy as jnp

from . import core, goals, jmath, maps, step, view, walk

I32 = jnp.int32
_FAR = jnp.iinfo(jnp.int32).max     # no distance: Long.MAX_VALUE's place in the game's comparisons

#: The ways each objective bot's decision can go, by form, in the order its part tells them: the
#: branch a part gives is an index here. A form not listed gives 0. jax_cases_test holds these names
#: to JaxCases' (bot_branches.txt), and decision_test counts each over the traces.
_HELD = ("stop", "done", "walk")     # hold_point's ways, capture's and defend's after its fight
BRANCHES = {
    "capture": _HELD,
    "defend": ("fight",) + _HELD,
    "flag": ("carry home", "own flag lying", "take", "own base", "no base"),
    "guard:": ("return", "fight", "follow", "crowd step", "crowd kept", "crowd stuck", "stand"),
    "attack:": ("return", "fight", "follow", "crowd step", "crowd kept", "crowd stuck", "stand"),
    "skillup:": ("spend health", "spend stat", "waits to land", "inner"),
}


def _branch(form, cases, otherwise):
    """The branch of `form` that decided: the first of cases [(condition, name)] that holds, else
    `otherwise`, each by its index in BRANCHES[form]; a part's conditions are the ones its action is
    made of."""
    names = BRANCHES[form]
    b = jnp.int32(names.index(otherwise))
    for cond, name in reversed(cases):
        b = jnp.where(cond, names.index(name), b)
    return b.astype(I32)


def melee(w, d, v, self, rec, name):
    """melee: closes with the nearest enemy and strikes the moment the box would land
    (Policies.melee at nearestEnemy); its one word Select's last branch."""
    a, rec = goals.melee(w, d, v, self, view.nearest_enemy(v, self), rec, 0)
    return a, rec, jnp.int32(0)


def hold(w, d, v, self, rec, name):
    """hold: stands still and never finishes (Policy.HOLD)."""
    return jnp.int32(w("Actions.STOP")), rec, jnp.int32(0)


def chase(w, d, v, self, rec, name):
    """chase: walks toward the nearest enemy, round what stands between (Policies.moveToward at
    nearestEnemy); a stop where there is none."""
    return goals.toward(w, d, v, self, view.nearest_enemy(v, self)), rec, jnp.int32(0)


def flee(w, d, v, self, rec, name):
    """flee: steps straight away from the nearest enemy (Policies.flee at nearestEnemy, Steering.step
    of the difference); a stop where there is none."""
    i = view.nearest_enemy(v, self)
    j = jnp.maximum(i, 0)
    away = walk.step(w, v.x[self] - v.x[j], v.y[self] - v.y[j])
    return jnp.where(i < 0, w("Actions.STOP"), away).astype(jnp.int32), rec, jnp.int32(0)


def band(w, name):
    """kite's band (near, far) in pixels, static: Policies.KITENEAR and KITEFAR for "kite", MIN and
    MAX for "kite:MIN:MAX" (Bots.byName, which refused any other spelling before the export was
    written)."""
    if name == "kite":
        return w("Policies.KITENEAR"), w("Policies.KITEFAR")
    _, near, far = name.split(":")
    return int(near), int(far)


def kite(w, d, v, self, rec, name):
    """kite: holds a band from the nearest enemy and shoots from it (Policies.Kite). With an ability
    selected that is no targeted shot it attacks as a click to attack does (goals.attack at the
    nearest enemy, the selected ability), its one word the strike's Select. With a shot: toward the
    enemy where none is in sight; else fire where the shot reaches it (goals.in_shot, the band's far
    end fitted inside the shot's reach) and it is ready; step away where it is within the near end
    (at least a decision's walk inside far); stand where it is in shot; and walk toward it otherwise."""
    near_max, far_max = band(w, name)
    ability = v.selected[self]
    i = view.nearest_enemy(v, self)
    j = jnp.maximum(i, 0)
    by_kind, after = goals.attack(w, d, v, self, i, ability, rec, 0)
    far = goals.shot_reach(w, ability, far_max)
    near = jnp.minimum(near_max, jnp.maximum(0, far - w("Policies.MELEESTEP")))
    in_shot = goals.in_shot(w, v, self, j, ability, far_max)
    fire = w("Actions.USE_ON_TARGET_FIRST") + goals.target_index(self, j)
    away = walk.step(w, v.x[self] - v.x[j], v.y[self] - v.y[j])
    toward = goals.toward(w, d, v, self, i)
    shot = jnp.where(i < 0, toward,
                     jnp.where(in_shot & v.ready[self], fire,
                               jnp.where(view.distance(v, self, j) <= near, away,
                                         jnp.where(in_shot, w("Actions.STOP"), toward))))
    targeted = goals.attack_kind(w, ability) == w("Goals.TARGETED")
    return jnp.where(targeted, shot, by_kind).astype(jnp.int32), jnp.where(targeted, rec, after), jnp.int32(0)


# --- a point to hold: capture, defend and the flag's runner ----------------------------------------

def hold_point(w, d, v, self, px, py, tolerance, none=False):
    """Walk to (px, py) and stand on it (Policies.holdPoint): a stop within `tolerance` of it, DONE
    where moveTo's square of that half side holds it but the circle does not, else a walk (Policies.walk).
    A stop too where `none` says there is no point (flagRunner's null). The action, and which of the
    three it was in capture's names (stop, done, walk)."""
    dx, dy = px - v.x[self], py - v.y[self]
    there = jmath.within(px, py, v.x[self], v.y[self], tolerance)
    arrived = (jnp.abs(dx) <= tolerance) & (jnp.abs(dy) <= tolerance)
    a = walk.walk(w, d, v.x[self], v.y[self], px, py, v.walk_px[self])
    branch = _branch("capture", [(none | there, "stop"), (arrived, "done")], "walk")
    return jnp.where(none | there, w("Actions.STOP"), jnp.where(arrived, w("Policy.DONE"), a)).astype(I32), branch


def capture_point(w, d):
    """The map's first captureable spawn point, x and y (Bots.capturePoint), read from the episode's
    map: the game makes its bots again at every reset (SagaEnv.rescript), on the map installed. The
    game refuses capture and defend on a map with none (Bots.byName)."""
    if "spawn" not in w.points:
        raise core.Refused("capture and defend hold a captureable point, and this map has no spawn point")
    # What a capture point is, maps.capture_points' alone, over every spawn row; the first of them
    cap = maps.capture_points(w, d, maps.points(w, d, "spawn")["present"].shape[0])
    k = jnp.argmax(cap["present"] != 0)
    return cap["x"][k], cap["y"][k]


def capture(w, d, v, self, rec, name):
    """capture: walks to the map's first captureable point and stands on it (Policies.holdPoint at
    Bots.capturePoint, within CAPTURE_STOP)."""
    px, py = capture_point(w, d)
    a, held = hold_point(w, d, v, self, px, py, w("Bots.CAPTURE_STOP"))
    return a, rec, held


#: defend's words: its select's last branch, then melee's (Claims numbers the name claimed again)
DEFEND = ("select.last", "select.last.1")
_DEFEND_LAST, _DEFEND_MELEE = goals.word(DEFEND, "select.last"), goals.word(DEFEND, "select.last.1")


def defend(w, d, v, self, rec, name):
    """defend: fights the nearest enemy within DEFEND_ENGAGE, else holds the capture point
    (Policies.defendPoint: select(within, melee, holdPoint)). Its words: the select's last branch,
    then melee's. Entering the fight resets melee (Select.reset), whose one word its strike's select
    writes whole that same decision, so the reset leaves nothing to keep."""
    px, py = capture_point(w, d)
    i = view.nearest_enemy(v, self)
    near = (i >= 0) & (view.distance(v, self, jnp.maximum(i, 0)) <= w("Bots.DEFEND_ENGAGE"))
    rec = rec.at[_DEFEND_LAST].set(near.astype(I32))
    fought, after = goals.melee(w, d, v, self, i, rec, _DEFEND_MELEE)
    held, how = hold_point(w, d, v, self, px, py, w("Bots.CAPTURE_STOP"))
    # hold_point's ways, one past defend's own first (BRANCHES)
    branch = jnp.where(near, BRANCHES["defend"].index("fight"), how + 1).astype(I32)
    return jnp.where(near, fought, held).astype(I32), jnp.where(near, after, rec), branch


def flag(w, d, v, self, rec, name):
    """flag: capture the flag's runner (Policies.flagRunner at FLAG_STOP). Carrying a flag, to its own
    base; else to its own flag where it lies; else to the nearest opponent's flag that can be taken,
    at its base or lying (the lowest team of equals); else to its own base; a stop where the place is
    none (a team the map gives no base). It fights nobody and keeps no word."""
    teams = v.flag_state.shape[0]
    t = jnp.arange(teams, dtype=I32)
    mine = jnp.clip(v.team[self], 0, teams - 1)
    home, dropped = w("World.FLAG_HOME"), w("World.FLAG_DROPPED")
    sx, sy = v.x[self], v.y[self]
    takes = (t != v.team[self]) & (t >= 1) & ((v.flag_state == home) | (v.flag_state == dropped))
    far = jnp.where(takes, jmath.dist2(v.flag_x, v.flag_y, sx, sy), _FAR)
    k = jnp.argmin(far)
    carrying, lying, taking = v.carried[self] != 0, v.flag_state[mine] == dropped, takes[k]
    base = v.base_present[mine] != 0
    tx = jnp.where(carrying, v.base_x[mine], jnp.where(lying, v.flag_x[mine], jnp.where(taking, v.flag_x[k], v.base_x[mine])))
    ty = jnp.where(carrying, v.base_y[mine], jnp.where(lying, v.flag_y[mine], jnp.where(taking, v.flag_y[k], v.base_y[mine])))
    none = jnp.where(carrying | ~(lying | taking), ~base, False)
    a, _ = hold_point(w, d, v, self, tx, ty, w("Bots.FLAG_STOP"), none)
    branch = _branch("flag", [(none, "no base"), (carrying, "carry home"), (lying, "own flag lying"), (taking, "take")], "own base")
    return a, rec, branch


# --- a fighter for a master: guard and attack ------------------------------------------------------

#: A fighter's own words (Policies.Fighter), before its melee's.
FIGHTER = ("fighter.returning", "fighter.following", "fighter.mode", "fighter.roomDir")
_RETURNING, _FOLLOWING, _MODE, _ROOM = (goals.word(FIGHTER, "fighter." + n) for n in ("returning", "following", "mode", "roomDir"))
_FIGHTER_MELEE = goals.word(FIGHTER + goals.WORDS["melee"], "select.last")      # melee's words after the fighter's
_FOLLOW, _FIGHT, _RETURN = 0, 1, 2


def _master(name):
    """The master's slot a fighter's name gives ("guard:0", "attack:0": Bots.byName's Policies.slot)."""
    return int(name.split(":")[1])


def _prey(v, self):
    """Whom a fighter may fight (Policies.prey): another, present, alive, its enemy by the core's rule."""
    every = jnp.arange(v.present.shape[0])
    return (every != self) & v.present & v.alive & view.hostile(v, self, every)


def _nearest(v, self, ok):
    """The nearest to self of the characters `ok` holds, the lower slot of equals, or -1."""
    far = jnp.where(ok, jmath.dist2(v.x, v.y, v.x[self], v.y[self]), _FAR)
    best = jnp.argmin(far).astype(I32)
    return jnp.where(ok[best], best, -1)


def _rest(v, self, m, by_master):
    """Where a fighter rests (Policies.Rest): by its master -- where it stands, its spawn point while
    it is dead -- where the master is another present character; else at its own spawn point."""
    own = v.spawn_x[self], v.spawn_y[self]
    cap = v.present.shape[0]
    if not by_master or not 0 <= m < cap:
        return own
    there = (m != self) & v.present[m]
    x = jnp.where(v.alive[m], v.x[m], v.spawn_x[m])
    y = jnp.where(v.alive[m], v.y[m], v.spawn_y[m])
    return jnp.where(there, x, own[0]), jnp.where(there, y, own[1])


def _near_master(w, d, v, self, ax, ay):
    """A bodyguard's enemy (Policies.NearMaster): the nearest to it within GUARDENGAGE of where it rests."""
    reach = w("Policies.GUARDENGAGE")
    return _nearest(v, self, _prey(v, self) & (jmath.dist2(v.x, v.y, ax, ay) <= reach * reach))


def _anywhere(w, d, v, self, ax, ay):
    """An attacker's enemy (Policies.Nearest): the nearest a walk reaches (Steering.reachable)."""
    walks = jax.vmap(lambda tx, ty: walk.reachable(w, d, v.x[self], v.y[self], tx, ty))(v.x, v.y)
    return _nearest(v, self, _prey(v, self) & walks)


def _make_room(w, d, v, self, ax, ay, kept):
    """A crowded fighter's step (Fighter.makeRoom): the direction kept while it still fits, else the
    one, of the eight in their order, whose place GUARDCROWD on leaves the most room from the nearest
    living other, stays a step inside GUARDNEAR of where it rests and is walked to over ground that
    fires nothing (SafeRoute.clear); a stop where none gains. The action, the direction kept and
    whether it was the one kept from before."""
    p = lambda n: w("Policies." + n)
    crowd, near = p("GUARDCROWD"), p("GUARDNEAR") - p("MELEESTEP")
    every = jnp.arange(v.present.shape[0])
    others = (every != self) & v.present & v.alive
    room = lambda x, y: jnp.min(jnp.where(others, jmath.dist2(v.x, v.y, x, y), _FAR))
    sx, sy = v.x[self], v.y[self]
    best, pick, fits = room(sx, sy), jnp.int32(-1), []
    for k, (ux, uy) in enumerate(list(zip(w("Directions.DX"), w("Directions.DY")))[:w("Directions.COUNT")]):
        reach = jmath.div(crowd * 7, 10) if ux != 0 and uy != 0 else crowd
        nx, ny = sx + ux * reach, sy + uy * reach
        fit = (jmath.dist2(nx, ny, ax, ay) <= near * near) & walk.clear_safe(w, d, sx, sy, nx, ny)
        fits.append(fit)
        r = room(nx, ny)
        better = fit & (r > best)
        pick, best = jnp.where(better, k, pick), jnp.where(better, r, best)
    keep = (kept >= 0) & jnp.stack(fits)[jnp.clip(kept, 0, len(fits) - 1)]
    way = jnp.where(keep, kept, pick)
    return jnp.where(way < 0, w("Actions.STOP"), w("Actions.MOVE_FIRST") + way).astype(I32), way.astype(I32), keep


def fighter(w, d, v, self, rec, m, by_master, leash, enemy_of, form):
    """A character fighting for master slot m (Policies.Fighter): its words FIGHTER, then its
    melee's. With a leash, past GUARDFAR from where it rests it walks back (safe) until within
    GUARDNEAR; else with an enemy it fights it (melee, afresh when it enters the fight); else it goes
    to where it rests (safe) past GUARDNEAR and stops within GUARDFOLLOW, and idle there, steps out of
    a crowd within GUARDCROWD where the crowding one is a lower slot or the master."""
    p = lambda n: w("Policies." + n)
    sx, sy = v.x[self], v.y[self]
    ax, ay = _rest(v, self, m, by_master)
    dd = jmath.dist2(sx, sy, ax, ay)
    returning, following = rec[_RETURNING] != 0, rec[_FOLLOWING] != 0
    if leash:
        back = returning & (dd <= p("GUARDNEAR") ** 2)
        returning, following = (returning & ~back) | (dd > p("GUARDFAR") ** 2), following | back
    enemy = enemy_of(w, d, v, self, ax, ay)
    fights = ~returning & (enemy >= 0)
    safe = walk.walk_safe(w, d, sx, sy, ax, ay, v.walk_px[self])
    struck, fought = goals.melee(w, d, v, self, enemy, rec, _FIGHTER_MELEE)
    struck = jnp.where(struck == w("Policy.DONE"), w("Actions.NOOP"), struck)
    # Idle: following by two distances, then the crowd
    follows = (following & (dd > p("GUARDFOLLOW") ** 2)) | (dd > p("GUARDNEAR") ** 2)
    every = jnp.arange(v.present.shape[0])
    close = _nearest(v, self, (every != self) & v.present & v.alive)
    crowded = (close >= 0) & (jmath.dist2(v.x[close], v.y[close], sx, sy) <= p("GUARDCROWD") ** 2) \
        & ((close < self) | (close == m))
    roomed, way, kept = _make_room(w, d, v, self, ax, ay, rec[_ROOM])
    idle = jnp.where(follows, safe, jnp.where(crowded, roomed, w("Actions.STOP")))
    idle_way = jnp.where(follows | ~crowded, -1, way)
    action = jnp.where(returning, safe, jnp.where(fights, struck, idle)).astype(I32)
    out = jnp.where(fights, fought, rec)
    out = out.at[_RETURNING].set(returning.astype(I32))
    out = out.at[_FOLLOWING].set(jnp.where(returning | fights, following, follows).astype(I32))
    out = out.at[_MODE].set(jnp.where(returning, _RETURN, jnp.where(fights, _FIGHT, _FOLLOW)).astype(I32))
    out = out.at[_ROOM].set(jnp.where(returning | fights, -1, idle_way).astype(I32))
    branch = _branch(form, [(returning, "return"), (fights, "fight"), (follows, "follow"),
                            (crowded & kept, "crowd kept"), (crowded & (way < 0), "crowd stuck"), (crowded, "crowd step")],
                     "stand")
    return action, out, branch


def guard(w, d, v, self, rec, name):
    """guard:SLOT: a bodyguard of the slot's character (Policies.bodyguard): it rests by its master,
    fights an enemy near the master, and keeps a leash."""
    return fighter(w, d, v, self, rec, _master(name), True, True, _near_master, "guard:")


def attack(w, d, v, self, rec, name):
    """attack:SLOT: an attacker for the slot's character (Policies.attacker): it hunts the nearest
    enemy a walk reaches, rests at its own spawn point, and keeps no leash."""
    return fighter(w, d, v, self, rec, _master(name), False, False, _anywhere, "attack:")


# --- skillup: a bot that spends its points ---------------------------------------------------------

#: skillup's own words (Policies.SkillUp), before the inner bot's.
SKILLUP = ("skillup.health", "skillup.stat", "skillup.spent", "skillup.spentAt")
_HEALTH, _STAT, _SPENT, _SPENT_AT = (goals.word(SKILLUP, "skillup." + n) for n in ("health", "stat", "spent", "spentAt"))


def _inner(name):
    """The bot skillup:NAME plays (Bots.byName: the name after "skillup:")."""
    return name[len("skillup:"):]


def skillup(w, d, v, self, rec, name):
    """skillup:NAME: the bot NAME, spending a skill point first wherever it has one, alive, and its last
    spend has landed (its tick past the last spend's and the lag): on health or on strength, whichever
    it has spent fewer on, health first (World.spendSkillPoint's 0 and 1). The inner bot does not act
    on a spend; its words follow skillup's."""
    n = len(SKILLUP)
    inner = _inner(name)
    a, inner_rec, _ = PARTS[core.bot_form(inner)](w, d, v, self, rec[n:], inner)
    health, stat, spent, spent_at = rec[_HEALTH], rec[_STAT], rec[_SPENT], rec[_SPENT_AT]
    landed = (spent == 0) | (v.tick > spent_at + v.lag)
    goes = landed & (v.skill_points[self] > 0) & v.alive[self]
    on_health = health <= stat
    # Actions.spendFirst(actionTargets): World.actionTargets (step.action_targets), the economy's
    # first as the order block finds it (step.economy_first)
    first = step.economy_first(w, step.action_targets(w)) + w("Actions.ECON_SPEND")
    spend = first + jnp.where(on_health, 0, 1)
    paid = rec.at[_HEALTH].add(on_health.astype(I32)).at[_STAT].add((~on_health).astype(I32)).at[_SPENT].set(1).at[_SPENT_AT].set(v.tick)
    waits = ~landed & (v.skill_points[self] > 0) & v.alive[self]
    branch = _branch("skillup:", [(goes & on_health, "spend health"), (goes, "spend stat"), (waits, "waits to land")], "inner")
    return jnp.where(goes, spend, a).astype(I32), jnp.where(goes, paid, rec.at[n:].set(inner_rec)), branch


#: Each built-in bot by its form (core.bot_form of Bots.byName's names), the part that plays it.
PARTS = {"melee": melee, "hold": hold, "chase": chase, "flee": flee, "kite": kite, "kite:": kite,
         "capture": capture, "defend": defend, "flag": flag, "guard:": guard, "attack:": attack,
         "skillup:": skillup}

#: Each bot's own record words by its form, in the order the game claims them (a name claimed again
#: numbered, as Claims does: defend's select, then its melee's); a host compares a name's whole words
#: (words) with the export's layout for the slot before it reads the record by offset.
WORDS = {"melee": goals.WORDS["melee"], "hold": (), "chase": (), "flee": (),
         "kite": goals.WORDS["attack"], "kite:": goals.WORDS["attack"],
         "capture": (), "defend": DEFEND, "flag": (),
         "guard:": FIGHTER + goals.WORDS["melee"], "attack:": FIGHTER + goals.WORDS["melee"],
         "skillup:": SKILLUP}


def words(name):
    """A bot's whole record words by its name: its form's (WORDS), and skillup's followed by the words
    of the bot it plays (Policies.SkillUp claims its own, then the inner tree's). A bot the package
    does not play inside skillup is refused by its name."""
    form = core.bot_form(name)
    if form != "skillup:":
        return tuple(WORDS[form])
    inner = _inner(name)
    if core.bot_form(inner) not in PARTS:
        raise core.Refused("%s plays %s, a bot the package does not take" % (name, inner))
    return tuple(SKILLUP) + words(inner)


def decide(w, d, state, sees, frame_skip, name, slots, recs):
    """Bot `name`'s decisions for its slots on a tick (slots [n], their records recs [n, words]),
    from the state before it and that tick's sight: their world actions [n], records after it
    [n, words] and branches [n] (BRANCHES). The view is the environment's (at SagaEnv.VIEW_LAG,
    deciding every frame skip), the one a bot of the environment's rate reads, made once for every
    slot; the part is mapped over the slots, one body however many play it."""
    v = view.of_world(w, d, state, sees, w("SagaEnv.VIEW_LAG"), frame_skip)
    part = PARTS[core.bot_form(name)]
    actions, recs, branches = jax.vmap(lambda me, rec: part(w, d, v, me, rec, name))(jnp.asarray(slots, jnp.int32), recs)
    # A bot that finishes (DONE) does nothing that tick (Policy.onTick)
    actions = jnp.where(actions == w("Policy.DONE"), w("Actions.NOOP"), actions)
    return jnp.asarray(actions, jnp.int32), recs, branches


def act(w, d, state, sees, frame_skip, name, slots, recs):
    """decide's world actions and records, the branches dropped: the environment's door, whose
    programs JAX makes without them."""
    actions, recs, _ = decide(w, d, state, sees, frame_skip, name, slots, recs)
    return actions, recs
