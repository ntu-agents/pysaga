"""The game's built-in bots, each as the game plays it in a slot: one part a name, deciding once a
decision from the view of the state before its first tick, as the game's environment asks a bot of
its own rate (its action on the decision's first tick, nothing new on the rest).

A bot is a pure function of the world's static part w, its data d (the episode's map, world_view's),
a view (view.View, the environment's own: no lag, deciding every frame skip), its slot, its record
(int32 [words], the export's layout's order), its body, the name without the slot it names (static:
kite's band is in it) and that slot, its master (data; body_of parts the two), giving (world action,
record, branch). A world action is the game's own number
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

from . import core, fullbot, goals, jmath, maps, step, view, walk

I32 = jnp.int32

#: The ways each objective bot's decision can go, by form, in the order its part tells them: the
#: branch a part gives is an index here. A form not listed gives 0. jax_cases_test holds these names
#: to JaxCases' (bot_branches.txt), and decision_test counts each over the traces.
_HELD = ("stop", "done", "walk")     # hold_point's ways, capture's and defend's after its fight
BRANCHES = {
    "capture": _HELD,
    "defend": ("fight",) + _HELD,
    "flag": ("carry home", "own flag lying", "take", "own base", "no base"),
    "guard:": ("return", "fight") + goals.RESTS,
    "attack:": ("return", "fight") + goals.RESTS,
    "skillup:": ("spend health", "spend stat", "waits to land", "inner"),
    "full:": fullbot.BRANCHES,
}

#: A form another form's part plays, by that form, under which its branches are told and counted.
TOLD_AS = {"play:": "full:"}


def _branch(form, cases, otherwise):
    """The branch of `form` that decided: the first of cases [(condition, name)] that holds, else
    `otherwise`, each by its index in BRANCHES[form]; a part's conditions are the ones its action is
    made of."""
    names = BRANCHES[form]
    b = jnp.int32(names.index(otherwise))
    for cond, name in reversed(cases):
        b = jnp.where(cond, names.index(name), b)
    return b.astype(I32)


def melee(w, d, v, self, rec, name, master):
    """melee: closes with the nearest enemy and strikes the moment the box would land
    (Policies.melee at nearestEnemy); its one word Select's last branch."""
    a, rec = goals.melee(w, d, v, self, view.nearest_enemy(v, self), rec, 0)
    return a, rec, jnp.int32(0)


def hold(w, d, v, self, rec, name, master):
    """hold: stands still and never finishes (Policy.HOLD)."""
    return jnp.int32(w("Actions.STOP")), rec, jnp.int32(0)


def chase(w, d, v, self, rec, name, master):
    """chase: walks toward the nearest enemy, round what stands between (Policies.moveToward at
    nearestEnemy); a stop where there is none."""
    return goals.toward(w, d, v, self, view.nearest_enemy(v, self)), rec, jnp.int32(0)


def flee(w, d, v, self, rec, name, master):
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


def kite(w, d, v, self, rec, name, master):
    """kite: holds a band from the nearest enemy and shoots from it (Policies.Kite). With an ability
    selected that is no targeted shot it attacks as a click to attack does (goals.attack at the
    nearest enemy, the selected ability), its one word the strike's Select. With a shot: toward the
    enemy where none is in sight; else fire where the shot reaches it (goals.in_shot, the band's far
    end fitted inside the shot's reach) and the core would take it (view.cast_refusal); step away where
    it is within the near end (at least a decision's walk inside far); stand where it is in shot; and
    walk toward it otherwise."""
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
                     jnp.where(in_shot & (view.cast_refusal(w, v, self, ability, j) == w("World.CAST_OK")), fire,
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
    a = goals.go(w, d, v, self, px, py)
    branch = _branch("capture", [(none | there, "stop"), (arrived, "done")], "walk")
    return jnp.where(none | there, w("Actions.STOP"), jnp.where(arrived, w("Policy.DONE"), a)).astype(I32), branch


def capture_point(w, d):
    """The map's first captureable spawn point, x and y (Bots.capturePoint), read from the episode's
    map: the game makes its bots again at every reset (SagaEnv.rescript), on the map installed. The
    game refuses capture and defend on a map with none (Bots.byName)."""
    # What a capture point is, maps.capture_points' alone, over every spawn row; the first of them
    cap = maps.capture_points(w, d, maps.points(w, d, "spawn")["present"].shape[0])
    k = jnp.argmax(cap["present"] != 0)
    return cap["x"][k], cap["y"][k]


def capture(w, d, v, self, rec, name, master):
    """capture: walks to the map's first captureable point and stands on it (Policies.holdPoint at
    Bots.capturePoint, within CAPTURE_STOP)."""
    px, py = capture_point(w, d)
    a, held = hold_point(w, d, v, self, px, py, w("Bots.CAPTURE_STOP"))
    return a, rec, held


#: defend's words: its select's last branch, then melee's (Claims numbers the name claimed again)
DEFEND = ("select.last", "select.last.1")
_DEFEND_LAST, _DEFEND_MELEE = goals.word(DEFEND, "select.last"), goals.word(DEFEND, "select.last.1")


def defend(w, d, v, self, rec, name, master):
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


def flag(w, d, v, self, rec, name, master):
    """flag: capture the flag's runner (Policies.flagRunner at FLAG_STOP). Carrying a flag, to its own
    base; else to its own flag where it lies; else to the nearest opponent's flag that can be taken,
    at its base or lying (the lowest team of equals); else to its own base; a stop where the place is
    none (a team the map gives no base). It fights nobody and keeps no word."""
    x, y, there, (carrying, lying, taking) = goals.flag_wanted(w, v, self)
    mine = jnp.clip(v.team[self], 0, v.base_present.shape[0] - 1)
    tx, ty = jnp.where(there, x, v.base_x[mine]), jnp.where(there, y, v.base_y[mine])
    none = ~there & (v.base_present[mine] == 0)
    a, _ = hold_point(w, d, v, self, tx, ty, w("Bots.FLAG_STOP"), none)
    branch = _branch("flag", [(none, "no base"), (carrying, "carry home"), (lying, "own flag lying"), (taking, "take")], "own base")
    return a, rec, branch


# --- a fighter for a master: guard and attack ------------------------------------------------------

#: A fighter's own words (Policies.Fighter), before its rest's and then its melee's.
FIGHTER = ("fighter.returning", "fighter.mode") + goals.WORDS["rest"]
_RETURNING, _MODE = (goals.word(FIGHTER, "fighter." + n) for n in ("returning", "mode"))
_FIGHTER_REST = goals.word(FIGHTER, goals.WORDS["rest"][0])
_FIGHTER_MELEE = goals.word(FIGHTER + goals.WORDS["melee"], "select.last")      # melee's words after the rest's
_FOLLOW, _FIGHT, _RETURN = 0, 1, 2


def _rest(v, self, m, by_master):
    """Where a fighter rests (Policies.Rest): by its master -- where it stands, its spawn point while
    it is dead -- where the master is another present character; else at its own spawn point."""
    own = v.spawn_x[self], v.spawn_y[self]
    if not by_master:
        return own
    # A master that is no slot is no character: its place read is another's, and not taken
    cap = v.present.shape[0]
    at = jnp.clip(m, 0, cap - 1)
    there = (m == at) & (m != self) & v.present[at]
    x = jnp.where(v.alive[at], v.x[at], v.spawn_x[at])
    y = jnp.where(v.alive[at], v.y[at], v.spawn_y[at])
    return jnp.where(there, x, own[0]), jnp.where(there, y, own[1])


def _near_master(w, d, v, self, ax, ay):
    """A bodyguard's enemy (Policies.NearMaster): the nearest to it within GUARDENGAGE of where it rests."""
    reach = w("Policies.GUARDENGAGE")
    return goals.nearest(v, self, goals.prey(v, self) & (jmath.dist2(v.x, v.y, ax, ay) <= reach * reach))


def _anywhere(w, d, v, self, ax, ay):
    """An attacker's enemy, wherever it rests (goals.hunted)."""
    return goals.hunted(w, d, v, self)


def fighter(w, d, v, self, rec, m, by_master, leash, enemy_of, form):
    """A character fighting for master slot m, a value (Policies.Fighter): its words FIGHTER, then its
    melee's. With a leash, past GUARDFAR from where it rests it walks back until within
    GUARDNEAR; else with an enemy it fights it (melee, afresh when it enters the fight); else it rests
    there as every bot does (goals.rest), going on to GUARDFOLLOW where it has just walked back."""
    p = lambda n: w("Policies." + n)
    ax, ay = _rest(v, self, m, by_master)
    dd = jmath.dist2(v.x[self], v.y[self], ax, ay)
    returning, back = rec[_RETURNING] != 0, jnp.zeros((), bool)
    if leash:
        back = returning & (dd <= p("GUARDNEAR") ** 2)
        returning = (returning & ~back) | (dd > p("GUARDFAR") ** 2)
    enemy = enemy_of(w, d, v, self, ax, ay)
    fights = ~returning & (enemy >= 0)
    there = goals.go(w, d, v, self, ax, ay)
    struck, fought = goals.melee(w, d, v, self, enemy, rec, _FIGHTER_MELEE)
    struck = jnp.where(struck == w("Policy.DONE"), w("Actions.NOOP"), struck)
    idle, out, way = goals.rest(w, d, v, self, ax, ay, m, back, ~returning & ~fights, jnp.where(fights, fought, rec),
                                _FIGHTER_REST, there)
    action = jnp.where(returning, there, jnp.where(fights, struck, idle)).astype(I32)
    out = out.at[_RETURNING].set(returning.astype(I32))
    out = out.at[_MODE].set(jnp.where(returning, _RETURN, jnp.where(fights, _FIGHT, _FOLLOW)).astype(I32))
    names = BRANCHES[form]
    branch = jnp.where(returning, names.index("return"), jnp.where(fights, names.index("fight"), names.index(goals.RESTS[0]) + way))
    return action, out, branch.astype(I32)


def guard(w, d, v, self, rec, name, master):
    """guard:SLOT: a bodyguard of the slot's character (Policies.bodyguard): it rests by its master,
    fights an enemy near the master, and keeps a leash."""
    return fighter(w, d, v, self, rec, master, True, True, _near_master, "guard:")


def attack(w, d, v, self, rec, name, master):
    """attack:SLOT: an attacker for the slot's character (Policies.attacker): it hunts the nearest
    enemy a walk reaches, rests at its own spawn point, and keeps no leash."""
    return fighter(w, d, v, self, rec, master, False, False, _anywhere, "attack:")


# --- skillup: a bot that spends its points ---------------------------------------------------------

#: skillup's own words (Policies.SkillUp), before the inner bot's.
SKILLUP = ("skillup.health", "skillup.stat", "skillup.spent", "skillup.landsAt")
_HEALTH, _STAT, _SPENT, _LANDS_AT = (goals.word(SKILLUP, "skillup." + n) for n in ("health", "stat", "spent", "landsAt"))


def _inner(name):
    """The bot skillup:NAME plays (Bots.byName: the name after "skillup:")."""
    return name[len("skillup:"):]


def skillup(w, d, v, self, rec, name, master):
    """skillup:NAME: the bot NAME, spending a skill point first wherever it has one, alive, and its last
    spend has landed (its tick past the one that spend lands on, the tick it was given): on health or on strength, whichever
    it has spent fewer on, health first (World.spendSkillPoint's 0 and 1). The inner bot does not act
    on a spend; its words follow skillup's, and the master its name gives is the inner bot's."""
    n = len(SKILLUP)
    inner = _inner(name)
    a, inner_rec, _ = PARTS[core.bot_form(inner)](w, d, v, self, rec[n:], inner, master)
    health, stat, spent, lands_at = rec[_HEALTH], rec[_STAT], rec[_SPENT], rec[_LANDS_AT]
    landed = (spent == 0) | (v.tick > lands_at)
    goes = landed & (v.skill_points[self] > 0) & v.alive[self]
    on_health = health <= stat
    # Actions.spendFirst(actionTargets): World.actionTargets (step.action_targets), the economy's
    # first as the order block finds it (step.economy_first)
    first = step.economy_first(w, step.action_targets(w)) + w("Actions.ECON_SPEND")
    spend = first + jnp.where(on_health, 0, 1)
    paid = rec.at[_HEALTH].add(on_health.astype(I32)).at[_STAT].add((~on_health).astype(I32)).at[_SPENT].set(1).at[_LANDS_AT].set(v.tick)
    waits = ~landed & (v.skill_points[self] > 0) & v.alive[self]
    branch = _branch("skillup:", [(goes & on_health, "spend health"), (goes, "spend stat"), (waits, "waits to land")], "inner")
    return jnp.where(goes, spend, a).astype(I32), jnp.where(goes, paid, rec.at[n:].set(inner_rec)), branch


#: Each built-in bot by its form (core.bot_form of Bots.byName's names), the part that plays it.
PARTS = {"melee": melee, "hold": hold, "chase": chase, "flee": flee, "kite": kite, "kite:": kite,
         "capture": capture, "defend": defend, "flag": flag, "guard:": guard, "attack:": attack,
         "skillup:": skillup, "full:": fullbot.act, "play:": fullbot.act}

#: Each bot's own record words by its form, in the order the game claims them (a name claimed again
#: numbered, as Claims does: defend's select, then its melee's); a host compares a name's whole words
#: (words) with the export's layout for the slot before it reads the record by offset.
WORDS = {"melee": goals.WORDS["melee"], "hold": (), "chase": (), "flee": (),
         "kite": goals.WORDS["attack"], "kite:": goals.WORDS["attack"],
         "capture": (), "defend": DEFEND, "flag": (),
         "guard:": FIGHTER + goals.WORDS["melee"], "attack:": FIGHTER + goals.WORDS["melee"],
         "skillup:": SKILLUP, "full:": fullbot.WORDS, "play:": fullbot.WORDS}


#: The forms whose name gives a slot and nothing else, the character the bot fights for
MASTERED = ("guard:", "attack:")
#: The master of a bot whose name gives none
NO_MASTER = -1


def body_of(name):
    """A bot's name as (its body, its master): the body is the name without the slot it names
    ("attack:3" is "attack:" and 3, "skillup:attack:3" is "skillup:attack:" and 3), the master that
    slot (Policies.slot), and any other name whole, with NO_MASTER. The one owner of which bots share
    a program: those of one body differ in their slot and their master alone, both data
    (env.split groups by it)."""
    form = core.bot_form(name)
    if form in MASTERED and name != form:
        return form, int(name[len(form):])
    if form == "skillup:":
        body, master = body_of(_inner(name))
        return form + body, master
    return name, NO_MASTER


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


def sighted(name):
    """Whether a bot, or the bot skillup plays, is a full bot (core.is_full_bot): it is told what a
    player's screen shows and no more, so its actor reads the tick's facts (reads), which hold that,
    and it asks the state about itself (view.Own)."""
    return any(core.is_full_bot(form) for form in core.bot_forms(name))


def reads(name):
    """What a bot's actor reads of a tick past its sight (env.actor's reads), by its name."""
    return ("facts",) if sighted(name) else ()


def decide(w, d, state, sees, frame_skip, name, slots, masters, recs, facts=None):
    """The decisions of the bot of body `name` (body_of) for its slots on a tick (slots [n], the
    master of each masters [n], their records recs [n, words]),
    from the state before it and that tick's sight: their world actions [n], records after it
    [n, words] and branches [n] (BRANCHES). The view is the environment's (deciding
    every frame skip), the one a bot of the environment's rate reads, made once for every
    slot (decided)."""
    actions, recs, branches = decided(w, d, state, view.of_world(w, d, state, sees, frame_skip),
                                      name, slots, masters, recs, facts)
    # A bot that finishes (DONE) does nothing that tick (Policy.onTick)
    actions = jnp.where(actions == w("Policy.DONE"), w("Actions.NOOP"), actions)
    return jnp.asarray(actions, jnp.int32), recs, branches


def decided(w, d, state, v, name, slots, masters, recs, facts=None):
    """decide at a view v of the state made by the caller, its action as the part gives it: the part
    mapped over the slots and their masters, one body however many play it. A name that still gives
    a slot is refused, since the slot read is masters' alone. A sighted bot's view is what its slot is
    told (view.observed, by the masks and the flags facts holds for the full bots, encode.Facts), with
    the slot's own answers in it (view.own_of)."""
    if body_of(name)[0] != name:
        raise core.Refused("%s names a slot: a bot is asked by its body, its master beside it (body_of)" % name)
    part = PARTS[core.bot_form(name)]
    slots, masters = jnp.asarray(slots, jnp.int32), jnp.asarray(masters, jnp.int32)
    if sighted(name):
        reveals = facts.bots[slots]
        flags = None if facts.bot_flags is None else facts.bot_flags[slots]

        def one(me, master, rec, own, reveal, known):
            return part(w, d, view.observed(w, v, me, reveal, known)._replace(own=own), me, rec, name, master)
        return jax.vmap(one)(slots, masters, recs, view.own_of(w, d, state, slots, reveals), reveals, flags)
    return jax.vmap(lambda me, master, rec: part(w, d, v, me, rec, name, master))(slots, masters, recs)


def act(w, d, state, sees, frame_skip, name, slots, masters, recs, facts=None):
    """decide's world actions and records, the branches dropped: the environment's door, whose
    programs JAX makes without them."""
    actions, recs, _ = decide(w, d, state, sees, frame_skip, name, slots, masters, recs, facts)
    return actions, recs
