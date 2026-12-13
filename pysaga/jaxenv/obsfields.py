"""The field part of every observation block and of the critic's state, as pairs of whole numbers.

Generated from the game's table of state fields, which decides for each field whether and how an
agent observes it: never edited by hand. Each writer gives a list of pairs (pairs.py) in the
observation's order, for every character at once: own() and state() an array a character, and
other() an array [observer, target], each run of one reveal group zeroed where the observer's
reveal mask withholds it. k, a static part (core.Static), called with a name gives the build's constant.
"""
from . import pairs, places


def own(k, st):
    """The agent's own block: its fields, ungated."""
    return [
        pairs.whole(st["alive"]),
        pairs.share(st["health"], st["maxHealth"]),
        pairs.share(st["strength"], st["maxStrength"]),
        pairs.share(st["intelligence"], st["maxIntelligence"]),
        pairs.put(pairs.pixel(k, st["posX"]), k("ObsLayout.POSITION_SCALE")),
        pairs.put(pairs.pixel(k, st["posY"]), k("ObsLayout.POSITION_SCALE")),
        pairs.put(st["facing"], k("Directions.COUNT")),
        pairs.flag(st["moveDir"] != k("Directions.NONE")),
        pairs.capped(st["abCooldown"], 5000),
        pairs.flag(st["lockTicks"] > 0),
        pairs.capped(st["level"], 20),
        pairs.capped(st["kills"], 5),
        pairs.capped(st["deaths"], 5),
        pairs.capped(st["score"], 20),
        pairs.capped(st["npcKills"], 5),
        pairs.flag(st["type"] == k("Combat.TYPE_WARRIOR")),
        pairs.flag(st["type"] == k("Combat.TYPE_MAGICIAN")),
        pairs.flag(st["category"] == 0),
        pairs.flag(st["category"] == 1),
        pairs.flag(st["category"] == 2),
        pairs.flag(st["category"] == 3),
        pairs.flag(st["category"] == 4),
        pairs.clamped(st["kind"], 1),
        pairs.flag(st["npcMega"] > 0),
        pairs.clamped(st["resistance"], 100),
        pairs.capped(st["speed"], 200),
        pairs.capped(st["kbRemaining"], 200),
        pairs.whole(st["visible"]),
        pairs.flag(st["reflect"] > 0),
        pairs.flag(st["retalKind"] == 1),
        pairs.flag(st["retalKind"] == 2),
        pairs.flag(st["selectedSlot"] == 0),
        pairs.flag(st["selectedSlot"] == 1),
        pairs.flag(st["selectedSlot"] == 2),
        pairs.flag(st["selectedSlot"] == 3),
        pairs.flag(st["selectedSlot"] == 4),
        pairs.flag(st["selectedSlot"] == 5),
        pairs.flag(st["selectedSlot"] == 6),
        pairs.flag(st["selectedSlot"] == 7),
        pairs.flag(st["selectedSlot"] == 8),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 0]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 0]), k("ObsLayout.SPELL_PLACES")),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 1]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 1]), k("ObsLayout.SPELL_PLACES")),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 2]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 2]), k("ObsLayout.SPELL_PLACES")),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 3]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 3]), k("ObsLayout.SPELL_PLACES")),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 4]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 4]), k("ObsLayout.SPELL_PLACES")),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 5]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 5]), k("ObsLayout.SPELL_PLACES")),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 6]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 6]), k("ObsLayout.SPELL_PLACES")),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 7]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 7]), k("ObsLayout.SPELL_PLACES")),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 8]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 8]), k("ObsLayout.SPELL_PLACES")),
    ]


def other(k, st, sees, carrying, reveal):
    """Another character's block, after its known flags: [observer, target]. sees is the line of
    sight between the two, carrying whether the target carries a flag, reveal the observer's mask.
    """
    out = []
    out += pairs.gated((reveal & k("ObsLayout.POSITION")) != 0, [
        pairs.put(pairs.pixel(k, st["posX"][None, :]) - pairs.pixel(k, st["posX"][:, None]), k("ObsLayout.POSITION_SCALE")),
        pairs.put(pairs.pixel(k, st["posY"][None, :]) - pairs.pixel(k, st["posY"][:, None]), k("ObsLayout.POSITION_SCALE")),
        pairs.flag(sees),
    ])
    out += pairs.gated((reveal & k("ObsLayout.HEALTH")) != 0, [
        pairs.share(st["health"][None, :], st["maxHealth"][None, :]),
        pairs.whole(st["alive"][None, :]),
    ])
    out += pairs.gated((reveal & k("ObsLayout.IDENTITY")) != 0, [
        pairs.flag(st["team"][None, :] == st["team"][:, None]),
        pairs.flag(st["type"][None, :] == k("Combat.TYPE_WARRIOR")),
        pairs.flag(st["type"][None, :] == k("Combat.TYPE_MAGICIAN")),
        pairs.flag(st["category"][None, :] == 0),
        pairs.flag(st["category"][None, :] == 1),
        pairs.flag(st["category"][None, :] == 2),
        pairs.flag(st["category"][None, :] == 3),
        pairs.flag(st["category"][None, :] == 4),
        pairs.clamped(st["kind"][None, :], 1),
        pairs.flag(st["npcMega"][None, :] > 0),
    ])
    out += pairs.gated((reveal & k("ObsLayout.STATUS")) != 0, [
        pairs.flag(st["reflect"][None, :] > 0),
        pairs.flag(st["retalKind"][None, :] == 1),
        pairs.flag(st["retalKind"][None, :] == 2),
        pairs.flag(st["lockTicks"][None, :] > 0),
        pairs.put(st["facing"][None, :], k("Directions.COUNT")),
        pairs.flag(carrying[None, :]),
    ])
    return out


def state(k, st):
    """The critic's state: each character's fields, ungated and placed absolutely."""
    return [
        pairs.put(pairs.pixel(k, st["posX"]), k("ObsLayout.POSITION_SCALE")),
        pairs.put(pairs.pixel(k, st["posY"]), k("ObsLayout.POSITION_SCALE")),
        pairs.share(st["health"], st["maxHealth"]),
        pairs.share(st["strength"], st["maxStrength"]),
        pairs.share(st["intelligence"], st["maxIntelligence"]),
        pairs.whole(st["team"]),
        pairs.flag(st["type"] == k("Combat.TYPE_WARRIOR")),
        pairs.flag(st["type"] == k("Combat.TYPE_MAGICIAN")),
        pairs.whole(st["alive"]),
        pairs.capped(st["abCooldown"], 5000),
        pairs.flag(st["category"] == 0),
        pairs.flag(st["category"] == 1),
        pairs.flag(st["category"] == 2),
        pairs.flag(st["category"] == 3),
        pairs.flag(st["category"] == 4),
        pairs.clamped(st["kind"], 1),
        pairs.flag(st["npcMega"] > 0),
        pairs.flag(st["reflect"] > 0),
        pairs.flag(st["retalKind"] == 1),
        pairs.flag(st["retalKind"] == 2),
        pairs.whole(st["visible"]),
        pairs.flag(st["lockTicks"] > 0),
        pairs.capped(st["kbRemaining"], 200),
        pairs.put(st["facing"], k("Directions.COUNT")),
        pairs.flag(st["selectedSlot"] == 0),
        pairs.flag(st["selectedSlot"] == 1),
        pairs.flag(st["selectedSlot"] == 2),
        pairs.flag(st["selectedSlot"] == 3),
        pairs.flag(st["selectedSlot"] == 4),
        pairs.flag(st["selectedSlot"] == 5),
        pairs.flag(st["selectedSlot"] == 6),
        pairs.flag(st["selectedSlot"] == 7),
        pairs.flag(st["selectedSlot"] == 8),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 0]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 0]), k("ObsLayout.SPELL_PLACES")),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 1]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 1]), k("ObsLayout.SPELL_PLACES")),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 2]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 2]), k("ObsLayout.SPELL_PLACES")),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 3]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 3]), k("ObsLayout.SPELL_PLACES")),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 4]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 4]), k("ObsLayout.SPELL_PLACES")),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 5]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 5]), k("ObsLayout.SPELL_PLACES")),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 6]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 6]), k("ObsLayout.SPELL_PLACES")),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 7]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 7]), k("ObsLayout.SPELL_PLACES")),
        pairs.put(places.row_of(k, places.held(k.world, st, "hotbar")[:, 8]), k("ObsLayout.SPELL_ROWS")),
        pairs.put(places.tier_of(k, places.held(k.world, st, "hotbar")[:, 8]), k("ObsLayout.SPELL_PLACES")),
    ]
