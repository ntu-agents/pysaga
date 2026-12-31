"""The names of the numbers of an observation across its versions.

Generated from the game's table of state fields, never edited by hand. A file keeps the names of
the version it was written under; now() gives the name the same number has in this one.
"""

#: {the name an earlier version had: the name the same number has now}, without its block
RENAMED = {"known:identity": "known:figure"}


def now(field):
    """The name of a field in this version, from the name a file of any version has for it, its block
    before it or not ("a1:known:health")."""
    for was, name in RENAMED.items():
        if field == was or field.endswith(":" + was):
            return field[:len(field) - len(was)] + name
    return field
