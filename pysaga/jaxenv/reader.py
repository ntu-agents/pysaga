"""The game's export and trace files, read on the host with numpy alone.

Both files are zips of a JSON and one .npy array a member: the export (`.sagax`), which holds a
scenario's settings, tables, map and starts, and the trace (`.sagat`), which holds what the game
did step by step. Every array is listed in the JSON by name, with its member's file, its type and
its shape, and is refused when it is not what the list says.

A field of the world's state is stored in its Java type, and the state is described by its
schema rows (name, type, kind, length, initial). Here each field takes its shape in the record
the JAX core computes on: a scalar (), a field per character (capacity,), a strided one
(capacity, stride), a fixed one (length,), a field per pool row (pool,). Bytes, shorts and ints
become 32-bit ints. The four 64-bit fields are mapped by name and no other is taken:

- `tick`: a 32-bit int; a round past 2^31 - 1 ticks is refused;
- `seed`: its two 32-bit words, `seed_low` and `seed_high`, as the draws are keyed;
- `abHitMask`: a flag a character for each pool row, (pool, capacity), bit c for character c;
- `overrun`: Monster Attack's latch, the tick after the death that used the budget up, or 0: a
  32-bit int as the tick is (core.Export keeps it in a Monster Attack world's record alone).

This is the package's one module that reads 64-bit numbers, and it never runs under jit: the
source check holds that it imports no jax.
"""
import hashlib
import json
import zipfile

import numpy as np

#: The type names the files use, and numpy's types for them (little-endian).
DTYPES = {"u8": np.dtype("<u1"), "i8": np.dtype("<i1"), "i16": np.dtype("<i2"), "i32": np.dtype("<i4"),
          "u32": np.dtype("<u4"), "i64": np.dtype("<i8"), "f32": np.dtype("<f4")}

#: The state's Java types read as 32-bit ints.
NARROW = ("byte", "short", "int")

#: The 64-bit fields, mapped by name; any other is refused.
WIDE = ("tick", "seed", "abHitMask", "overrun")

#: The record's fields one mode's step alone writes, each with the modes whose record holds it and the
#: value a world of every other mode holds, which the game never moves there (overrun: World writes it
#: under Monster Attack alone). The one table of them: core.Export leaves such a field out of the
#: layout where the scenario's mode is not among its modes, statehash hashes its absent value where a
#: state holds none, and world_test holds the game's own state to that value where the layout lacks it.
BY_MODE = {"overrun": (("ma",), 0)}

#: The largest tick the core counts in 32 bits.
TICK_MOST = 2 ** 31 - 1


class FileRefused(ValueError):
    """A file the JAX core does not take, and why."""


class Reserved(FileRefused):
    """A file refused for a place its format reserves that no reader takes yet (TRACE_RESERVED, and
    core.PLACES_RESERVED as core.Reserved): the one refusal a listing of the corpus sets apart
    rather than stops on (tools/jax/corpus.traces), any other being a fault."""


class Archive:
    """A file read: its JSON as `meta`, and its arrays by name, each read when first asked."""

    def __init__(self, path, json_name):
        self.path = path
        self._zip = zipfile.ZipFile(path)
        names = set(self._zip.namelist())
        if json_name not in names:
            raise FileRefused("%s holds no %s" % (path, json_name))
        self.meta = json.loads(self._zip.read(json_name).decode("utf-8"))
        self.listed = self.meta.get("arrays")
        if not isinstance(self.listed, dict):
            raise FileRefused("%s: %s lists no arrays" % (path, json_name))
        for name, entry in self.listed.items():
            if entry.get("file") not in names:
                raise FileRefused("%s: the array %s names %s, which the file does not hold" % (path, name, entry.get("file")))
            if entry.get("dtype") not in DTYPES:
                raise FileRefused("%s: the array %s is of type %s, which no reader takes" % (path, name, entry.get("dtype")))
        self._read = {}

    def __contains__(self, name):
        return name in self.listed

    def array(self, name):
        """The array named, as its list says it is: else refused."""
        if name not in self.listed:
            raise FileRefused("%s holds no array %s" % (self.path, name))
        if name not in self._read:
            entry = self.listed[name]
            with self._zip.open(entry["file"]) as f:
                a = np.load(f, allow_pickle=False)
            want_type, want_shape = DTYPES[entry["dtype"]], tuple(entry.get("shape", ()))
            if a.dtype.newbyteorder("<") != want_type or a.shape != want_shape:
                raise FileRefused("%s: the array %s is %s %s, listed as %s %s" % (
                    self.path, name, a.dtype, a.shape, entry["dtype"], list(want_shape)))
            self._read[name] = a.astype(want_type, copy=False)
        return self._read[name]

    def close(self):
        self._zip.close()


def open_export(path):
    """An export file, its hash checked: the hash is the SHA-256 of its inputs' string as it stands."""
    a = Archive(path, "export.json")
    inputs, stated = a.meta.get("inputs"), a.meta.get("hash")
    if not isinstance(inputs, str) or not isinstance(stated, str):
        raise FileRefused("%s: an export carries its inputs as a string and their hash" % path)
    found = hashlib.sha256(inputs.encode("utf-8")).hexdigest()
    if found != stated.lower():
        raise FileRefused("%s: its inputs hash to %s, not to the %s it states" % (path, found, stated))
    return a


#: The trace's format this reader reads (the trace's writer's FORMAT): 2 holds each tick's state hash
#: by group. A trace of another is refused, never read by the wrong columns.
TRACE_FORMAT = 2

#: The columns format 2 reserves for what the work raised it for and has not yet written, by their
#: names' beginnings and what they are for: a trace holding one is refused by name until a reader
#: takes it (the work that reads it takes its line out).
TRACE_RESERVED = {}


def open_trace(path):
    """A trace file, of TRACE_FORMAT."""
    a = Archive(path, "trace.json")
    if a.meta.get("format") != TRACE_FORMAT:
        raise FileRefused("%s: a trace of format %r, where this reader reads %d" % (path, a.meta.get("format"), TRACE_FORMAT))
    for name in a.meta.get("arrays") or {}:
        for head, what in TRACE_RESERVED.items():
            if name.startswith(head):
                raise Reserved("%s holds %s, reserved in format %d for %s, which no reader takes yet"
                                  % (path, name, TRACE_FORMAT, what))
    return a


def length_of(row, capacity, pool):
    """A field's length in the files, as the game lays it out."""
    kind = row["kind"]
    if kind == "scalar":
        return 1
    if kind == "character":
        return capacity
    if kind == "strided":
        return capacity * int(row["length"])
    if kind == "fixed":
        return int(row["length"])
    if kind == "pool":
        return pool
    raise FileRefused("the field %s is of kind %s, which no reader takes" % (row.get("name"), kind))


def layout(schema, capacity, pool):
    """The record's fields: {name: (Java type, shape, numpy type)}, in the state's order."""
    out = {}
    for row in schema:
        name, jtype, kind = row["name"], row["type"], row["kind"]
        if jtype == "long":
            if name not in WIDE:
                raise FileRefused("%s is a 64-bit field the JAX core does not map" % name)
            if name == "tick":
                out["tick"] = ("int", (), np.dtype("<i4"))
            elif name == "seed":
                out["seed_low"] = ("word", (), np.dtype("<u4"))
                out["seed_high"] = ("word", (), np.dtype("<u4"))
            elif name == "abHitMask":
                out["abHitMask"] = ("flag", (pool, capacity), np.dtype(bool))
            elif name == "overrun":
                out["overrun"] = ("int", (), np.dtype("<i4"))
            continue
        if jtype not in NARROW:
            raise FileRefused("%s is of type %s, which the JAX core does not hold" % (name, jtype))
        shape = {"scalar": (), "character": (capacity,), "strided": (capacity, int(row.get("length", 0))),
                 "fixed": (int(row.get("length", 0)),), "pool": (pool,)}.get(kind)
        if shape is None:
            raise FileRefused("the field %s is of kind %s, which no reader takes" % (name, kind))
        out[name] = (jtype, shape, np.dtype("<i4"))
    return out


def _wide(name, values, capacity, where):
    """The 64-bit field's values in the record's forms, by name."""
    v = np.ascontiguousarray(values, dtype=np.dtype("<i8"))
    if name == "tick":
        if v.size and (v.min() < 0 or v.max() > TICK_MOST):
            raise FileRefused("%s: a tick of %d is past what the JAX core counts" % (where, int(v.max())))
        return {"tick": v.astype(np.dtype("<i4"))}
    if name == "seed":
        words = v.view(np.dtype("<u4")).reshape(v.shape + (2,))
        return {"seed_low": words[..., 0].copy(), "seed_high": words[..., 1].copy()}
    if name == "abHitMask":
        bits = np.unpackbits(v.view(np.uint8).reshape(v.shape + (8,)), axis=-1, bitorder="little")
        if np.any(bits[..., capacity:]):
            # The flags hold the characters' bits alone; a bit past them would be lost, and the
            # state's hash, which mixes the whole long, would differ with nothing said
            raise FileRefused("%s: abHitMask holds a bit at or past the capacity (%d)" % (where, capacity))
        return {"abHitMask": bits[..., :capacity].astype(bool)}
    if name == "overrun":
        if v.size and (v.min() < 0 or v.max() > TICK_MOST):
            raise FileRefused("%s: an overrun at tick %d is past what the JAX core counts" % (where, int(v.max())))
        return {"overrun": v.astype(np.dtype("<i4"))}
    raise FileRefused("%s is a 64-bit field the JAX core does not map" % name)


def state(schema, capacity, pool, source, prefix, where=None):
    """The state's fields read from `source` (an Archive) under `prefix` + field name, each in the
    record's shape after the leading axes the array has (ticks, worlds, entries), as numpy arrays."""
    out = {}
    where = where or getattr(source, "path", "the file")
    for row in schema:
        name = row["name"]
        a = source.array(prefix + name)
        n = length_of(row, capacity, pool)
        if a.ndim == 0 or a.shape[-1] != n:
            raise FileRefused("%s: %s%s has %s, where a field of %d values was expected" % (where, prefix, name, a.shape, n))
        lead = a.shape[:-1]
        if row["type"] == "long":
            got = _wide(name, a, capacity, where)
            if name in ("tick", "seed", "overrun"):
                got = {k: v.reshape(lead) for k, v in got.items()}
            out.update(got)
            continue
        if row["type"] not in NARROW:
            raise FileRefused("%s is of type %s, which the JAX core does not hold" % (name, row["type"]))
        kind = row["kind"]
        if kind == "scalar":
            shaped = a.reshape(lead)
        elif kind == "strided":
            shaped = a.reshape(lead + (capacity, int(row["length"])))
        else:
            shaped = a
        out[name] = shaped.astype(np.dtype("<i4"))
    return out


def memory(source, layout, prefix, where=None):
    """The memory record's words read from `source` (an Archive) under `prefix` (tick/memory/ or
    start/memory/) + slot, for each slot `layout` (the export's, core.read_memory) names words for:
    {slot: int32 array, its last axis the slot's words in the layout's order (a Record's names)}. A column the layout
    does not name, one it names and the source lacks, and one of another width are refused: the
    words are compared by name, never by an offset guessed."""
    where = where or getattr(source, "path", "the file")
    names = layout or ()
    held = {n[len(prefix):] for n in getattr(source, "listed", {}) if n.startswith(prefix)}
    want = {str(slot) for slot, words in enumerate(names) if words is not None}
    if held - want:
        raise FileRefused("%s holds %s%s, a slot whose memory layout names no record" % (where, prefix, sorted(held - want)[0]))
    out = {}
    for slot, record in enumerate(names):
        if record is None:
            continue
        a = source.array(prefix + str(slot))
        if a.ndim == 0 or a.shape[-1] != len(record.names):
            raise FileRefused("%s: %s%d has %s, where slot %d's record of %d words was expected"
                              % (where, prefix, slot, a.shape, slot, len(record.names)))
        out[slot] = a.astype(np.dtype("<i4"), copy=False)
    return out
