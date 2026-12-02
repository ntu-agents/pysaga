#!/usr/bin/env python3
"""Set an EPyMARL checkout up for Saga Online, or check one that is.

    python -m pysaga.epymarl <checkout> [--url URL]
    python -m pysaga.epymarl <checkout> --check
    python -m pysaga.epymarl --needs

Clones EPyMARL into <checkout> if nothing is there, and registers the environment, the
vectorised runner and the saga PPO learner there BY IMPORT: lines in src/envs/__init__.py,
src/runners/__init__.py and src/learners/__init__.py import them from this package, so none is ever copied into
the checkout -- a copy goes stale without a word (the runner in a checkout once lagged
the repository's by a change, and a run used the old one while every test of the new
one passed). The one file EPyMARL needs as a file, src/config/envs/saga.yaml (sacred
reads the folder), is written with a first line naming this package's build;
--check says whether it still matches the installed package, and running again
rewrites it. Every step is safe to run again.

A checkout set up by the older tools/epymarl_setup.py -- links into the repository and
blocks importing them -- is moved over to this.
"""
import argparse
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "https://github.com/uoe-agents/epymarl.git"
# The EPyMARL a new checkout is cloned at: a commit, not the head, so an upstream change to a line this
# installer edits (the smaclite import, the registries) stops no set-up unannounced. Moved by hand to a
# later commit once the Mac's ./run-local.sh epymarl-smoke and the Windows job's run pass on it (build-run.md,
# *EPyMARL fixed its own folder names*). With --url (a fork) the head is cloned unless --ref names one.
REF = "d905e55941786f7541b47cfd417ec01974567486"

MARK = "# -- Saga Online (python -m pysaga.epymarl) --"
OLDMARK = "# -- Saga Online (tools/epymarl_setup.py) --"

ENVS = MARK + '''
from pysaga.epymarl.saga_wrapper import SagaWrapper


def saga_fn(**kwargs) -> MultiAgentEnv:
    return SagaWrapper(**kwargs)


REGISTRY["saga"] = saga_fn
'''

RUNNERS = MARK + '''
from pysaga.epymarl.vec_runner import VecRunner

REGISTRY["vec"] = VecRunner
'''

LEARNERS = MARK + '''
from pysaga.epymarl.saga_learner import SagaPPOLearner

REGISTRY["saga_ppo_learner"] = SagaPPOLearner
'''

# Left by the older setup: links to the repository's copies of the two modules
OLDLINKS = ["src/envs/saga_wrapper.py", "src/runners/vec_runner.py"]

YAML = "src/config/envs/saga.yaml"

# EPyMARL imports smaclite eagerly, so its envs package fails to import without
# smaclite installed, whichever environment is asked for. Imported where it is used.
SMAC_EAGER = "from .smaclite_wrapper import SMACliteWrapper\n"
SMAC_USE = "    return SMACliteWrapper(**kwargs)\n"
SMAC_LAZY = "    from .smaclite_wrapper import SMACliteWrapper\n" + SMAC_USE

# EPyMARL names a run's folders by its map and the time, and Windows refuses ":" in a name. EPyMARL
# fixed it itself (uoe-agents/epymarl pull request 100, d905e559: utils.logging.safe_filename on the run's
# token and sacred's map folder), so the rule is EPyMARL's and this package keeps none. A checkout from
# before the fix is said, and refused on Windows, where its first model save fails; elsewhere it runs.
FIXED = "safe_filename"
FIXED_IN = ("src/run.py", "src/main.py")

# Lines an unreleased pysaga patched into src/run.py and src/main.py (2026-12-02, before EPyMARL's own fix),
# importing a function this package no longer has: put back as EPyMARL wrote them, said
_LEGAL = "    from pysaga.epymarl import legal_name  # Saga Online: a folder name legal on every system\n"
UNPATCH = [
    ("src/run.py", _LEGAL + """    unique_token = (
        f"{_config['name']}_seed{_config['seed']}_{legal_name(map_name)}_{legal_name(datetime.datetime.now())}"
    )
""", """    unique_token = (
        f"{_config['name']}_seed{_config['seed']}_{map_name}_{datetime.datetime.now()}"
    )
"""),
    ("src/main.py", _LEGAL + """    file_obs_path = os.path.join(
        results_path, f"sacred/{config_dict['name']}/{legal_name(map_name)}"
    )
""", """    file_obs_path = os.path.join(
        results_path, f"sacred/{config_dict['name']}/{map_name}"
    )
"""),
]


def read(path):
    """A file of the checkout, UTF-8, its lines LF in memory whatever they are on disk: Git for Windows
    clones with core.autocrlf true, so a student's EPyMARL is CRLF, and every pattern here is LF."""
    with open(path, encoding="utf-8") as f:
        return f.read()


def write(path, text):
    """A file of the checkout written UTF-8 and LF, never the platform's CRLF."""
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


# What a run in EPyMARL imports, and the pip spec that brings it: THE ONE TABLE. --needs prints its
# specs, the advice at the end of a set-up is made from it, and the public docs' pip line is held to it
# (check_epymarl_installer). sacred imports pkg_resources, which setuptools 81 and later no longer have.
NEEDS = [("torch", "torch"), ("sacred", "sacred"), ("yaml", "PyYAML"), ("jpype", "jpype1"),
         ("pkg_resources", "setuptools<81"), ("gymnasium", "gymnasium")]


def quoted(spec):
    """A spec as every shell takes it: one holding < > = ! or ~ in double quotes."""
    return '"%s"' % spec if any(c in spec for c in "<>=!~") else spec


def say(done, what):
    print("  %-8s %s" % ("did" if done else "ok", what))


def build():
    from pysaga import bridge
    return bridge.build()


def yaml_text():
    """saga.yaml as this package writes it: a first line naming the build."""
    body = read(os.path.join(HERE, "saga.yaml"))
    return ("# Written by python -m pysaga.epymarl for pysaga build %s; run it again after "
            "upgrading pysaga.\n" % build()) + body


def write_yaml(checkout):
    target = os.path.join(checkout, YAML)
    want = yaml_text()
    if os.path.islink(target):
        os.remove(target)                     # the older setup's link
    elif os.path.isfile(target) and read(target) == want:
        return say(False, "%s is this build's" % YAML)
    write(target, want)
    say(True, "wrote %s" % YAML)


def drop_old_links(checkout):
    for rel in OLDLINKS:
        target = os.path.join(checkout, rel)
        if os.path.islink(target):
            os.remove(target)
            say(True, "removed the older setup's link %s" % rel)


def register(path, text, what):
    body = read(path)
    if OLDMARK in body:
        # The older block was appended: it runs from its mark to the end of the file
        body = body[:body.index(OLDMARK)].rstrip("\n") + "\n"
        write(path, body)
        say(True, "removed the older registration from %s" % "/".join(path.replace(os.sep, "/").split("/")[-3:]))
    if MARK in body:
        return say(False, what)
    write(path, body.rstrip("\n") + "\n\n\n" + text)
    say(True, what)


def lazy_smaclite(path):
    body = read(path)
    # at the START of a line: the moved import holds the same words, indented
    if "\n" + SMAC_EAGER not in body:
        return say(False, "smaclite is imported where it is used")
    if SMAC_USE not in body:
        raise SystemExit("src/envs/__init__.py is not laid out as expected: cannot move the smaclite import")
    write(path, body.replace("\n" + SMAC_EAGER, "\n").replace(SMAC_USE, SMAC_LAZY))
    say(True, "moved the smaclite import into smaclite_fn")


def unpatch(checkout):
    """The folder-name lines an unreleased pysaga patched in, put back as EPyMARL wrote them, said."""
    for rel, patched, original in UNPATCH:
        path = os.path.join(checkout, rel)
        if os.path.isfile(path) and patched in read(path):
            write(path, read(path).replace(patched, original))
            say(True, "put back %s's folder-name lines an unreleased pysaga had patched" % rel)


def before_fix(checkout):
    """The files of a checkout from before EPyMARL's own folder-name fix, or none."""
    return [rel for rel in FIXED_IN if not os.path.isfile(os.path.join(checkout, rel)) or FIXED not in read(os.path.join(checkout, rel))]


def old_checkout_said(checkout):
    """A checkout from before EPyMARL's fix, said with the way on; True where a run cannot work (Windows)."""
    old = before_fix(checkout)
    if not old:
        return False
    print("  old      %s names a run's folders with characters Windows refuses (before EPyMARL's own fix, its "
          "pull request 100): update it, git -C %s pull" % (" and ".join(old), checkout))
    return os.name == "nt"


def check(checkout):
    """Whether the checkout is set up for this package; 0 when it is."""
    faults = []
    for rel in ("src/envs/__init__.py", "src/runners/__init__.py", "src/learners/__init__.py"):
        path = os.path.join(checkout, rel)
        if not os.path.isfile(path) or MARK not in read(path):
            faults.append("%s does not register Saga Online" % rel)
    if any(os.path.isfile(os.path.join(checkout, rel)) and patched in read(os.path.join(checkout, rel)) for rel, patched, _ in UNPATCH):
        faults.append("src/run.py or src/main.py holds an unreleased pysaga's folder-name lines")
    if old_checkout_said(checkout):
        faults.append("on Windows a checkout from before EPyMARL's folder-name fix cannot save a model")
    target = os.path.join(checkout, YAML)
    if not os.path.isfile(target) or os.path.islink(target):
        faults.append("%s is missing, or the older setup's link" % YAML)
    elif read(target) != yaml_text():
        m = re.search(r"build (\S+);", read(target).split("\n", 1)[0])
        if m and m.group(1) == build():
            faults.append("%s has been changed since it was written" % YAML)
        else:
            faults.append("%s is %s, and the installed pysaga is build %s"
                          % (YAML, ("build " + m.group(1)) if m else "not this package's", build()))
    for rel in OLDLINKS:
        if os.path.lexists(os.path.join(checkout, rel)):
            faults.append("%s is left from the older setup" % rel)
    for f in faults:
        print("  stale    " + f)
    if faults:
        print("\nRun  python -m pysaga.epymarl %s  to set it up again." % checkout)
        return 1
    say(False, "%s is set up for pysaga build %s" % (checkout, build()))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkout", nargs="?")
    ap.add_argument("--url", default=URL)
    ap.add_argument("--ref", help="the commit to clone at: %s for EPyMARL's own URL, the head for another" % REF[:8])
    ap.add_argument("--check", action="store_true", help="say whether the checkout matches this package; change nothing")
    ap.add_argument("--needs", action="store_true", help="print the pip specs a run needs, one a line, and nothing else")
    a = ap.parse_args()
    if a.needs:
        print("\n".join(spec for _, spec in NEEDS))
        return 0
    if not a.checkout:
        ap.error("the EPyMARL checkout is needed")
    checkout = os.path.abspath(os.path.expanduser(a.checkout))

    if a.check:
        if not os.path.isdir(os.path.join(checkout, "src")):
            raise SystemExit("%s is not an EPyMARL checkout" % checkout)
        return check(checkout)

    if not os.path.isdir(os.path.join(checkout, "src")):
        if os.path.exists(checkout) and os.listdir(checkout):
            raise SystemExit("%s exists and is not an EPyMARL checkout" % checkout)
        ref = a.ref or (REF if a.url == URL else None)
        subprocess.check_call(["git", "clone", "-q", a.url, checkout])
        if ref:
            subprocess.check_call(["git", "-C", checkout, "checkout", "-q", ref])
        say(True, "cloned %s%s" % (a.url, " at %s" % ref[:8] if ref else ""))
    else:
        say(False, "a checkout is at %s (taken as it is)" % checkout)

    unpatch(checkout)
    if old_checkout_said(checkout):
        raise SystemExit("A run there cannot save a model on Windows: update the checkout first.")
    drop_old_links(checkout)
    write_yaml(checkout)
    lazy_smaclite(os.path.join(checkout, "src/envs/__init__.py"))
    register(os.path.join(checkout, "src/envs/__init__.py"), ENVS, "the saga environment is registered")
    register(os.path.join(checkout, "src/runners/__init__.py"), RUNNERS, "the vec runner is registered")
    register(os.path.join(checkout, "src/learners/__init__.py"), LEARNERS, "the saga PPO learner is registered")

    # What a run needs, asked of the Python that will run it.
    missing = []
    for mod, spec in NEEDS:
        try:
            __import__(mod)
        except Exception:
            missing.append(quoted(spec))
    if missing:
        print("\nmissing in %s:\n    pip install %s" % (sys.executable, " ".join(missing)))
        return 1
    say(False, "every package a run imports is installed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
