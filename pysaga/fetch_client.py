"""Fetches the game's client, which the game look (pysaga.frames.GameLook) draws its frames with.

    python -m pysaga.fetch_client                      the latest release
    python -m pysaga.fetch_client --version <version>  that release

The jar comes from the game's downloads repository's releases, over HTTPS, into pysaga's own
folder (client_jar() names it), and is written whole: to a temporary name first, then renamed, so
a download cut short is never a jar that runs. This is the only place pysaga reaches the network,
and only when it is run: the game look never fetches by itself.

Which client fits this pysaga is the render's handshake's to say, not a version number: the client
refuses a pysaga whose state schema or game content is not its own, and says both remedies
(upgrade pysaga, or fetch another client version).
"""
import argparse
import os
import sys
import tempfile
import urllib.error
import urllib.request

from . import bridge

#: The downloads repository's releases.
RELEASES = "https://github.com/saga-online/saga-online-client/releases"


def jar_name():
    """The client's file name, as the downloads repository's releases name it: the wheel's record
    of the game's own (written when the wheel is made), never a copy here."""
    with open(os.path.join(str(bridge._DATA), "CLIENTJAR"), encoding="utf-8") as f:
        return f.read().strip()


def client_jar():
    """Where the fetched client is (whether or not it was fetched yet)."""
    return os.path.join(bridge.home(), "pysaga", "client", jar_name())


def url_of(version=None):
    """The client's address: the latest release's, or the release `version`'s (as 0.3.2684)."""
    if version is None:
        return "%s/latest/download/%s" % (RELEASES, jar_name())
    v = str(version)
    if v.startswith("v"):
        v = v[1:]
    return "%s/download/v%s/%s" % (RELEASES, v, jar_name())


def fetch(version=None, opener=urllib.request.urlopen, out=None):
    """Downloads the client into client_jar() (or `out`), whole or not at all; returns the path."""
    path = out or client_jar()
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    url = url_of(version)
    handle, part = tempfile.mkstemp(prefix=".client-", suffix=".part", dir=folder)
    try:
        with os.fdopen(handle, "wb") as f:
            try:
                with opener(url, timeout=60) as answer:
                    while True:
                        chunk = answer.read(1 << 16)
                        if not chunk:
                            break
                        f.write(chunk)
            except urllib.error.HTTPError as ex:
                if ex.code == 404:
                    raise RuntimeError("no client released as %s (%s)" % (version or "the latest", url))
                raise
        if os.path.getsize(part) == 0:
            raise RuntimeError("the client downloaded from %s is empty" % url)
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)
    return path


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m pysaga.fetch_client", description=__doc__.split("\n\n")[0])
    p.add_argument("--version", help="a release, as 0.3.2684 (the latest where not given)")
    a = p.parse_args(argv)
    if not bridge.installed():
        print("This pysaga runs from a checkout, whose game look draws with the checkout's own classes: "
              "nothing to fetch (a client is fetched for an installed pysaga).")
        return 0
    path = fetch(a.version)
    print("The client (%s) is in %s" % (a.version or "the latest release", path))
    return 0


if __name__ == "__main__":
    sys.exit(main())
