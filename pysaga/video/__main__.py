"""python -m pysaga.video clips.json -o video.mp4 [--size 1280x720] [--fps 30] [--crf 23] [--weather round] [--no-sound] [--no-intro] [--no-end] [--names]

clips.json is a list of clips, or an object with a list "clips" and make()'s options; each clip names
its replay (found beside the file where the path is not absolute), and its episode, follow, start
and end, or auto, and caption. An option given here wins over the file's."""

import argparse
import sys

from . import make, read


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m pysaga.video", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", help="the video file: its clips and options")
    ap.add_argument("-o", "--out", required=True, help="the MP4 to write")
    ap.add_argument("--size", help="WIDTHxHEIGHT (1280x720 unless the file names one)")
    ap.add_argument("--fps", type=int)
    ap.add_argument("--crf", type=int, help="the picture's quality, 0 to 51: lower is better and larger (23 unless the file names one)")
    ap.add_argument("--weather", help="round, as a player saw it, or one kind held: cloudy, fog, rain, thunder or snow (none unless the file names one)")
    for name in ("sound", "intro", "end", "names"):
        ap.add_argument("--" + name, dest=name, action="store_true", default=None)
        ap.add_argument("--no-" + name, dest=name, action="store_false")
    ap.add_argument("--no-limit", action="store_true", help="make a video longer than the limit")
    args = ap.parse_args(argv)
    try:
        clips, options = read(args.clips)
        for name in ("size", "fps", "crf", "weather", "sound", "intro", "end", "names"):
            if getattr(args, name) is not None:
                options[name] = getattr(args, name)
        if args.no_limit:
            options["limit"] = None
        result = make(clips, args.out, **options)
    except (ValueError, RuntimeError) as e:
        sys.exit("video: %s" % e)
    print("video: wrote %s, %d x %d, %.1f s" % (result["path"], result["size"][0], result["size"][1], result["seconds"]))


if __name__ == "__main__":
    main()
