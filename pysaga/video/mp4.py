"""The video encoded: the composed frames piped to ffmpeg as they come (H.264), then the joined
sound laid under them (AAC) in an MP4. ffmpeg is imageio-ffmpeg's (pip install pysaga[video]),
else the one the PATH finds. The frame and sample counts are known from the game's stream, so
nothing is probed afterwards."""

import os
import shutil
import subprocess


def ffmpeg():
    """The ffmpeg to run: imageio-ffmpeg's, else the PATH's; refused by name where neither is."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        found = shutil.which("ffmpeg")
        if found:
            return found
    raise RuntimeError("a video needs ffmpeg: pip install \"pysaga[video]\" (imageio-ffmpeg), or put ffmpeg on the PATH")


class Pictures(object):
    """The picture's encoder, a child of pysaga's one door (pysaga.children): write() takes each RGB
    frame of `size` in order; close() ends the stream and returns the path of the video it wrote (no
    sound). ffmpeg's own lines go to its log, said where it fails."""

    #: How long ffmpeg is given to finish its file once the last frame is sent, in seconds.
    FINISH = 300

    def __init__(self, path, size, fps, crf=18):
        from pysaga.children import Child
        self.path = path
        self.child = Child([ffmpeg(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                            "-s", "%dx%d" % size, "-framerate", str(fps), "-i", "-",
                            "-c:v", "libx264", "-preset", "medium", "-tune", "animation", "-crf", str(crf),
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", path])
        self.closed = False

    def write(self, img):
        self.child.write(img.tobytes())

    def close(self):
        self.closed = True
        status = self.child.close(grace=self.FINISH)
        if status != 0:
            raise RuntimeError("ffmpeg could not encode the picture (exit %d): %s" % (status, self.child.tail()))
        return self.path

    def kill(self):
        """Ends the encoder at once (a video given up)."""
        if not self.closed:
            self.closed = True
            self.child.kill()


def with_sound(picture, track, rate, out, work):
    """The video `out`: the encoded picture with the sound (float32 (n, 2)) laid under it, the raw
    sound written in the work folder `work`."""
    raw = os.path.join(work, "sound.f32")
    try:
        track.astype("<f4").tofile(raw)
        cmd = [ffmpeg(), "-loglevel", "error", "-y", "-i", picture, "-f", "f32le", "-ar", str(rate), "-ac", "2", "-i", raw,
               "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", out]
        if subprocess.run(cmd).returncode != 0:
            raise RuntimeError("ffmpeg could not lay the sound under the picture")
    finally:
        if os.path.exists(raw):
            os.remove(raw)
    return out
