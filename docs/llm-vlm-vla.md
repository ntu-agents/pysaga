# Large models as players

pySaga lets a large model play a character. The model can be a language model (LLM), a
vision-language model (VLM) or a vision-language-action model (VLA), run on your own machine or
called through an API. Such a model
answers far more slowly than the game decides. A tick is 50 ms, and a character decides every
`frame_skip` ticks (4 by default, so every 200 ms). pySaga makes that delay part of the
experiment, measured and replayable.

## How time works

Each character a model plays is asked when it is free, which means it has no answer still to
come and, with `action_space="macro"`, it is at a decision point. The model gets the observation of that tick.
Its answer lands on the first decision at or after the tick it was asked on plus its latency.
Until then the character does its **fallback**, one of these:

| `fallback` | While the model thinks |
| --- | --- |
| `"continue"` (default) | the running macro runs on, or the last movement holds, and a decision point stays open for the answer |
| `"stop"` | the character stops once, then continues |
| a built-in bot's name (`"melee"`, `"kite"`, ...) | that bot plays the character (with the primitive actions only) |

The **clock** sets an answer's latency in one of three ways:

| `clock` | Latency |
| --- | --- |
| `"paused"` | none, as the world waits for every answer |
| `"fixed:<ms>"` | that many milliseconds for every answer, whatever the model took, which makes models comparable across machines and services |
| `"measured"` | as long as the model took, at the game's own speed |

Every clock replays exactly. An episode is the actions applied on each decision, and the
replay file holds them, so a replay needs no model. Under `"measured"`, several models on one
GPU slow each other down, and their measured latencies include that. A measured latency is
read when the runner next looks, so it can include up to a tick of the runner's own wait.

## Playing an episode

```python
from pysaga.models import ModelEnv, ModelRunner, Agent

env = ModelEnv(mode="duel", scripted={1: "kite"}, action_space="macro")

def play(obs):
    prompt = ("You play a character in a 2D action RPG.\n"
              f"{obs.summary}\n"
              f"Legal actions: {', '.join(obs.legal)}\n"
              f"A decision is {obs.budget['decision_ms']} ms of game time. Answer with one action.")
    return my_model(prompt)                  # the reply; obs.parse reads the action in it

runner = ModelRunner(env, {0: Agent(play, max_latency=5.0)}, clock="measured")
result = runner.run_episode(seed=7)
print(result.returns, result.winner, result.counts)
env.save_replay("model_episode.json")         # python -m pysaga.replay model_episode.json
```

`ModelEnv` takes every option `SagaEnv` takes. The slots `scripted` names are bots, and every
other slot is a model's, so `{0: ..., 2: ...}` plays two models on one team.

## What a model is given

An observation has these fields:

| Field | What it holds |
| --- | --- |
| `tick` | the world tick it shows |
| `since_last` | the ticks since this character's last observation (`None` for its first) |
| `vector`, `mask` | the reinforcement learning observation and action mask |
| `fields` | the same numbers by name |
| `summary` | the fields that are not zero, one `name: value` a line. An ability or an item is written as two numbers, which the reference explains ([Observations](rl-reference.md#3-observations)) |
| `legal` | the names of the actions the mask allows |
| `budget` | the tick length, the decision interval in ticks and ms, what an answer costs under this clock, and the last answer's latency |

`obs.parse(reply)` reads the action in a reply, given as an index, a legal action's name, or
exactly one legal name standing in the text. Anything else is no answer, so the character does
its fallback, and `result.counts` counts it. An answer the mask refuses when it lands is brought to the
legal action that does the same where there is one, and counted.

## Images

With `image=dict(...)`, an observation also carries the character's picture of the game.

```python
from pysaga.frames import FrameStack

env = ModelEnv(mode="tdm", team_size=2, scripted={1: "melee", 2: "melee", 3: "melee"},
               observability="los", image=dict(size=(448, 336), every=2))
stack = FrameStack(size=4, spacing=8)        # four frames, 8 ticks (two decisions) apart

def play(obs):
    stack.push(obs.frames)                    # every frame since the last question, with its tick
    images, ticks = stack.get()               # (n, 336, 448, 3), oldest first, and their ticks
    return my_vla(images, f"Legal actions: {', '.join(obs.legal)}")
```

| `image` option | What it sets |
| --- | --- |
| `look` | `"plain"` (the default), drawn by pysaga from the observation, or `"game"`, the game's own pictures (below) |
| `view` | the part of the game around the character, in the game's pixels, `(800, 600)` by default (as much as the game's own window shows) |
| `size` | the size of the image handed out, scaled by the nearest pixel, and the view's own size by default |
| `every` | keeps a frame every that many decisions between two questions, handed over with the next question; by default only the question's own frame is kept |
| `hud` | `True` lays the character's own HUD over the view, as a player's window shows it (game look only; below); `False` by default |
| `weather` | one kind of weather drawn over the view, `"cloudy"`, `"fog"`, `"rain"`, `"thunder"` or `"snow"` (game look only; below); `None`, no weather, by default |

`obs.image` is the frame of the observation's tick, a numpy array (height, width, 3) of bytes.
`obs.frames` lists `(tick, image)` for every frame kept since the character's last question,
in tick order, this one last. `FrameStack(size, spacing)` stacks them. It takes the latest
frame and then, `spacing` ticks before each frame taken, the latest frame at or before that
tick. It never pads. Where no frame fits a place (at the start of an episode, or when frames are
further apart than the spacing) it holds fewer, and `ticks` says which. Call `stack.clear()` when a new episode begins.

**What a plain frame shows.** The character is at the centre. The map is drawn by whether each
cell can be walked and seen through. Open ground is light, water and other ground that can be
seen across but not walked is blue, and walls are dark. The map's spawns, shops, bounce pads, teleports and
monster homes are marked, and what lies off the map is black. Over the map, the frame draws
the following, from the observation alone.

| Drawn | As |
| --- | --- |
| the character | a white square with a dark border, and its health bar |
| another character it can place | a square, blue for an ally, red for an enemy, brown for a monster and grey where it does not know which, with a health bar where it knows the health |
| a cast in flight it can place | a small square in its caster's colour |
| a flag it can place | a flag in its team's colour |
| a capture point it knows | a ring, blue for its own side's, red for the other side's and gold for nobody's |

A plain frame does not show which way a character faces, or its state in a fight (locked,
reflecting shots, retaliating), though the observation holds them where they are known. Nor
does it show the terrain patch's own reading or the casts' kinds. The map's spawns and shops are squares
like the characters, told apart only by size (8 pixels against 12, with a thinner border), so a
model given the plain look alone may take one for the other. The observation's fields carry
all of this, so give a model both when it needs them.

A frame is drawn from the observation's own numbers, so it shows nothing the observation
hides. For example, a character the observability mode hides is not drawn. The same observation gives the same
image on every machine.

**The game look.** With `look="game"`, a frame is the game's own picture of the state the
character observes, with the map's tiles and the characters, casts and flags as a player sees
them. The game's client draws it, in a process of its own beside pysaga. An installed pysaga
needs the client fetched once.

```
python -m pysaga.fetch_client                      # the latest release
python -m pysaga.fetch_client --version <version>  # a release of your choosing
```

The client draws only what the character observes. A character it cannot place is left out, a
cast is drawn only where its caster is drawn, and a flag only where the character knows where
it is. The map is drawn whole, as far as the view reaches, so the game look marks no fog where
the character cannot see.

A frame is drawn from a state and not from a round as it happened, so it cannot show what the
game shows of events (damage numbers, blood, deaths, level-ups, the shaking of the view),
movement between two ticks, or the player's window (chat and open windows; the window's bars
are drawn with `hud=True`, below). A spell's passing pictures are drawn as they would stand at
that moment. These are the fire or wind of the last pulse of fire walk, wind walk and round
stroke, drawn where the caster stands, and the opening burst of healing source, explosion and
round frost while it plays. The fires a walk left behind earlier are not drawn, since the state
does not say where they stood. Neither are the fire or frost on those an area spell hits, or the
earthquakes, which only shake the view. The plain look draws none of these spells, and the
observation's fields say which spells each character has running.
The same state gives the same image on one machine and one Java; across machines the
text of names may differ by a pixel.

**The HUD.** With `image=dict(look="game", hud=True)`, the character's own HUD is laid over its
view, at the view's edges as a player's window places it. At the top right are its ability bar
(each slot's ability, with the selected slot boxed) and its health, strength and intelligence,
each a bar with its value and maximum. Below them, at the right edge, are the icons of the
game's windows, as a player sees them. While the character's cooldown runs, every icon is greyed, as in the game,
and the slot holding the ability the cooldown is for is swept, dark from the top by the share of
that ability's cooldown still to run. The HUD shows only the character's own state, which its
observation holds already, namely its ability bar, its selection, its cooldown and its status bars. The coins, the unspent
points, the learned abilities and the bag are in the observation and not in the picture, since a player opens a window to read them. It never shows the
chat, open windows or marks of players out of view. A view too small to hold the HUD whole is
refused when the first frame is drawn, with the least size it needs. The plain look takes no HUD.

**Weather.** Weather passes over the maps in a player's window. It is a picture alone and changes
nothing in the game. A frame has none unless it is asked for. With `image=dict(look="game", weather="snow")`,
every frame has that one kind over it, on any map, so a model can be tried on pictures that differ in
nothing else. The names and the HUD stand over it, and the observation does not say it. The same state
still gives the same image. The weather a player saw in a round cannot be asked for here, since it
follows the round's seed, which no observation holds. A video can show it (`weather`, in the quickstart's
video options).

A pysaga and a client fit when they agree on the game's state and its content (the numbers that
choose every picture), and they need not be of one release. Where they do not fit, the client
says so when it starts and names the two remedies, which are to upgrade pysaga or to fetch the
client that fits it.

The game look costs one process for each environment that draws with it. Each process uses
about 450 MB of memory, starts in about a second and then draws a frame in a few milliseconds on
a laptop. A vector of N environments with the game look runs N such processes. A process
draws one map; an environment whose map changes (a map per episode) starts a new one for each
map. `env.close()` ends it, and it ends by itself when pysaga's process ends.

A model of images behind an API takes the frame as a PNG.

```python
import base64, io
from PIL import Image

def png(image):
    out = io.BytesIO()
    Image.fromarray(image).save(out, format="PNG")
    return base64.standard_b64encode(out.getvalue()).decode()

def play(obs):
    reply = client.messages.create(
        model="claude-opus-5-5",
        max_tokens=1024,
        output_config={"effort": "low"},
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": png(obs.image)}},
            {"type": "text", "text": "You are the white square. Legal actions: "
                                     f"{', '.join(obs.legal)}\nAnswer with one action only."}]}],
    )
    if reply.stop_reason == "refusal":
        return None
    return "".join(b.text for b in reply.content if b.type == "text")
```

## The agent

`Agent(fn, max_latency=None, on_error=None)` wraps a function of an observation, or an
`async def`. An answer past `max_latency` seconds is dropped and lands as no answer at that
latency. `max_latency` is wall-clock time under every clock, `"paused"` and `"fixed:<ms>"`
included. A call still running when the episode ends finishes on its thread, and its answer is
not used. A model that raises an error stops the run under `"paused"` and falls back otherwise, unless
`on_error="raise"` or `"fallback"` chooses. Several models think at once, each on its own thread.

`result.decisions` lists every answer with the tick it was asked on, its latency in ms and
ticks, the tick it was due and the tick it landed on, the action given, the action applied, and
its outcome.
`result.fallback_decisions` counts the decisions each character's fallback played.

Each landing has one of these outcomes, and `result.counts` counts them.

| Outcome | The answer |
| --- | --- |
| `ok` | was applied as given |
| `no_answer` | named no action, or was dropped past `max_latency`, so the fallback played |
| `made_legal` | was refused by the mask when it landed and brought to the legal action that does the same (primitive actions only) |
| `refused` | was refused by the mask when it landed, had no legal action that does the same, and was played as given, as the game plays any input (primitive actions only) |
| `not_begun` | was a macro action that could not begin at its decision point, so the running macro runs on |

## A model on your own machine

```python
from transformers import pipeline

chat = pipeline("text-generation", model="Qwen/Qwen2.5-7B-Instruct", device_map="auto")

def play(obs):
    prompt = f"{obs.summary}\nLegal actions: {', '.join(obs.legal)}\nAnswer with one action."
    out = chat([{"role": "user", "content": prompt}], max_new_tokens=16)
    return out[0]["generated_text"][-1]["content"]
```

A vision model served by [Ollama](https://ollama.com) (`ollama pull gemma3:4b`) is given the
picture and the facts.

```python
import base64, io, requests
from PIL import Image

env = ModelEnv(mode="duel", scripted={1: "melee"}, action_space="macro", time_limit=30,
               image=dict(look="game", size=(448, 336)))

def play(obs):
    picture = io.BytesIO()
    Image.fromarray(obs.image).save(picture, "PNG")
    reply = requests.post("http://localhost:11434/api/chat", json={
        "model": "gemma3:4b", "stream": False,
        "options": {"temperature": 0.2, "num_predict": 16},
        "messages": [{"role": "user",
                      "content": f"{obs.summary}\nLegal actions: {', '.join(obs.legal)}\n"
                                 "Answer with one action only.",
                      "images": [base64.b64encode(picture.getvalue()).decode()]}],
    }).json()
    return reply["message"]["content"]

runner = ModelRunner(env, {0: Agent(play, max_latency=30.0)}, clock="paused")
result = runner.run_episode(seed=7)
```

A small model on a laptop answers in a few seconds. Under `"paused"` the game waits for it;
under `"measured"` the game runs on while it thinks.

## A model behind an API

```python
import anthropic

client = anthropic.Anthropic()          # ant auth login, or set ANTHROPIC_API_KEY

def play(obs):
    reply = client.beta.messages.create(
        model="claude-opus-5-5",
        max_tokens=1024,
        output_config={"effort": "low"},        # a short answer, quickly
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=[{"role": "user", "content":
                   f"{obs.summary}\nLegal actions: {', '.join(obs.legal)}\nAnswer with one action only."}],
    )
    if reply.stop_reason == "refusal":
        return None                          # no answer, so the fallback plays on
    return "".join(b.text for b in reply.content if b.type == "text")

runner = ModelRunner(env, {0: Agent(play, max_latency=10.0)}, clock="fixed:1000")
```
