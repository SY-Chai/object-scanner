"""Compose the soundtrack in code: pad, pluck, bass, light drums, restrained sound effects,
all ducked under the voiceover, then mix with the voice."""
import json
import wave
from pathlib import Path

import numpy as np
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
SR = 44100
timeline = json.loads((ROOT / "audio" / "timeline.json").read_text())
LINES = {line["id"]: line for line in timeline["lines"]}
DURATION = timeline["duration"]
N = int(DURATION * SR)
rng = np.random.default_rng(7)


def word(line: str, index: int) -> float:
    return LINES[line]["words"][index]["start"]


def add(track: np.ndarray, start: float, sound: np.ndarray, gain: float = 1.0, pan: float = 0.0) -> None:
    index = int(start * SR)
    if index >= N or index + len(sound) <= 0:
        return
    sound = sound[: N - index]
    left, right = np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)
    track[index : index + len(sound), 0] += sound * gain * left
    track[index : index + len(sound), 1] += sound * gain * right


def envelope(length: int, attack: float, release: float) -> np.ndarray:
    env = np.ones(length)
    a, r = min(int(attack * SR), length // 2), min(int(release * SR), length // 2)
    env[:a] = np.linspace(0, 1, a) ** 2
    env[length - r :] = np.linspace(1, 0, r) ** 2
    return env


def pad_note(freq: float, seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    out = np.zeros_like(t)
    for detune in (-0.004, 0.0, 0.005):
        for harmonic in range(1, 6):
            out += np.sin(2 * np.pi * freq * harmonic * (1 + detune) * t + rng.uniform(0, 6.28)) / harmonic**1.7
    return out * envelope(len(t), 1.1, 1.6) / 6


def pluck(freq: float) -> np.ndarray:
    t = np.arange(int(0.9 * SR)) / SR
    tone = np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(2 * np.pi * 2 * freq * t) * np.exp(-t * 14)
    return tone * np.exp(-t * 6.5) * np.minimum(1, t * 400)


def kick() -> np.ndarray:
    t = np.arange(int(0.32 * SR)) / SR
    phase = 2 * np.pi * (45 * t + (115 - 45) * (1 - np.exp(-t * 28)) / 28)
    return np.sin(phase) * np.exp(-t * 11)


def hat() -> np.ndarray:
    noise = np.diff(rng.standard_normal(int(0.05 * SR) + 1))
    return noise * np.exp(-np.arange(len(noise)) / SR * 90)


def sweep(seconds: float, rising: bool = True) -> np.ndarray:
    """Filtered-noise whoosh."""
    n = int(seconds * SR)
    noise = rng.standard_normal(n)
    out = np.zeros(n)
    chunk = 512
    for start in range(0, n, chunk):
        position = start / n if rising else 1 - start / n
        cutoff = 200 + 5200 * position**2
        b, a = signal.butter(2, cutoff / (SR / 2), "low")
        out[start : start + chunk] = signal.lfilter(b, a, noise[max(0, start - 2048) : start + chunk])[-min(chunk, n - start) :]
    shape = np.linspace(0, 1, n) ** (2.2 if rising else 0.6)
    return out * (shape if rising else shape[::-1] ** 0 * np.linspace(1, 0, n) ** 1.6)


def blip(freq: float, seconds: float = 0.09, decay: float = 45) -> np.ndarray:
    t = np.arange(int(seconds * SR)) / SR
    return np.sin(2 * np.pi * freq * t) * np.exp(-t * decay) * np.minimum(1, t * 800)


def pop() -> np.ndarray:
    t = np.arange(int(0.12 * SR)) / SR
    return np.sin(2 * np.pi * (520 + 380 * np.exp(-t * 60)) * t) * np.exp(-t * 34)


def thud() -> np.ndarray:
    t = np.arange(int(0.5 * SR)) / SR
    return np.sin(2 * np.pi * (38 + 50 * np.exp(-t * 20)) * t) * np.exp(-t * 7)


def chime() -> np.ndarray:
    return sum(np.pad(blip(f, 0.9, 5), (int(0.07 * i * SR), 0))[: int(0.9 * SR)] for i, f in enumerate((880.0, 1108.7, 1318.5)))


NOTE = {"B": 123.47, "G": 98.0, "D": 146.83, "A": 110.0}
CHORDS = {"B": (1, 1.189, 1.498), "G": (1, 1.26, 1.498), "D": (1, 1.26, 1.498), "A": (1, 1.26, 1.498)}
BEAT = 0.625
START = LINES["meet"]["start"]          # the beat grid starts on "Meet Object Scanner"
STOP = word("stop", 1)                  # "stops": the music holds its breath here
RESUME = LINES["twin"]["start"] - 0.1
FINALE = LINES["close"]["start"]
progression = ["B", "G", "D", "A"]

music = np.zeros((N, 2))
drums = np.zeros((N, 2))

# Intro: one dark held chord under the hook.
for ratio in CHORDS["B"]:
    add(music, 0.0, pad_note(NOTE["B"] * ratio, START + 1.2), 0.5, pan=rng.uniform(-0.5, 0.5))

time, bar = START, 0
while time < DURATION - 2.0:
    chord = "D" if time >= FINALE - 0.05 else progression[(bar // 2) % 4]
    root = NOTE[chord]
    held = time >= FINALE - 0.05
    span = (DURATION - time) if held else 4 * BEAT
    quiet = STOP - 0.05 <= time < RESUME
    for ratio in CHORDS[chord]:
        add(music, time, pad_note(root * 2 * ratio, span + 1.4), 0.34 if not quiet else 0.14, pan=rng.uniform(-0.6, 0.6))
    if not quiet:
        bass = np.sin(2 * np.pi * root / 2 * np.arange(int(span * SR)) / SR) * envelope(int(span * SR), 0.05, 0.6)
        add(music, time, bass, 0.26)
    if held:
        add(music, time, pluck(root * 4), 0.28)
        add(music, time + 0.02, chime(), 0.1)
        break
    pattern = [0, 1, 2, 1, 0, 2, 1, 2]
    energetic = LINES["place"]["start"] - 0.2 <= time < STOP - 0.05 or time >= RESUME
    for step, tone in enumerate(pattern):
        at = time + step * BEAT / 2
        if quiet or at < LINES["meet"]["start"] + 1.2:
            continue
        note = pluck(root * 4 * CHORDS[chord][tone])
        add(music, at, note, 0.19, pan=-0.35 if step % 2 else 0.35)
        add(music, at + 0.47, note, 0.07, pan=0.35 if step % 2 else -0.35)
    for beat in range(4):
        at = time + beat * BEAT
        if energetic and not quiet:
            add(drums, at, kick(), 0.5)
            if at >= LINES["build"]["start"]:
                add(drums, at + BEAT / 2, hat(), 0.05, pan=0.2)
    time += 4 * BEAT
    bar += 1

# Short room reverb for the pitched layers.
impulse = rng.standard_normal(int(1.6 * SR)) * np.exp(-np.arange(int(1.6 * SR)) / SR * 4.2)
wet = np.stack([signal.fftconvolve(music[:, c], impulse, mode="full")[:N] for c in range(2)], axis=1)
music = music + 0.012 * wet

# The hook sits under a low-pass that opens on the title.
b, a = signal.butter(2, 600 / (SR / 2), "low")
dark = signal.lfilter(b, a, music, axis=0)
opening = np.clip((np.arange(N) / SR - (START - 1.0)) / 1.0, 0, 1)[:, None]
music = dark * (1 - opening) + music * opening

effects = np.zeros((N, 2))
add(effects, START - 1.15, sweep(1.15), 0.2)                       # into the title
add(effects, START, thud(), 0.42)
add(effects, word("place", 4), thud(), 0.3)                         # the object lands on "table"
for index, pan in ((4, -0.3), (8, 0.0), (9, 0.3)):                  # looks / every / angle: one photo each
    add(effects, word("look", index) + 0.05, pop(), 0.2, pan)
add(effects, word("poke", 0) + 0.28, blip(190, 0.18, 22), 0.3)      # the press
add(effects, word("turn", 7) + 0.1, pop(), 0.2, 0.2)                # far side photo
add(effects, word("build", 7), sweep(0.5), 0.1)                     # parts
add(effects, word("build", 8), blip(660, 0.2, 14), 0.14)            # joints
add(effects, LINES["verify"]["end"] + 0.15, chime(), 0.16)          # the check
for index in (3, 4, 5, 6):                                          # watches / every / two / seconds
    add(effects, word("fast", index), blip(1400, 0.05, 80), 0.13, 0.4)
add(effects, STOP, thud(), 0.5)                                     # the stop
add(effects, STOP, blip(240, 0.4, 9), 0.2)
add(effects, RESUME - 0.75, sweep(0.75), 0.14)
add(effects, FINALE - 0.9, sweep(0.9), 0.16)
add(effects, FINALE, thud(), 0.36)

# Voice.
voice = np.zeros((N, 2))
for line in timeline["lines"]:
    with wave.open(str(ROOT / "audio" / f"{line['id']}.wav")) as clip:
        rate = clip.getframerate()
        samples = np.frombuffer(clip.readframes(clip.getnframes()), dtype=np.int16).astype(float) / 32768
        if clip.getnchannels() == 2:
            samples = samples.reshape(-1, 2).mean(axis=1)
    samples = signal.resample_poly(samples, SR, rate)
    add(voice, line["start"], samples, 1.0)
voice *= 0.9 / np.abs(voice).max()

# Duck the music and drums under the voice.
level = np.abs(voice[:, 0])
smooth = signal.lfilter(*signal.butter(1, 6 / (SR / 2), "low"), level)
duck = 1 - 0.55 * np.clip(smooth / 0.06, 0, 1)
bed = (music * 0.95 + drums * 0.75) * duck[:, None]
bed *= 0.3 / np.abs(bed).max()
fade = np.clip((DURATION - np.arange(N) / SR) / 2.2, 0, 1)[:, None] * np.clip(np.arange(N) / SR / 0.8, 0, 1)[:, None]
mix = voice + (bed + effects * 0.8) * fade
mix = np.tanh(mix * 1.1) / np.tanh(1.1)
mix *= 0.97 / np.abs(mix).max()

def save(name: str, data: np.ndarray) -> None:
    with wave.open(str(ROOT / "audio" / name), "wb") as out:
        out.setnchannels(2); out.setsampwidth(2); out.setframerate(SR)
        out.writeframes((np.clip(data, -1, 1) * 32767).astype(np.int16).tobytes())

save("mix.wav", mix)
save("music_only.wav", (bed + effects * 0.8) * fade * 2.2)
print("mix written:", round(DURATION, 2), "s; voice peak", round(float(np.abs(voice).max()), 2), "bed peak", round(float(np.abs(bed).max()), 2))
