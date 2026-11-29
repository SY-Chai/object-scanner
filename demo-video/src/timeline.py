"""Place the voiceover lines on one timeline and export every spoken word's absolute time."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEAD_IN = 1.2
# Pause after each line, in seconds: longer at scene changes.
GAP = {"hook1": 0.35, "hook2": 0.75, "meet": 0.55, "place": 0.2, "look": 0.3, "poke": 0.3, "turn": 0.7,
       "build": 0.3, "verify": 0.85, "slow": 0.2, "fast": 0.25, "stop": 0.9, "twin": 0.8, "close": 0.0}
TAIL = 3.2

def build() -> dict:
    lines = json.loads((ROOT / "audio" / "lines.json").read_text())
    time = LEAD_IN
    out = []
    for line in lines:
        tokens = line["text"].split()
        words = line.get("words") or []
        if len(words) != len(tokens):
            step = line["seconds"] / max(len(tokens), 1)
            words = [(token, index * step, (index + 1) * step) for index, token in enumerate(tokens)]
        timed = []
        for token, (_, start, end) in zip(tokens, words):
            timed.append({"word": token, "start": round(time + start, 3), "end": round(time + max(end, start + 0.12), 3)})
        out.append({"id": line["id"], "text": line["text"], "start": round(time, 3), "end": round(time + line["seconds"], 3), "words": timed})
        time += line["seconds"] + GAP[line["id"]]
    return {"lines": out, "duration": round(time + TAIL, 3)}

if __name__ == "__main__":
    timeline = build()
    (ROOT / "audio" / "timeline.json").write_text(json.dumps(timeline, indent=1))
    for line in timeline["lines"]:
        print(f'{line["start"]:6.2f}-{line["end"]:6.2f}  {line["id"]:7s} {line["text"]}')
    print("duration", timeline["duration"])
