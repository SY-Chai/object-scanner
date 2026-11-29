"""Generate the voiceover line by line, then get word timings for each line."""
import json, os, subprocess, sys, urllib.request
from pathlib import Path

KEY = Path("/tmp/claude-1000/-home-km-object-scanner/4a51a585-f814-4352-9f24-1fa14576368c/scratchpad/openai.env").read_text().strip().split("=", 1)[1]
OUT = Path(__file__).resolve().parents[1] / "audio"
LINES = [
    ("hook1", "Robots learn in simulation."),
    ("hook2", "But a simulation only knows the objects someone modelled by hand."),
    ("meet", "Meet Object Scanner."),
    ("place", "Put anything on the table,"),
    ("look", "and a robot arm looks at it from every angle,"),
    ("poke", "pokes it to find what moves,"),
    ("turn", "and picks it up to see the far side."),
    ("build", "An AI agent turns those photos into parts, joints and textures,"),
    ("verify", "then checks its own work: real on the left, model on the right."),
    ("slow", "While a slow model plans each move,"),
    ("fast", "a fast model watches every two seconds,"),
    ("stop", "and stops the arm the moment something is off."),
    ("twin", "The result is an interactive twin, ready to drop into simulation."),
    ("close", "Object Scanner. Real objects in. Digital twins out."),
]
STYLE = ("Voice: a confident, warm product-launch narrator. Pace: brisk but unhurried, with clean diction. "
         "Tone: quietly excited, modern tech keynote. No vocal fry, no exaggerated drama. Each line is part of one continuous narration.")

def post(url, body, headers):
    request = urllib.request.Request(url, data=body, headers={"Authorization": f"Bearer {KEY}", **headers})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()

def duration(path):
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout)

def words(path):
    boundary = "----vo"
    parts = []
    for name, value in (("model", "whisper-1"), ("response_format", "verbose_json"), ("timestamp_granularities[]", "word"), ("language", "en")):
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n".encode())
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{path.name}\"\r\nContent-Type: audio/wav\r\n\r\n".encode() + path.read_bytes() + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    reply = json.loads(post("https://api.openai.com/v1/audio/transcriptions", b"".join(parts), {"Content-Type": f"multipart/form-data; boundary={boundary}"}))
    return [(w["word"], round(w["start"], 3), round(w["end"], 3)) for w in reply.get("words", [])]

result = []
for name, text in LINES:
    path = OUT / f"{name}.wav"
    if not path.exists():
        body = json.dumps({"model": "gpt-4o-mini-tts", "voice": sys.argv[1] if len(sys.argv) > 1 else "cedar", "input": text, "instructions": STYLE, "response_format": "wav"}).encode()
        path.write_bytes(post("https://api.openai.com/v1/audio/speech", body, {"Content-Type": "application/json"}))
    entry = {"id": name, "text": text, "seconds": round(duration(path), 3)}
    try:
        entry["words"] = words(path)
    except Exception as error:  # timings are a refinement; line durations already give alignment
        entry["words_error"] = f"{type(error).__name__}: {error}"[:200]
    result.append(entry)
    print(name, entry["seconds"], entry.get("words", entry.get("words_error")))
(OUT / "lines.json").write_text(json.dumps(result, indent=1))
print("total speech seconds:", round(sum(e["seconds"] for e in result), 2))
