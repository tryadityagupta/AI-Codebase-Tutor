"""
video.py - the AI video tutor pipeline.

Three stages, each usable on its own:

  1. build_script()  - facts + history -> scene list
                       {title, bullets[], narration, seconds}
                       LLM writes the narration if a key is present; otherwise
                       a deterministic fallback builds scenes from facts alone,
                       so the pipeline is demo-able fully offline.
  2. render_slides() - each scene -> a 1280x720 PNG (PIL, dark theme)
  3. render_video()  - narration -> audio (OpenAI TTS if key, else espeak-ng
                       if installed, else silent slides), then ffmpeg stitches
                       slide+audio pairs into one mp4.

Why slides+narration instead of avatars/screen capture: it is reproducible,
cheap, runs in CI, and the information density is what matters for onboarding.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

W, H = 1280, 720
BG, FG, ACCENT, DIM = "#101418", "#e8eaed", "#4da3ff", "#8b949e"
WPM = 150  # narration pacing -> scene duration estimate


# ---------------------------------------------------------------------------
# Stage 1: script
# ---------------------------------------------------------------------------

def build_script(facts: dict, history: dict, use_llm: bool = True) -> list[dict]:
    if use_llm and os.environ.get("OPENAI_API_KEY"):
        return _script_llm(facts, history)
    return _script_offline(facts, history)


def _script_llm(facts: dict, history: dict) -> list[dict]:
    from .tutor import _llm, _facts_digest, _history_digest
    prompt = f"""Write a video script: a senior engineer onboarding a new
teammate onto this repo. 8-12 scenes covering: what the system is, the
architecture, each major module, one end-to-end data flow, key design
decisions, how the project evolved (from the commits), pitfalls, and where
to start contributing. Narration is SPOKEN language - short sentences,
concrete, no headers, cite file names naturally ("look at classifier dot py").
Return ONLY a JSON array:
[{{"title": str, "bullets": [3-5 short strings], "narration": str}}]

FACTS: {_facts_digest(facts)}
HISTORY: {_history_digest(history, 20)}"""
    raw = _llm(prompt).strip().removeprefix("```json").removeprefix("```").removesuffix("```")
    scenes = json.loads(raw)
    for s in scenes:
        s["seconds"] = max(6, round(len(s["narration"].split()) / WPM * 60))
    return scenes


def _script_offline(facts: dict, history: dict) -> list[dict]:
    """No-key fallback: scenes assembled directly from facts."""
    s = facts["stats"]
    scenes = [{
        "title": facts["repo"],
        "bullets": [f"{s['code_files']} code files, {s['total_lines']:,} lines",
                    f"Languages: {', '.join(s['languages'])}",
                    f"{len(facts['api_routes'])} API routes",
                    f"{history.get('commit_count', 0)} commits of history"],
        "narration": f"Welcome to {facts['repo']}. Here is the ten thousand "
                     f"foot view before we dive in.",
    }]
    for m in facts["modules"][:8]:
        doc = (m.get("docstring") or "").split("\n")
        headline = next((l.strip() for l in doc if l.strip()), "No docstring.")
        scenes.append({
            "title": m["path"],
            "bullets": ([headline[:70]] +
                        [f"def {f['name']}({', '.join(f['args'][:3])}...)"
                         for f in m["functions"][:4]]),
            "narration": f"Next, {m['path']}. {headline}",
        })
    if history.get("commits"):
        scenes.append({
            "title": "How we got here",
            "bullets": [f"{c['date'][:10]}  {c['subject'][:55]}"
                        for c in history["commits"][:5]],
            "narration": "The git history tells the story of this project.",
        })
    for sc in scenes:
        sc["seconds"] = max(6, round(len(sc["narration"].split()) / WPM * 60))
    return scenes


# ---------------------------------------------------------------------------
# Stage 2: slides
# ---------------------------------------------------------------------------

def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    names = (["DejaVuSans-Bold.ttf"] if bold else ["DejaVuSans.ttf"])
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default()


def render_slides(scenes: list[dict], out_dir: Path, repo: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, sc in enumerate(scenes, 1):
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 14, H], fill=ACCENT)                 # accent bar
        d.text((70, 60), sc["title"][:60], font=_font(52, True), fill=FG)
        d.line([70, 145, W - 70, 145], fill="#2a3138", width=2)
        y = 200
        for b in sc["bullets"][:6]:
            d.ellipse([74, y + 14, 86, y + 26], fill=ACCENT)
            d.text((110, y), b[:80], font=_font(32), fill=FG)
            y += 62
        d.text((70, H - 52), f"{repo}  ·  scene {i}/{len(scenes)}",
               font=_font(22), fill=DIM)
        p = out_dir / f"scene_{i:02d}.png"
        img.save(p)
        paths.append(p)
    return paths


# ---------------------------------------------------------------------------
# Stage 3: narration + assembly
# ---------------------------------------------------------------------------

def _tts(text: str, out_path: Path) -> bool:
    """OpenAI TTS if key present, else espeak-ng, else no audio."""
    if os.environ.get("OPENAI_API_KEY"):
        from openai import OpenAI
        audio = OpenAI().audio.speech.create(
            model="gpt-4o-mini-tts", voice="onyx", input=text)
        out_path.write_bytes(audio.read())
        return True
    if shutil.which("espeak-ng"):
        wav = out_path.with_suffix(".wav")
        subprocess.run(["espeak-ng", "-s", "155", "-w", str(wav), text],
                       check=True, capture_output=True)
        subprocess.run(["ffmpeg", "-y", "-i", str(wav), str(out_path)],
                       check=True, capture_output=True)
        return True
    return False


def render_video(scenes: list[dict], out_dir: Path, repo: str) -> Path:
    slides = render_slides(scenes, out_dir / "slides", repo)
    parts = []
    for i, (sc, slide) in enumerate(zip(scenes, slides), 1):
        seg = out_dir / f"seg_{i:02d}.mp4"
        audio = out_dir / f"nar_{i:02d}.mp3"
        has_audio = _tts(sc["narration"], audio)
        cmd = ["ffmpeg", "-y", "-loop", "1", "-i", str(slide)]
        if has_audio:
            cmd += ["-i", str(audio), "-shortest", "-c:a", "aac"]
        else:
            cmd += ["-t", str(sc["seconds"])]
        cmd += ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-r", "24", str(seg)]
        subprocess.run(cmd, check=True, capture_output=True)
        parts.append(seg)

    concat = out_dir / "concat.txt"
    concat.write_text("".join(f"file '{p.resolve().as_posix()}'\n"
                                for p in parts), encoding="utf-8")
    final = out_dir / "onboarding_tutorial.mp4"
    subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i",
                    str(concat.resolve()), "-c", "copy", str(final.resolve())],
                   check=True, capture_output=True)
    return final


def script_to_markdown(scenes: list[dict], repo: str) -> str:
    total = sum(s["seconds"] for s in scenes)
    lines = [f"# Video script — onboarding tutorial for `{repo}`",
             f"\n{len(scenes)} scenes, ~{total // 60}m{total % 60:02d}s total.\n"]
    for i, sc in enumerate(scenes, 1):
        lines.append(f"\n## Scene {i}: {sc['title']}  (~{sc['seconds']}s)\n")
        lines += [f"- {b}" for b in sc["bullets"]]
        lines.append(f"\n> **Narration:** {sc['narration']}")
    return "\n".join(lines)
