import asyncio
import json
import math
import os
import re
import subprocess
import sys
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import quote

import edge_tts
import requests
from PIL import Image, ImageDraw
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

# ==============================================================================
# CONFIGURATION & PATHS
# ==============================================================================
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "").strip()
TEST_MODE = os.environ.get("TEST_MODE", "false").strip().lower() == "true"
TTS_VOICE = os.environ.get("TTS_VOICE", "en-US-AndrewNeural").strip()
VISUAL_STYLE = os.environ.get(
    "VISUAL_STYLE",
    "cinematic documentary photography, 35mm lens, moody volumetric lighting, ultra-detailed, 8k, consistent color grading",
).strip()

ROOT_DIR = Path(__file__).resolve().parent
INPUT_SCRIPT_PATH = ROOT_DIR / "input" / "script.txt"
WORK_DIR = ROOT_DIR / "work"
AUDIO_DIR = WORK_DIR / "audio"
IMAGE_DIR = WORK_DIR / "images"
CLIP_DIR = WORK_DIR / "clips"
OUTPUT_DIR = ROOT_DIR / "output"

FINAL_VIDEO_PATH = OUTPUT_DIR / "final_10min.mp4"
FINAL_SRT_PATH = OUTPUT_DIR / "subtitles.srt"
MANIFEST_PATH = OUTPUT_DIR / "scenes_manifest.json"

VIDEO_WIDTH = 1920
VIDEO_HEIGHT = 1080
VIDEO_FPS = 30
SCENE_PAUSE_SEC = 0.35

# Locked voice parameters for 100% consistency across every chunk
TTS_RATE = "+0%"
TTS_PITCH = "+0Hz"
TTS_VOLUME = "+0%"

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"


# ==============================================================================
# UTILITY HELPERS
# ==============================================================================
def ensure_dirs() -> None:
    for d in (WORK_DIR, AUDIO_DIR, IMAGE_DIR, CLIP_DIR, OUTPUT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def run_cmd(cmd: List[str], desc: str = "") -> str:
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed ({desc}): {' '.join(cmd)}\nSTDERR:\n{result.stderr}"
        )
    return result.stdout.strip()


def get_media_duration(file_path: Path) -> float:
    out = run_cmd(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(file_path),
        ],
        desc=f"ffprobe {file_path.name}",
    )
    return float(out)


def format_srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def split_text_for_subtitles(text: str, max_chars: int = 44) -> List[str]:
    words = text.strip().split()
    lines: List[str] = []
    current: List[str] = []
    for word in words:
        candidate = " ".join(current + [word])
        if len(candidate) <= max_chars or not current:
            current.append(word)
        else:
            lines.append(" ".join(current))
            current = [word]
    if current:
        lines.append(" ".join(current))

    cues: List[str] = []
    i = 0
    while i < len(lines):
        if i + 1 < len(lines):
            cues.append(f"{lines[i]}\n{lines[i + 1]}")
            i += 2
        else:
            cues.append(lines[i])
            i += 1
    return cues


# ==============================================================================
# STEP 1: GROQ SCENE & CONSISTENCY PLANNER (100% FREE TIER)
# ==============================================================================
@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=4, max=60),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def generate_scene_plan(raw_input: str) -> Dict[str, Any]:
    if TEST_MODE:
        target_desc = "a 30-second test sample video"
        scene_count = "3 to 4 scenes"
        word_target = "75 to 90 total narration words (about 20-25 words per scene)"
    else:
        target_desc = "a complete 10-minute documentary/explainer video"
        scene_count = "45 to 55 scenes"
        word_target = "1450 to 1600 total narration words (about 28-35 words per scene)"

    prompt = f"""
You are a Senior Documentary Scriptwriter & Visual Director.
Convert the following topic/script into {target_desc}.

INPUT TOPIC / SCRIPT:
\"\"\"
{raw_input}
\"\"\"

STRICT REQUIREMENTS:
1. Create exactly {scene_count} totaling {word_target}.
2. Define a locked "master_visual_tokens" string that establishes a single unified visual world (camera lens, lighting, color palette, atmosphere, subject styling) based on this base theme: "{VISUAL_STYLE}".
3. For EVERY scene, write:
   - "scene_id": integer starting at 1
   - "narration": natural, engaging spoken narration with smooth transitions between scenes (no markdown, no stage directions, no speaker labels)
   - "visual_prompt": a vivid, specific 16:9 visual description of the scene WITHOUT any text/words/watermarks in the image
   - "motion": one of ["zoom_in", "zoom_out", "pan_left", "pan_right"]
4. Return ONLY valid JSON matching this exact schema:
{{
  "title": "Video Title",
  "master_visual_tokens": "locked consistent style tokens...",
  "scenes": [
    {{
      "scene_id": 1,
      "narration": "Spoken text for scene 1...",
      "visual_prompt": "Specific scene visual...",
      "motion": "zoom_in"
    }}
  ]
}}
"""

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {
                "role": "system",
                "content": "You output strictly valid JSON only. Never include markdown fences or extra commentary.",
            },
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
        "response_format": {"type": "json_object"},
    }

    resp = requests.post(GROQ_API_URL, headers=headers, json=payload, timeout=120)
    if resp.status_code != 200:
        raise RuntimeError(f"Groq API error {resp.status_code}: {resp.text}")

    data = resp.json()
    text = data["choices"][0]["message"]["content"].strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    plan = json.loads(text)

    if "scenes" not in plan or not plan["scenes"]:
        raise ValueError("Groq returned an empty scene list.")
    return plan


# ==============================================================================
# STEP 2: CONSISTENT VOICEOVER GENERATION (EDGE-TTS)
# ==============================================================================
@retry(
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=2, min=2, max=30),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
async def synthesize_scene_audio(text: str, out_mp3: Path) -> None:
    communicate = edge_tts.Communicate(
        text=text,
        voice=TTS_VOICE,
        rate=TTS_RATE,
        pitch=TTS_PITCH,
        volume=TTS_VOLUME,
    )
    await communicate.save(str(out_mp3))


def pad_audio_with_silence(in_mp3: Path, out_wav: Path, pause_sec: float) -> float:
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(in_mp3),
            "-af",
            f"apad=pad_dur={pause_sec:.3f}",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(out_wav),
        ],
        desc=f"pad audio {in_mp3.name}",
    )
    return get_media_duration(out_wav)


async def build_all_audio(scenes: List[Dict[str, Any]]) -> None:
    print(f"[AUDIO] Generating voiceover for {len(scenes)} scenes using {TTS_VOICE}...")
    for scene in scenes:
        sid = scene["scene_id"]
        raw_mp3 = AUDIO_DIR / f"scene_{sid:03d}_raw.mp3"
        padded_wav = AUDIO_DIR / f"scene_{sid:03d}.wav"

        await synthesize_scene_audio(scene["narration"], raw_mp3)
        speech_dur = get_media_duration(raw_mp3)
        total_dur = pad_audio_with_silence(raw_mp3, padded_wav, SCENE_PAUSE_SEC)

        scene["audio_path"] = str(padded_wav)
        scene["speech_duration"] = round(speech_dur, 3)
        scene["duration"] = round(total_dur, 3)
        print(f"  - Scene {sid:03d}: speech={speech_dur:.2f}s, total={total_dur:.2f}s")


# ==============================================================================
# STEP 3: CONSISTENT VISUAL GENERATION (POLLINATIONS.AI - 100% FREE)
# ==============================================================================
def create_fallback_image(out_path: Path, scene_id: int) -> None:
    img = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), color=(14, 22, 34))
    draw = ImageDraw.Draw(img)
    for y in range(VIDEO_HEIGHT):
        ratio = y / VIDEO_HEIGHT
        r = int(10 + 18 * ratio)
        g = int(18 + 30 * ratio)
        b = int(32 + 45 * ratio)
        draw.line([(0, y), (VIDEO_WIDTH, y)], fill=(r, g, b))
    img.save(out_path, format="PNG")
    print(f"  ! Scene {scene_id:03d}: used fallback visual gradient.")


@retry(
    stop=stop_after_attempt(4),
    wait=wait_exponential(multiplier=2, min=3, max=30),
    retry=retry_if_exception_type(Exception),
    reraise=True,
)
def fetch_pollinations_image(full_prompt: str, seed: int) -> bytes:
    encoded = quote(full_prompt, safe="")
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width=1280&height=720&nologo=true&enhance=false&seed={seed}&model=flux"
    )
    resp = requests.get(
        url,
        headers={"User-Agent": "AutoVideoPipeline/1.0"},
        timeout=90,
    )
    if resp.status_code != 200 or not resp.content:
        raise RuntimeError(f"Pollinations HTTP {resp.status_code}")
    return resp.content


def build_all_images(scenes: List[Dict[str, Any]], master_tokens: str) -> None:
    print(f"[VISUALS] Generating locked-style 16:9 visuals for {len(scenes)} scenes...")
    base_seed = 4200
    for scene in scenes:
        sid = scene["scene_id"]
        out_img = IMAGE_DIR / f"scene_{sid:03d}.png"
        full_prompt = (
            f"{scene['visual_prompt']}. "
            f"Style: {master_tokens}. "
            "No text, no subtitles, no watermarks, no logos, widescreen 16:9 composition."
        )
        scene["full_visual_prompt"] = full_prompt

        try:
            img_bytes = fetch_pollinations_image(full_prompt, seed=base_seed + sid)
            img = Image.open(BytesIO(img_bytes)).convert("RGB")
            img = img.resize((VIDEO_WIDTH, VIDEO_HEIGHT), Image.Resampling.LANCZOS)
            img.save(out_img, format="PNG")
            print(f"  - Scene {sid:03d}: generated AI image.")
        except Exception as exc:
            print(f"  ! Scene {sid:03d}: image generation failed ({exc}). Falling back...")
            create_fallback_image(out_img, sid)

        scene["image_path"] = str(out_img)
        time.sleep(1.5)


# ==============================================================================
# STEP 4: SYNCED SUBTITLE (.SRT) GENERATION
# ==============================================================================
def build_subtitles(scenes: List[Dict[str, Any]]) -> None:
    print("[SUBTITLES] Building exact timestamp-synced SRT file...")
    srt_blocks: List[str] = []
    cue_index = 1
    current_time = 0.0

    for scene in scenes:
        scene["start_time"] = round(current_time, 3)
        speech_dur = scene["speech_duration"]
        total_dur = scene["duration"]
        cues = split_text_for_subtitles(scene["narration"])

        total_chars = max(1, sum(len(c) for c in cues))
        cue_cursor = current_time

        for cue in cues:
            weight = len(cue) / total_chars
            cue_dur = max(0.6, speech_dur * weight)
            start_ts = cue_cursor
            end_ts = min(current_time + speech_dur, cue_cursor + cue_dur)
            if end_ts <= start_ts:
                end_ts = start_ts + 0.5

            srt_blocks.append(
                f"{cue_index}\n"
                f"{format_srt_time(start_ts)} --> {format_srt_time(end_ts)}\n"
                f"{cue}\n"
            )
            cue_index += 1
            cue_cursor = end_ts

        current_time += total_dur
        scene["end_time"] = round(current_time, 3)

    FINAL_SRT_PATH.write_text("\n".join(srt_blocks), encoding="utf-8")
    print(f"  - Wrote {cue_index - 1} subtitle cues to {FINAL_SRT_PATH.name}")


# ==============================================================================
# STEP 5: FFMPEG SCENE RENDERING & FINAL 1080P ASSEMBLY
# ==============================================================================
def get_ken_burns_filter(motion: str, frames: int) -> str:
    f = max(1, frames)
    if motion == "zoom_out":
        z_expr = f"max(1.0,1.12-0.12*on/{f})"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"
    elif motion == "pan_left":
        z_expr = "1.10"
        x_expr = f"(iw-iw/zoom)*(1-on/{f})"
        y_expr = "(ih-ih/zoom)/2"
    elif motion == "pan_right":
        z_expr = "1.10"
        x_expr = f"(iw-iw/zoom)*(on/{f})"
        y_expr = "(ih-ih/zoom)/2"
    else:  # zoom_in (default)
        z_expr = f"min(1.12,1.0+0.12*on/{f})"
        x_expr = "iw/2-(iw/zoom/2)"
        y_expr = "ih/2-(ih/zoom/2)"

    return (
        f"scale=3840:2160:force_original_aspect_ratio=increase,"
        f"crop=3840:2160,"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={f}:s={VIDEO_WIDTH}x{VIDEO_HEIGHT}:fps={VIDEO_FPS},"
        f"format=yuv420p"
    )


def render_scene_clips(scenes: List[Dict[str, Any]]) -> List[Path]:
    print(f"[FFMPEG] Rendering {len(scenes)} animated 1080p scene clips...")
    clip_paths: List[Path] = []

    for scene in scenes:
        sid = scene["scene_id"]
        dur = scene["duration"]
        frames = int(math.ceil(dur * VIDEO_FPS))
        vf = get_ken_burns_filter(scene.get("motion", "zoom_in"), frames)
        out_clip = CLIP_DIR / f"scene_{sid:03d}.mp4"

        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-loop",
                "1",
                "-i",
                scene["image_path"],
                "-i",
                scene["audio_path"],
                "-vf",
                vf,
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-t",
                f"{dur:.3f}",
                "-shortest",
                str(out_clip),
            ],
            desc=f"render scene {sid:03d}",
        )
        clip_paths.append(out_clip)
        print(f"  - Rendered {out_clip.name} ({dur:.2f}s, {scene.get('motion', 'zoom_in')})")

    return clip_paths


def assemble_final_video(clip_paths: List[Path]) -> None:
    print("[FFMPEG] Concatenating scenes and burning in synced subtitles...")
    concat_file = WORK_DIR / "concat_list.txt"
    concat_lines = [f"file '{p.resolve().as_posix()}'" for p in clip_paths]
    concat_file.write_text("\n".join(concat_lines), encoding="utf-8")

    stitched_mp4 = WORK_DIR / "stitched_no_subs.mp4"
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-c",
            "copy",
            str(stitched_mp4),
        ],
        desc="concat scene clips",
    )

    srt_escaped = str(FINAL_SRT_PATH.resolve()).replace("\\", "/").replace(":", "\\:")
    sub_style = (
        "FontName=DejaVu Sans,"
        "FontSize=20,"
        "PrimaryColour=&H00FFFFFF,"
        "OutlineColour=&H00000000,"
        "BackColour=&H64000000,"
        "BorderStyle=1,"
        "Outline=2,"
        "Shadow=1,"
        "Alignment=2,"
        "MarginV=45"
    )

    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(stitched_mp4),
            "-vf",
            f"subtitles='{srt_escaped}':force_style='{sub_style}'",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "19",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(FINAL_VIDEO_PATH),
        ],
        desc="burn subtitles & export final MP4",
    )

    final_dur = get_media_duration(FINAL_VIDEO_PATH)
    print(f"[DONE] Final video exported: {FINAL_VIDEO_PATH} ({final_dur:.2f}s)")


# ==============================================================================
# MAIN PIPELINE ENTRYPOINT
# ==============================================================================
def main() -> None:
    if not GROQ_API_KEY:
        print("ERROR: GROQ_API_KEY environment variable is missing.", file=sys.stderr)
        sys.exit(1)

    if not INPUT_SCRIPT_PATH.exists():
        print(f"ERROR: Input file not found: {INPUT_SCRIPT_PATH}", file=sys.stderr)
        sys.exit(1)

    raw_input = INPUT_SCRIPT_PATH.read_text(encoding="utf-8").strip()
    if not raw_input:
        print("ERROR: input/script.txt is empty.", file=sys.stderr)
        sys.exit(1)

    ensure_dirs()

    mode_label = "30-SECOND TEST MODE" if TEST_MODE else "FULL 10-MINUTE MODE"
    print(f"=== STARTING AUTOMATED VIDEO PIPELINE ({mode_label}) ===")

    # 1. Plan scenes with locked visual tokens
    plan = generate_scene_plan(raw_input)
    scenes = plan["scenes"]
    master_tokens = plan.get("master_visual_tokens", VISUAL_STYLE)
    print(f"[PLAN] Title: {plan.get('title', 'Untitled')} | Scenes: {len(scenes)}")

    # 2. Generate consistent voiceover chunks
    asyncio.run(build_all_audio(scenes))

    # 3. Generate locked-style 16:9 visuals
    build_all_images(scenes, master_tokens)

    # 4. Generate exact synced subtitles
    build_subtitles(scenes)

    # 5. Save manifest for inspection/debugging
    MANIFEST_PATH.write_text(json.dumps(plan, indent=2), encoding="utf-8")

    # 6. Render scene clips & assemble final 1080p MP4
    clip_paths = render_scene_clips(scenes)
    assemble_final_video(clip_paths)


if __name__ == "__main__":
    main()
