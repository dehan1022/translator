"""Video link / file -> Sinhala subtitles (.srt)

Install:  pip install -U "yt-dlp[default]" deno faster-whisper deep-translator gradio
Run:      python sinhala_subtitle_app.py
"""
import os
import tempfile
import time

import ctranslate2
import gradio as gr
import yt_dlp
from deep_translator import GoogleTranslator
from faster_whisper import WhisperModel

HAS_GPU = ctranslate2.get_cuda_device_count() > 0
model = None


def get_model():
    global model
    if model is None:
        model = WhisperModel(
            "large-v3" if HAS_GPU else "small",
            device="cuda" if HAS_GPU else "cpu",
            compute_type="float16" if HAS_GPU else "int8",
        )
    return model


def download_audio(url, folder):
    options = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(folder, "audio.%(ext)s"),
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)
        return ydl.prepare_filename(info)


def srt_time(seconds):
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def to_sinhala(translator, text):
    """Returns (text, ok). Keeps the original line if translation fails."""
    for attempt in range(3):
        try:
            result = translator.translate(text)
            if result:
                return result, True
        except Exception:
            time.sleep(2 * (attempt + 1))
    return text, False


def make_subtitles(url, uploaded, progress=gr.Progress()):
    url = (url or "").strip()
    if not url and not uploaded:
        raise gr.Error("Video link එකක් දාන්න, නැත්නම් file එකක් upload කරන්න.")

    folder = tempfile.mkdtemp()
    if uploaded:
        path = uploaded
    else:
        progress(0, desc="Audio එක download වෙනවා...")
        try:
            path = download_audio(url, folder)
        except Exception as e:
            raise gr.Error(f"Download කරන්න බැරි වුණා. File එක upload කරලා බලන්න. ({e})")

    progress(0.1, desc="Audio එක අහනවා...")
    segments, info = get_model().transcribe(path, vad_filter=True)

    translator = GoogleTranslator(source="auto", target="si")
    blocks, failed = [], 0
    for segment in segments:
        text = segment.text.strip()
        if not text:
            continue
        if info.language != "si":
            text, ok = to_sinhala(translator, text)
            failed += not ok
        blocks.append(
            f"{len(blocks) + 1}\n"
            f"{srt_time(segment.start)} --> {srt_time(segment.end)}\n"
            f"{text}\n"
        )
        done = min(segment.end / max(info.duration, 1), 1)
        progress(0.1 + 0.9 * done, desc="Subtitle හදනවා...")

    if not blocks:
        raise gr.Error("කතා කරන හඬක් හොයාගන්න බැරි වුණා.")
    if failed:
        gr.Warning(f"පේළි {failed}ක් translate වුණේ නැහැ. ඒවා මුල් භාෂාවෙන් තියෙනවා.")

    srt = "\n".join(blocks)
    srt_path = os.path.join(folder, "sinhala_subtitles.srt")
    with open(srt_path, "w", encoding="utf-8") as f:
        f.write(srt)
    return srt_path, srt


with gr.Blocks(title="සිංහල Subtitle") as app:
    gr.Markdown("# සිංහල Subtitle හදන්න\nVideo link එකක් දාන්න, නැත්නම් file එකක් upload කරන්න.")
    link = gr.Textbox(label="Video link", placeholder="https://...")
    upload = gr.File(label="හෝ video/audio file එක", type="filepath")
    button = gr.Button("Subtitle හදන්න", variant="primary")
    output_file = gr.File(label="SRT file එක download කරන්න")
    preview = gr.Textbox(label="Preview", lines=15)
    button.click(make_subtitles, [link, upload], [output_file, preview])

if __name__ == "__main__":
    app.queue().launch(share="COLAB_RELEASE_TAG" in os.environ)
