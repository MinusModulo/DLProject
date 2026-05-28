from __future__ import annotations

import shutil
import sys
import time
import os
import socket
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vocalbridge.audio_io import ensure_dir
from vocalbridge.pipeline import run_pipeline


def _free_port(start: int = 7860, end: int = 7899) -> int:
    requested = os.environ.get("GRADIO_SERVER_PORT") or os.environ.get("PORT")
    if requested:
        return int(requested)
    for port in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    raise OSError(f"No free localhost port in {start}-{end}")


def _run(a_file, b_file):
    session = ROOT / "outputs" / "sessions" / f"web_{time.strftime('%Y%m%d_%H%M%S')}"
    upload = ensure_dir(session / "uploads")
    a = upload / Path(a_file).name
    b = upload / Path(b_file).name
    shutil.copy2(a_file, a)
    shutil.copy2(b_file, b)
    best = run_pipeline(a, b, session, samples_per_vocal=2, backend="anyaccomp")
    final = session / "final" / "final.wav"
    return str(final), str(session), str(best)


def main() -> None:
    try:
        import gradio as gr
    except Exception as exc:
        raise SystemExit(f"Install gradio to run the web demo: {exc}")
    with gr.Blocks(title="VocalBridgeFM-TF") as demo:
        gr.Markdown("# VocalBridgeFM-TF")
        with gr.Row():
            a = gr.Audio(label="Song A", type="filepath")
            b = gr.Audio(label="Song B", type="filepath")
        run = gr.Button("Run pipeline")
        final = gr.Audio(label="Final", type="filepath")
        session = gr.Textbox(label="Session directory")
        info = gr.Textbox(label="Best candidate metadata")
        run.click(_run, inputs=[a, b], outputs=[final, session, info])
    demo.launch(server_name="127.0.0.1", server_port=_free_port())


if __name__ == "__main__":
    main()
