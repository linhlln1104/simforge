"""Launch the optional Gradio UI on the loopback interface only."""

import argparse
import os
from collections.abc import Callable


def app_parser(title: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("--port", type=int, help="Local HTTP port (default: first free from 7860)")
    return parser


def launch(build: Callable, *, port: int | None = None, css: str = "") -> None:
    if port is not None and not 1 <= port <= 65535:
        raise SystemExit("Port must be between 1 and 65535.")

    # Set these before Gradio can initialize any background services.
    os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
    os.environ["GRADIO_RUN_HISTORY"] = "False"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    import gradio as gr

    theme = gr.themes.Base(
        primary_hue="teal",
        secondary_hue="cyan",
        neutral_hue="slate",
        font=["system-ui", "sans-serif"],
        font_mono=["ui-monospace", "monospace"],
    ).set(
        button_primary_background_fill="#08685f",
        button_primary_background_fill_hover="#07534d",
        button_primary_text_color="white",
        button_primary_text_color_hover="white",
        block_radius="12px",
    )
    build().launch(
        server_name="127.0.0.1",
        server_port=port,
        share=False,
        enable_monitoring=False,
        footer_links=[],
        theme=theme,
        css=css,
    )
