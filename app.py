"""Open all simulations in one local Gradio app or launch a single project."""

from importlib import import_module
from pathlib import Path

from core.app import app_parser, launch
from core.demo import CSS

PROJECTS = Path(__file__).resolve().parent / "projects"


def catalog():
    return sorted(p.parent.name for p in PROJECTS.glob("*/app.py"))


def project(name):
    return import_module(f"simforge.{name.replace('-', '_')}.app")


def build_app():
    import gradio as gr

    with gr.Blocks(title="Simforge", analytics_enabled=False) as app:
        with gr.Tabs():
            for name in catalog():
                module = project(name)
                with gr.Tab(module.TITLE):
                    module.panel(api_name=name.replace("-", "_"))
    return app


def main():
    parser = app_parser("Simforge")
    parser.add_argument("--project", choices=catalog(), help="Open only this demo")
    args = parser.parse_args()
    if args.project:
        project(args.project).main(port=args.port)
    else:
        launch(build_app, port=args.port, css=CSS)


if __name__ == "__main__":
    main()
