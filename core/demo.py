"""Describe a paired experiment once for the CLI and the local Gradio interface."""

from collections.abc import Callable
from dataclasses import dataclass
from html import escape
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import yaml

from core.app import launch
from core.cli import replay_parser
from core.config import RunConfig, load_config
from core.runner import RunResult

SEEDS = (11, 22, 33)

CSS = """
.gradio-container { width: 100% !important; max-width: 1240px !important; margin-inline: auto; }
.sf-head { padding: 3px 0 0; }
.sf-head h1 { font-size: clamp(1.65rem, 3vw, 2.25rem); letter-spacing: -.035em; margin: 8px 0; }
.sf-head b { color: var(--primary-700); font-size: .78rem; letter-spacing: .15em; }
.dark .sf-head b { color: var(--primary-300); }
.sf-head p, .sf-score p { margin: 5px 0; }
.sf-panel { border: 1px solid var(--border-color-primary); border-radius: 14px;
            padding: 16px; gap: 12px; }
.sf-panel .form { gap: 12px; border: 0; background: transparent; box-shadow: none; }
.sf-panel .form > .block { padding: 0; background: transparent; border: 0; box-shadow: none; }
.sf-preview img { object-fit: contain; width: 100%; }
.sf-score .scroll { overflow-x: auto; }
.sf-score table { font-size: .93rem; width: 100%; font-variant-numeric: tabular-nums; }
.sf-score :is(td, th) { text-align: right; padding: 8px;
                     border-bottom: 1px solid var(--border-color-primary); }
.sf-score :is(td, th):first-child { text-align: left; min-width: 8rem; }
.sf-score th { font-weight: 600; }
.sf-score td { white-space: nowrap; }
.sf-score .context { color: var(--body-text-color-subdued); font-size: .87rem; }
"""


@dataclass(frozen=True)
class Config(RunConfig):
    group: str = ""
    baseline: str = "b2"


@dataclass(frozen=True)
class Demo:
    project: Path
    title: str
    description: str
    groups: dict[str, str]
    baselines: dict[str, str]
    metrics: dict[str, str]
    objective: str
    unit: str
    simulate: Callable[..., RunResult]

    @property
    def config(self):
        return self.project / "config.yaml"

    def settings(self, path=None, **overrides) -> Config:
        cfg = load_config(path or self.config, Config, **overrides)
        if cfg.seed not in SEEDS or cfg.baseline not in self.baselines:
            raise ValueError("Unsupported policy or baseline")
        if cfg.group not in self.groups:
            raise ValueError(f"Unknown scenario group {cfg.group}")
        return cfg


def run_cli(demo: Demo):
    parser = replay_parser(demo.title, demo.config)
    parser.add_argument("--group", choices=demo.groups)
    parser.add_argument("--baseline", choices=demo.baselines)
    options = vars(parser.parse_args())
    try:
        cfg = demo.settings(options.pop("config"), **options)
        start = perf_counter()
        result = demo.simulate(**vars(cfg))
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    for row in result.table:
        print(row["method"], " | ".join(f"{k}={row[k]:.5g}" for k in demo.metrics))
    print(f"{result.frames} frames, JSON and CSV in {perf_counter() - start:.2f} s")
    for path in (result.video_path, result.summary_path, result.table_path):
        print(path)


def number(value):
    return f"{value:,.4f}".rstrip("0").rstrip(".")


def comparison(demo: Demo, cfg: Config, table: list[dict]) -> str:
    model, rule = table
    diff = model[demo.objective] - rule[demo.objective]
    change = "lower" if diff < 0 else "higher"
    unit = "percentage points" if demo.unit == "%" else escape(demo.unit)
    outcome = f"{number(abs(diff))} {unit} {change} than" if diff else "tied with"
    summary = f"{escape(demo.metrics[demo.objective])}: CEM is {outcome} the baseline."
    headers = "".join(f"<th>{escape(v)}</th>" for v in demo.metrics.values())
    rows = []
    for label, row in [(f"CEM · {cfg.seed}", model), (demo.baselines[cfg.baseline], rule)]:
        cells = "".join(f"<td>{number(row[k])}</td>" for k in demo.metrics)
        rows.append(f'<tr><th scope="row">{escape(label)}</th>{cells}</tr>')
    return (
        f'<p class="context">Case {cfg.case} · {escape(demo.groups[cfg.group])}</p>'
        f'<p><strong>{summary}</strong></p><div class="scroll"><table>'
        f"<thead><tr><th>Controller</th>{headers}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def run_case(demo: Demo, case: int, group: str, seed: int, baseline: str):
    import gradio as gr

    if case is None or not 0 <= case <= 9_999_999 or int(case) != case:
        raise gr.Error("Enter a case ID as an integer from 0 to 9,999,999.")
    if seed not in SEEDS or group not in demo.groups or baseline not in demo.baselines:
        raise gr.Error("Choose one of the available scenarios, seeds and baselines.")
    defaults = demo.settings()
    cfg = demo.settings(
        case=int(case),
        group=group,
        seed=int(seed),
        baseline=baseline,
        output_dir=defaults.output_dir / "app" / uuid4().hex,
    )
    result = demo.simulate(**vars(cfg))
    return (
        str(result.video_path),
        comparison(demo, cfg, result.table),
        str(result.table_path),
        str(result.summary_path),
        gr.update(visible=False),
        gr.update(visible=True),
    )


def panel(demo: Demo, *, api_name="simulate"):
    import gradio as gr

    cfg = demo.settings()
    poster = demo.project.parents[1] / "assets" / demo.project.name / "demo.gif"
    gr.HTML(
        f"<b>SIMFORGE &nbsp; / &nbsp; CEM</b><h1>{escape(demo.title)}</h1>"
        f"<p>{escape(demo.description)}</p>",
        elem_classes="sf-head",
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=2, min_width=280, elem_classes="sf-panel"):
            gr.Markdown("### Simulation settings")
            group = gr.Dropdown(
                [(v, k) for k, v in demo.groups.items()], value=cfg.group, label="Scenario"
            )
            case = gr.Number(
                label="Case ID", value=cfg.case, precision=0, minimum=0, maximum=9_999_999
            )
            seed = gr.Radio(list(SEEDS), value=cfg.seed, label="CEM training seed")
            baseline = gr.Dropdown(
                [(v, k) for k, v in demo.baselines.items()], value=cfg.baseline, label="Baseline"
            )
            submit = gr.Button("Run simulation", variant="primary")
        with gr.Column(scale=5, min_width=300):
            with gr.Column() as preview:
                gr.Markdown("### Preview")
                if poster.is_file():
                    gr.Image(
                        value=str(poster),
                        type="filepath",
                        interactive=False,
                        show_label=False,
                        buttons=[],
                        elem_classes="sf-preview",
                    )
                gr.Markdown(
                    "Select **Run simulation** to compare both controllers on the same case."
                )
            with gr.Column(visible=False) as results:
                video = gr.Video(interactive=False, buttons=["download"], show_label=False)
                stats = gr.HTML(elem_classes="sf-score")
                with gr.Row():
                    csv = gr.DownloadButton("Download CSV table")
                    report = gr.DownloadButton("Download JSON report")
            with gr.Accordion("How to read the results", open=False):
                gr.Markdown(
                    f"The primary metric is **{demo.metrics[demo.objective]}**. Lower is better. "
                    "The cross-entropy method (CEM) learns its control coefficients in "
                    "simulation. The learned policy is on the left, the baseline on the right.\n\n"
                    "Keep the case ID and scenario fixed to compare seeds on identical inputs. "
                    "A single case can differ from the average over the full benchmark."
                )

    def submit_case(case, group, seed, baseline):
        return run_case(demo, case, group, seed, baseline)

    submit.click(
        submit_case,
        inputs=[case, group, seed, baseline],
        outputs=[video, stats, csv, report, preview, results],
        api_name=api_name,
        concurrency_limit=1,
        concurrency_id="replays",
        show_progress="minimal",
    )


def build_app(demo: Demo):
    import gradio as gr

    with gr.Blocks(title=f"{demo.title} · Simforge", analytics_enabled=False) as app:
        panel(demo)
    return app


def app_main(demo: Demo, port: int | None = None):
    launch(lambda: build_app(demo), port=port, css=CSS)
