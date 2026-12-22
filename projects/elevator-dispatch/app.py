"""Compare a saved DQN and a dispatch rule on one shared passenger schedule."""

from pathlib import Path
from uuid import uuid4

from core.app import app_parser, launch
from core.demo import CSS

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "outputs" / "elevator-dispatch" / "app"
PREVIEW = ROOT / "assets" / "elevator-dispatch" / "demo.gif"
TITLE = "Elevator dispatch"
TRAFFIC = {
    "mixed": "Mixed traffic",
    "up": "Up peak",
    "down": "Down peak",
    "reversal": "Direction reversal",
}
RULES = {"b1": "Pickup ETA", "b2": "Marginal delay"}


def seconds(x: float) -> str:
    return f"{x:.2f} s"


def comparison(rows: list[dict], seed: int, baseline: str) -> str:
    agent, rule = rows
    delta = agent["wait"] - rule["wait"]
    if delta == 0:
        summary = "Both controllers have the same mean wait."
    else:
        change = "reduces" if delta < 0 else "increases"
        summary = f"DQN {change} the mean wait by {seconds(abs(delta))} against the baseline."
    methods = [f"DQN · {seed}", RULES[baseline]]
    body = "".join(
        f'<tr><th scope="row">{name}</th><td>{seconds(row["wait"])}</td>'
        f"<td>{row['p95']} s</td><td>{row['peak']} s</td>"
        f"<td>{seconds(row['journey'])}</td></tr>"
        for name, row in zip(methods, rows, strict=True)
    )
    return f"""
    <p><strong>{summary}</strong></p>
    <div class="scroll"><table>
      <thead><tr><th>Controller</th><th>Mean wait</th><th>P95 wait</th>
        <th>Longest wait</th><th>Mean journey</th></tr></thead>
      <tbody>{body}</tbody>
    </table></div>
    <p class="context">At least 95% of passengers board within the P95 wait.
    Journey time runs from the hall call to the destination floor.</p>
    """


def run_case(case: int, group: str, intensity: float, seed: int, baseline: str):
    import gradio as gr

    from simforge.elevator_dispatch.run import simulate

    if case is None or not 0 <= case <= 9_999_999 or case != int(case):
        raise gr.Error("Enter a schedule ID as an integer from 0 to 9,999,999.")
    if group not in TRAFFIC or baseline not in RULES or seed not in (11, 22, 33):
        raise gr.Error("Choose one of the available traffic patterns, baselines and seeds.")
    if intensity is None or not 0.5 <= intensity <= 1.3:
        raise gr.Error("Choose a traffic intensity from 0.5 to 1.3.")

    result = simulate(
        case=int(case),
        group=group,
        intensity=float(intensity),
        seed=int(seed),
        baseline=baseline,
        output_dir=OUTPUT / uuid4().hex,
    )
    n = result.table[0]["n"]
    context = f"Schedule {int(case)} · {TRAFFIC[group]} · {intensity:.2f}× · {n} passengers"
    stats = f'<p class="context">{context}</p>' + comparison(result.table, int(seed), baseline)
    return (
        str(result.video_path),
        stats,
        str(result.table_path),
        str(result.summary_path),
        gr.update(visible=False),
        gr.update(visible=True),
    )


def panel(*, api_name="simulate"):
    import gradio as gr

    gr.HTML(
        f"<b>SIMFORGE &nbsp; / &nbsp; DOUBLE DQN</b><h1>{TITLE}</h1>"
        "<p>Two six-seat cars serve eight floors. "
        "Compare two dispatch policies on the same passenger schedule.</p>",
        elem_classes="sf-head",
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=2, min_width=285, elem_classes="sf-panel"):
            gr.Markdown("### Simulation settings")
            group = gr.Dropdown(
                [(label, code) for code, label in TRAFFIC.items()],
                value="mixed",
                label="Traffic pattern",
            )
            intensity = gr.Slider(0.5, 1.3, value=1.0, step=0.05, label="Intensity (× base rate)")
            case = gr.Number(
                label="Schedule ID",
                value=42,
                precision=0,
                minimum=0,
                maximum=9_999_999,
            )
            seed = gr.Radio([11, 22, 33], value=11, label="DQN training seed")
            baseline = gr.Dropdown(
                [(label, code) for code, label in RULES.items()],
                value="b2",
                label="Baseline",
            )
            submit = gr.Button("Run simulation", variant="primary")
        with gr.Column(scale=5, min_width=300):
            with gr.Column() as preview:
                gr.Markdown("### Preview")
                if PREVIEW.is_file():
                    gr.Image(
                        value=str(PREVIEW),
                        type="filepath",
                        interactive=False,
                        show_label=False,
                        buttons=[],
                        elem_classes="sf-preview",
                    )
                gr.Markdown(
                    "Select **Run simulation** to watch the replay, compare passenger waits "
                    "and download the results for this schedule."
                )
            with gr.Column(visible=False) as results:
                video = gr.Video(
                    label="DQN and baseline",
                    interactive=False,
                    buttons=["download"],
                    show_label=False,
                )
                stats = gr.HTML(elem_classes="sf-score")
                with gr.Row():
                    csv = gr.DownloadButton("Download CSV table")
                    report = gr.DownloadButton("Download JSON report")
            with gr.Accordion("How to read the results", open=False):
                gr.Markdown(
                    "Passengers arrive for 8 minutes. The simulation then runs until everyone "
                    "reaches their floor. A wait ends only when the passenger boards.\n\n"
                    "**Pickup ETA** weighs the expected pickup time and the car load. "
                    "**Marginal delay** also weighs the effect on other passengers. "
                    "**Direction reversal** switches from up to down traffic after 4 minutes.\n\n"
                    "Keep the schedule ID, traffic pattern and intensity fixed to replay the same "
                    "case. Each run evaluates a single simulated case."
                )
    submit.click(
        run_case,
        inputs=[case, group, intensity, seed, baseline],
        outputs=[video, stats, csv, report, preview, results],
        api_name=api_name,
        concurrency_id="replays",
        concurrency_limit=1,
        show_progress="minimal",
    )


def build_app():
    import gradio as gr

    with gr.Blocks(title=f"{TITLE} · Simforge", analytics_enabled=False) as app:
        panel()
    return app


def main(port: int | None = None):
    launch(build_app, port=port, css=CSS)


if __name__ == "__main__":
    main(app_parser(TITLE).parse_args().port)
