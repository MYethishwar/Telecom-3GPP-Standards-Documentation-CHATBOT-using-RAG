"""Operator CLI: `tgpp ingest`, `tgpp ask`, `tgpp serve`.

Thin by design -- every command is a few lines that call straight into the
library modules (`ingest.pipeline`, `qa`, `service.app`). The CLI's only
job is argument parsing and human-readable output; none of the actual
pipeline logic lives here, so nothing behaves differently when driven from
the terminal versus the API versus a test.
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from tgpp_rag.logging import configure_logging
from tgpp_rag.settings import get_settings

app = typer.Typer(help="3GPP Standards RAG -- operator CLI", no_args_is_help=True)
console = Console()


@app.command()
def ingest(
    raw_dir: Path = typer.Option(Path("data/raw"), help="Where to cache downloaded spec archives"),
) -> None:
    """Fetch the curated 5G-core spec set, parse, chunk, and index it."""
    from tgpp_rag.ingest.pipeline import run_ingestion

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)

    counts = run_ingestion(raw_dir=raw_dir)
    table = Table(title="Ingestion summary")
    table.add_column("Spec")
    table.add_column("Chunks", justify="right")
    for spec_id, count in sorted(counts.items()):
        table.add_row(spec_id, str(count))
    table.add_row("TOTAL", str(sum(counts.values())), style="bold")
    console.print(table)


@app.command()
def ask(
    question: str, spec: list[str] = typer.Option(None, help="Restrict to these spec IDs")
) -> None:
    """Ask one question against the indexed corpus and print the verified answer."""
    from tgpp_rag.qa import answer_question

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)

    result = answer_question(question, spec_id_override=spec or None)
    console.print(
        f"\n[bold]Status:[/bold] {result.answer.status.value}  "
        f"[bold]Confidence:[/bold] {result.answer.confidence:.0%}\n"
    )
    console.print(result.answer.text or f"[dim]{result.answer.abstain_reason}[/dim]")
    if result.answer.citations:
        console.print("\n[bold]Sources:[/bold]")
        for c in result.answer.citations:
            console.print(f"  {c.marker} {c.label}")


@app.command()
def serve(host: str = "0.0.0.0", port: int = 8000, reload: bool = False) -> None:
    """Run the FastAPI service with uvicorn."""
    import uvicorn

    uvicorn.run("tgpp_rag.service.app:app", host=host, port=port, reload=reload)


@app.command(name="eval")
def run_eval(
    dataset: Path = typer.Option(Path("evals/golden_set.jsonl")),
    adversarial: Path = typer.Option(Path("evals/adversarial_set.jsonl")),
    output: Path = typer.Option(Path("evals/results/latest.json")),
) -> None:
    """Run the evaluation harness and print the metrics summary."""
    from tgpp_rag.eval.run_eval import run_full_eval

    settings = get_settings()
    configure_logging(settings.log_level, settings.log_json)

    report = run_full_eval(dataset, adversarial, output)
    console.print_json(data=report)


if __name__ == "__main__":
    app()
