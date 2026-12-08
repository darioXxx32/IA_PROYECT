"""Process and round telemetry for the local HTTP experiment dashboard."""
import json
from pathlib import Path
from threading import Event
from time import monotonic

from federated.monitoring.live_status import StatusReporter, write_json_atomic


def prepare_http_status(config: dict, output_dir: Path) -> list[str]:
    if not config.get("http_live_status"):
        return []
    directory = output_dir / "live"
    write_json_atomic(directory / "stage.json", {"phase": "preparing"})
    return ["--status-dir", str(directory)]


def read_http_snapshot(folder: Path, num_clients: int,
                       first_stage: str = "fixed") -> tuple[str, list[dict], list[dict]]:
    def read(path: Path) -> dict:
        try:
            data = json.loads(path.read_bytes())
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    stage = "rotating" if (folder / "rotating/live/stage.json").is_file() else first_stage
    live = folder / stage / "live"
    rounds = [row for path in sorted((live / "rounds").glob("round-*.json")) if (row := read(path))]
    workers = []
    for index in range(1, num_clients + 1):
        farm = f"farm-{index}"
        workers.append(dict(read(live / "workers" / f"{farm}.json"), farm_id=farm))
    return stage, rounds, workers


def print_http_progress(folder: Path, config: dict, done: Event, first_stage: str) -> None:
    started = monotonic()
    last_line, last_printed = "", started
    while not done.is_set():
        stage, rounds, workers = read_http_snapshot(folder, config["num_clients"], first_stage)
        current = rounds[-1] if rounds else {}
        round_number = current.get("round")
        stage_name = "Rotating HTTP" if stage == "rotating" else "Fixed HTTP"
        if round_number is None:
            ready = sum(worker.get("phase") == "ready" for worker in workers)
            line = f"[{stage_name}] Preparing data and starting farms | ready {ready}/{len(workers)}"
        else:
            leader = current.get("aggregator_id") or "fixed coordinator"
            farms = []
            for worker in workers:
                farm = worker["farm_id"]
                if farm in current.get("failures", {}) or worker.get("phase") == "dropped":
                    state = "HTTP 503" if worker.get("phase") == "dropped" else "failed"
                elif farm in current.get("accepted_farms", []):
                    state = "update accepted"
                elif worker.get("round") == round_number and worker.get("phase") == "training":
                    state = f"epoch {worker['epoch']}/{worker['local_epochs']}"
                else:
                    state = "waiting"
                farms.append(f"{farm}: {state}")
            version = sum("metrics" in row for row in rounds)
            model = f"v{version} committed" if version else "initial model v0"
            line = (f"[{stage_name}] Round {round_number}/{config['rounds']} | {leader} | "
                    f"{model} | {current['event']} | " + " | ".join(farms))
        now = monotonic()
        if line != last_line or now - last_printed >= 5:
            print(f"{line} ({now - started:.0f}s)", flush=True)
            last_line, last_printed = line, now
        done.wait(1)


class HttpRoundStatus:
    def __init__(self, directory: Path | None, run_id: str, number: int,
                 *, leader: str | None = None):
        self.reporter = None
        if directory is not None:
            self.reporter = StatusReporter(
                directory / "rounds" / f"round-{number:04d}.json",
                run_id=run_id, round=number, aggregator_id=leader,
                phase="collecting", accepted_farms=[], failures={},
                event=f"Round {number}: waiting for local updates",
            )

    def update(self, **fields) -> None:
        if self.reporter is not None:
            self.reporter.update(**fields)

    def commit(self, row: dict, losses: dict) -> None:
        if self.reporter is not None:
            self.update(phase="committed", event=f"Round {row['round']} committed",
                        metrics=dict(row, accepted_client_losses=losses))
