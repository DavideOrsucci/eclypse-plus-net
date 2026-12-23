"""Run the Network benchmark as a Ray Tune grid search.

Each trial of the grid defined in ``search_space.py`` runs one simulation in a Ray
worker, writes the ECLYPSE outputs in its trial folder and reports its metrics to Ray
Tune. At the end, the metrics of all the trials are saved in ``results.csv`` in the
experiment folder.

Usage::

    python main.py                     # local Ray instance, all the cores
    python main.py --address auto      # existing Ray cluster
    python main.py --suite pilot       # one seed: where the network saturates
    python main.py --suite telemetry --max-concurrent 3   # cost of the telemetry
    python main.py --smoke             # small trials without Ray, to check the setup
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

from experiment import (
    TOPOLOGIES,
    run_trial,
)

from eclypse.utils.defaults import get_default_sim_path

HERE = Path(__file__).resolve().parent
SUITES = {
    "grid": "network_grid_core",
    "pilot": "network_pilot",
    "telemetry": "network_telemetry",
}
"""Suites of trials and the default name of their experiment folder."""


def network_grid(config: dict):
    """Ray Tune trainable: run one trial and report its metrics."""
    from ray import tune  # noqa: PLC0415 (imported in the Ray worker)

    output_dir = Path(tune.get_context().get_trial_dir()) / "output"
    tune.report(run_trial(config, output_dir))


def run_grid(args: argparse.Namespace):
    """Run the whole grid with Ray Tune and save the results."""
    import ray  # noqa: PLC0415 (Ray is needed only for the grid)
    from ray import tune  # noqa: PLC0415
    from search_space import (  # noqa: PLC0415 (imports Ray)
        pilot_space,
        search_space,
        telemetry_space,
    )

    spaces = {"grid": search_space, "pilot": pilot_space, "telemetry": telemetry_space}

    # The worker processes import `experiment` from this folder
    ray.init(
        address=args.address,
        runtime_env={"working_dir": str(HERE), "excludes": ["*.ipynb", "__pycache__"]},
    )

    tuner = tune.Tuner(
        tune.with_resources(network_grid, {"cpu": args.cpus_per_trial}),
        param_space=spaces[args.suite],
        # Limit on the trials running together (0: one per `cpus_per_trial` CPUs)
        tune_config=tune.TuneConfig(max_concurrent_trials=args.max_concurrent or None),
        run_config=tune.RunConfig(
            name=args.name, storage_path=str(Path(args.storage).resolve())
        ),
    )
    start = time.perf_counter()
    results = tuner.fit()
    print(f"Elapsed time: {time.perf_counter() - start:.1f} s")

    if results.errors:
        print(f"{len(results.errors)} trials failed; see their error.txt files.")
    df = results.get_dataframe()
    output = Path(args.storage).resolve() / args.name / "results.csv"
    df.to_csv(output, index=False)
    print(f"Results of {len(df)} trials saved to {output}")


def run_smoke():
    """Run one small trial per topology, and one with telemetry, without Ray."""
    config = {
        "routers": 64,
        "load": 0.5,
        "seed": 1,
        "flows": 50,
        "packet_size_bytes": 1500,
        "steps": 20,
        "step_duration_s": 0.01,
        "warmup_steps": 5,
        "queue_margin": 1.0,
        "host_bandwidth_mbps": 1000.0,
        "ba_m": 2,
        "er_degree_factor": 1.5,
        "telemetry": False,
    }
    with tempfile.TemporaryDirectory() as tmp:
        for topology in TOPOLOGIES:
            metrics = run_trial({**config, "topology": topology}, Path(tmp) / topology)
            print(
                f"{topology:>11}: {metrics['n_routers']} routers, "
                f"{metrics['n_hosts']} hosts, {metrics['sim_time_s']:.2f} s, "
                f"{metrics['delivered']}/{metrics['generated']} packets delivered, "
                f"utilization offered {metrics['offered_util_max']:.2f} / "
                f"measured {metrics['util_max']:.2f} (max), busiest link "
                f"{'access' if metrics['busiest_is_access'] else 'core'}"
            )
        metrics = run_trial(
            {**config, "topology": "scale_free", "telemetry": "json"},
            Path(tmp) / "telemetry",
        )
        print(
            f"  telemetry: {metrics['sim_time_s']:.2f} s, "
            f"{metrics['telemetry_rows']} rows in "
            f"{metrics['metric_time_s'] * 1000:.1f} ms, "
            f"{metrics['report_mb']:.2f} MB written (JSON)"
        )


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--address",
        default=None,
        help="address of an existing Ray cluster ('auto' to find it); "
        "by default a local Ray instance is started",
    )
    parser.add_argument(
        "--cpus-per-trial", type=float, default=1, help="CPUs reserved for each trial"
    )
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=0,
        help="maximum number of trials running together (default: no limit beyond "
        "the CPUs); lower it if the machine runs out of memory",
    )
    parser.add_argument(
        "--storage",
        default=str(get_default_sim_path() / "ray"),
        help="folder where Ray Tune stores the experiment",
    )
    parser.add_argument(
        "--suite",
        choices=list(SUITES),
        default="grid",
        help="grid: the main grid; pilot: one seed and finer loads, to check where "
        "the network saturates; telemetry: the cost of the per-hop telemetry",
    )
    parser.add_argument(
        "--name",
        default=None,
        help="experiment name (default: network_grid_core, network_pilot or "
        "network_telemetry)",
    )
    parser.add_argument(
        "--smoke", action="store_true", help="run a quick check without Ray"
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    arguments.name = arguments.name or SUITES[arguments.suite]
    if arguments.smoke:
        run_smoke()
    else:
        run_grid(arguments)
