"""Recompute the true offered load of the trials of an earlier grid.

Until the forwarding tables of ``Network`` were used to choose the traffic, the load of
a trial was estimated on paths computed apart, which may differ from those of the
simulation where several paths have the same cost (mostly in the Barabasi-Albert
networks). This script rebuilds the network and the flows of every trial from its
configuration and seed, follows the flows with ``Network.next_hop`` (the forwarding
tables of the simulation) and adds to ``results.csv`` the offered utilization that the
busiest links really received. Nothing is simulated again: the rate of the flows is
read from the results.

The new columns are ``true_util_max`` (busiest link), ``true_util_max_core``,
``true_util_max_access``, ``true_max_flows_per_link`` and ``true_busiest_is_access``.
The original file is kept as ``results.csv.bak``.

Usage::

    python recompute_load.py                                    # default grid
    python recompute_load.py ~/eclypse-sim/ray/network_pilot/results.csv
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import pandas as pd
from experiment import (
    build_network,
    choose_flows,
    flows_per_link,
    packets_per_step_capacity,
    reachable_hosts,
)

DEFAULT_RESULTS = (
    Path.home() / "eclypse-sim" / "ray" / "network_grid_core" / "results.csv"
)

# Parameters that decide the network and the flows of a trial (not the load)
NETWORK_KEYS = [
    "topology",
    "routers",
    "seed",
    "flows",
    "host_bandwidth_mbps",
    "ba_m",
    "er_degree_factor",
]


def trial_config(row: pd.Series) -> dict:
    """Return the configuration of a trial from its row of ``results.csv``."""
    config = {
        key.removeprefix("config/"): value
        for key, value in row.items()
        if key.startswith("config/")
    }
    config["routers"] = int(config["routers"])
    config["seed"] = int(config["seed"])
    config["flows"] = int(config["flows"])
    config["ba_m"] = int(config["ba_m"])
    # Earlier grids did not set the access bandwidth: the builders default to 100
    if pd.isna(config.get("host_bandwidth_mbps", float("nan"))):
        config["host_bandwidth_mbps"] = 100.0
    return config


def per_unit_load(config: dict) -> dict:
    """Return the offered utilization of the loaded links for one packet per step.

    The network and the flows are rebuilt as in the trial, and the flows are
    followed with the forwarding tables of the simulation.
    """
    net = build_network(config)
    pairs = choose_flows(reachable_hosts(net), config)
    on_link, _ = flows_per_link(net, pairs)
    hosts = set(net.hosts)
    return {
        "per_unit": {
            link: n / packets_per_step_capacity(net.edges[link], config)
            for link, n in on_link.items()
        },
        "on_link": on_link,
        "hosts": hosts,
    }


def main():
    """Add the true offered load to the results of a grid."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "results", nargs="?", default=str(DEFAULT_RESULTS), help="results.csv"
    )
    path = Path(parser.parse_args().results).expanduser()
    df = pd.read_csv(path)
    start = time.perf_counter()

    # The loads and queue sizes of a network share its flows: one rebuild each
    cache: dict[tuple, dict] = {}
    columns: dict[str, list] = {
        "true_util_max": [],
        "true_util_max_core": [],
        "true_util_max_access": [],
        "true_max_flows_per_link": [],
        "true_busiest_is_access": [],
    }
    for i, (_, row) in enumerate(df.iterrows(), 1):
        config = trial_config(row)
        key = tuple(config.get(k) for k in NETWORK_KEYS)
        if key not in cache:
            cache[key] = per_unit_load(config)
            label = ", ".join(
                f"{k}={v}" for k, v in zip(NETWORK_KEYS, key, strict=True)
            )
            print(f"[{i}/{len(df)}] network {len(cache)}: {label}")
        info = cache[key]
        offered = {
            link: row["rate_per_flow"] * u for link, u in info["per_unit"].items()
        }
        access = {
            link: u
            for link, u in offered.items()
            if link[0] in info["hosts"] or link[1] in info["hosts"]
        }
        core = {link: u for link, u in offered.items() if link not in access}
        busiest = max(offered, key=offered.get)
        columns["true_util_max"].append(offered[busiest])
        columns["true_util_max_core"].append(max(core.values(), default=0.0))
        columns["true_util_max_access"].append(max(access.values(), default=0.0))
        columns["true_max_flows_per_link"].append(max(info["on_link"].values()))
        columns["true_busiest_is_access"].append(busiest in access)

    for name, values in columns.items():
        df[name] = values
    backup = path.with_name(path.name + ".bak")
    if not backup.exists():
        shutil.copy2(path, backup)
    df.to_csv(path, index=False)
    print(
        f"{len(df)} trials, {len(cache)} networks, "
        f"{time.perf_counter() - start:.1f} s; saved to {path} (backup {backup.name})"
    )


if __name__ == "__main__":
    main()
