"""One trial of the Network benchmark: build a network, simulate traffic, measure.

The module does not depend on Ray: :func:`run_trial` receives the configuration of the
trial and the folder where ECLYPSE writes its outputs, and returns the metrics of the
trial as a dictionary.

The load of a trial is set by ``load``, the offered utilization of the most loaded
link: the rate of the flows is chosen so that, along the minimum-cost paths used by the
forwarding tables, the busiest link receives ``load`` times the packets it can transmit
in a step. Queues can be sized per link from the bandwidth (``queue_margin``), so that
each queue holds the packets its link transmits in a step: the packets of a step reach
a link together, at the start of the step.

With ``telemetry``, the trial also registers ``RoutingMetric``, which reports one row
per hop, and measures what it costs: the time spent in the metric itself and the size
of the files written by ECLYPSE. The cost of writing the files is the difference in
execution time with the same trial run without telemetry.
"""

from __future__ import annotations

import math
import random
import shutil
import time
from pathlib import Path
from collections import Counter
from itertools import compress
from typing import TYPE_CHECKING

import networkx as nx
import numpy as np

from eclypse.builders.network import (
    get_network_internet_as,
    get_network_random,
    get_network_scale_free,
)
from eclypse.network import (
    NetworkApplication,
    PacketGenerationEvent,
    RoutingEvent,
    RoutingMetric,
)
from eclypse.placement.strategies import StaticStrategy
from eclypse.report.metrics import application
from eclypse.simulation import (
    Simulation,
    SimulationConfig,
)

if TYPE_CHECKING:
    from eclypse.network import Network


TOPOLOGIES = ("internet_as", "scale_free", "random")
"""Topologies supported by :func:`build_network`."""

BITS_PER_BYTE = 8
MBPS_TO_BPS = 1e6
HIGH_UTILIZATION = 0.9
"""Measured utilization above which a link counts as nearly saturated."""


def build_network(config: dict) -> Network:
    """Generate the network of a trial.

    Args:
        config (dict): The trial configuration. It uses ``topology``, ``routers``,
            ``seed``, ``max_queue_size``, ``host_bandwidth_mbps`` (bandwidth of the
            links between a host and its router, 100 Mbps if missing), ``ba_m`` and
            ``er_degree_factor``.

    Returns:
        Network: The generated network. Internet AS graphs have hosts on their
            customer and content-provider ASes; the other topologies have one host
            per router.

    Raises:
        ValueError: If the topology is not one of :data:`TOPOLOGIES`.
    """
    topology, n, seed = config["topology"], config["routers"], config["seed"]
    common = {
        "max_queue_size": config.get("max_queue_size", 100),
        "host_bandwidth_mbps": config.get("host_bandwidth_mbps", 100.0),
        "seed": seed,
    }
    if topology == "internet_as":
        return get_network_internet_as(n, **common)
    if topology == "scale_free":
        return get_network_scale_free(n, config["ba_m"], **common)
    if topology == "random":
        p = min(1.0, config["er_degree_factor"] * math.log(n) / n)
        return get_network_random(n, p, **common)
    raise ValueError(f"Unknown topology {topology!r}; expected one of {TOPOLOGIES}.")


def reachable_hosts(net: Network) -> list[str]:
    """Return the hosts of the largest connected component of the network."""
    graph = nx.Graph()
    graph.add_nodes_from(net.nodes)
    graph.add_edges_from(net.edges)
    largest = max(nx.connected_components(graph), key=len)
    return [h for h in net.hosts if h in largest]


def packets_per_step_capacity(attrs: dict, config: dict) -> float:
    """Return the packets that a link can transmit in one step.

    Args:
        attrs (dict): The attributes of the link (``bandwidth_mbps``).
        config (dict): The trial configuration. It uses ``step_duration_s`` and
            ``packet_size_bytes``.

    Returns:
        float: The bandwidth of the link times the duration of a step, in packets.
    """
    bits = attrs["bandwidth_mbps"] * MBPS_TO_BPS * config["step_duration_s"]
    return bits / (config["packet_size_bytes"] * BITS_PER_BYTE)


def size_queues(net: Network, config: dict):
    """Size the queue of every link from its bandwidth.

    Each queue holds ``queue_margin`` times the packets that its link transmits in
    a step (at least one packet). The packets of a step reach a link together, at
    the start of the step, so a smaller queue drops packets that the link would
    transmit within the step. Does nothing if ``queue_margin`` is not in the
    configuration, so the single ``max_queue_size`` of the builders is kept.

    Args:
        net (Network): The network.
        config (dict): The trial configuration. It uses ``queue_margin``,
            ``step_duration_s`` and ``packet_size_bytes``.
    """
    margin = config.get("queue_margin")
    if margin is None:
        return
    for _, _, attrs in net.edges(data=True):
        capacity = packets_per_step_capacity(attrs, config)
        attrs["max_queue_size"] = max(1, math.ceil(margin * capacity))


def choose_flows(hosts: list[str], config: dict) -> list[tuple[str, str]]:
    """Choose ``flows`` distinct random pairs of hosts.

    Args:
        hosts (list[str]): The hosts that can exchange traffic.
        config (dict): The trial configuration. It uses ``flows`` and ``seed``.

    Returns:
        list[tuple[str, str]]: The (source, destination) pairs, in the order they
            were drawn. The same seed gives the same pairs at every load.
    """
    n_flows = min(config["flows"], len(hosts) * (len(hosts) - 1))
    rng = random.Random(config["seed"])
    pairs: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    while len(pairs) < n_flows:
        src, dst = rng.sample(hosts, 2)
        if (src, dst) not in seen:
            seen.add((src, dst))
            pairs.append((src, dst))
    return pairs


def flows_per_link(
    net: Network, pairs: list[tuple[str, str]]
) -> tuple[Counter[tuple[str, str]], float]:
    """Count the flows that cross each link along the paths of the simulation.

    Each flow is followed hop by hop with :meth:`Network.next_hop`, which reads the
    forwarding tables used by the routing, so the paths are exactly those of the
    simulation, also where several paths have the same cost. The tables are built
    here, before the simulation; their time is returned apart. They stay valid in
    the simulation, since the topology does not change.

    Args:
        net (Network): The network.
        pairs (list[tuple[str, str]]): The (source, destination) of every flow.

    Returns:
        tuple[Counter[tuple[str, str]], float]: The number of flows on each link
            ``(u, v)``, and the time spent building the forwarding tables (s).
    """
    start = time.perf_counter()
    net.ensure_routing_tables()
    tables_time = time.perf_counter() - start

    counts: Counter[tuple[str, str]] = Counter()
    for src, dst in pairs:
        node = src
        while node != dst:
            nxt = net.next_hop(node, dst)
            if nxt is None:  # unreachable: not expected among reachable hosts
                break
            counts[(node, nxt)] += 1
            node = nxt
    return counts, tables_time


def build_application(net: Network, hosts: list[str], config: dict):
    """Create one service per host and ``flows`` random flows between them.

    All the flows have the same rate. With ``load``, the rate is chosen so that the
    most loaded link receives ``load`` times the packets it can transmit in a step;
    otherwise the ``packets_per_step`` packets of a step are split evenly among the
    flows.

    Args:
        net (Network): The network.
        hosts (list[str]): The hosts that can exchange traffic.
        config (dict): The trial configuration. It uses ``flows``, ``load`` (or
            ``packets_per_step``), ``packet_size_bytes``, ``step_duration_s`` and
            ``seed``.

    Returns:
        tuple[NetworkApplication, dict[str, str], dict]: The application, the
            placement of its services, and the offered traffic: rate per flow,
            packets per step, offered utilization of the links and the flows on
            each link.
    """
    app = NetworkApplication(f"App_{net.id}")
    mapping = {}
    for host in hosts:
        app.add_node(f"svc_{host}", cpu=1, ram=1)
        mapping[f"svc_{host}"] = host

    pairs = choose_flows(hosts, config)
    on_link, tables_time = flows_per_link(net, pairs)
    capacity = {
        (u, v): packets_per_step_capacity(net.edges[u, v], config) for u, v in on_link
    }
    # Offered utilization of each loaded link for a rate of one packet per step
    per_unit = {link: n / capacity[link] for link, n in on_link.items()}
    if config.get("load") is not None:
        rate = config["load"] / max(per_unit.values())
    else:
        rate = config["packets_per_step"] / len(pairs)

    for src, dst in pairs:
        app.add_edge(
            f"svc_{src}",
            f"svc_{dst}",
            packet_size_bytes=config["packet_size_bytes"],
            avg_packets_per_step=rate,
        )

    offered = {link: rate * u for link, u in per_unit.items()}
    busiest = max(offered, key=offered.get)
    host_set = set(net.hosts)
    traffic = {
        "rate": rate,
        "packets_per_step": rate * len(pairs),
        "offered": offered,
        "on_link": on_link,
        "busiest_is_access": busiest[0] in host_set or busiest[1] in host_set,
        "tables_time": tables_time,
    }
    return app, mapping, traffic


class CountingGeneration(PacketGenerationEvent):
    """Packet generation event that counts the generated packets."""

    def __init__(self):
        """Initialize the event with a zero count."""
        super().__init__()
        self.generated = 0

    def __call__(self, app, placement, infra, **kwargs):
        """Generate the packets of the step and count them."""
        out = super().__call__(app, placement, infra, **kwargs)
        self.generated += app.num_generated
        return out


class TimedRouting(RoutingEvent):
    """Routing event that measures its duration, its hops and the link traffic.

    The packets accepted by each link are counted from the per-hop telemetry of the
    step, after the first ``warmup_steps`` steps (while the first packets are still
    reaching the links far from their source). The counting is timed apart, so the
    routing time is not affected.
    """

    def __init__(self, step_duration_s: float, warmup_steps: int = 0):
        """Initialize the event with empty measurements."""
        super().__init__(step_duration_s=step_duration_s)
        self.durations: list[float] = []
        self.hops: list[int] = []
        self.warmup_steps = warmup_steps
        self.accepted: Counter[str] = Counter()
        self.measured_steps = 0
        self.measure_time = 0.0

    def route(self, applications, infra, step=None):
        """Forward the packets of the step and record time, hops and link traffic."""
        start = time.perf_counter()
        super().route(applications, infra, step)
        self.durations.append(time.perf_counter() - start)
        columns = infra.step_columns
        self.hops.append(len(columns["hop"]))

        if len(self.durations) > self.warmup_steps:
            start = time.perf_counter()
            kept = (not dropped for dropped in columns["dropped"])
            self.accepted.update(compress(columns["hop"], kept))
            self.measured_steps += 1
            self.measure_time += time.perf_counter() - start


def record_deliveries(net: Network, step_duration_s: float) -> dict[str, list]:
    """Record the packets delivered by ``net.forward_batch``.

    The method is wrapped on the instance, so the simulation is unchanged.

    Args:
        net (Network): The network.
        step_duration_s (float): The duration of a step, used to compute the
            generation time of the packets.

    Returns:
        dict[str, list]: Lists filled during the simulation with the end-to-end
            latency, in ms, and the hops of each delivered packet.
    """
    record: dict[str, list] = {"latency_ms": [], "hops": []}
    forward = net.forward_batch

    def forward_and_record(batch, current_time):
        delivered = forward(batch, current_time)
        if len(delivered):
            generated_at = delivered.step * step_duration_s
            record["latency_ms"].append((delivered.arrival - generated_at) * 1000.0)
            record["hops"].append(delivered.hop)
        return delivered

    net.forward_batch = forward_and_record  # type: ignore[method-assign]
    return record


@application(name="traffic_routing", activates_on="step")
class TimedRoutingMetric:
    """``RoutingMetric`` that also measures the time it takes and the rows it reports.

    The measurements are accumulated in ``stats`` (``metric_time``, ``rows``), passed
    by the caller since ECLYPSE wraps the instance of the metric. Writing the rows to
    files is done later by the reporters of ECLYPSE and is not included.
    """

    def __init__(self, stats: dict):
        """Wrap a ``RoutingMetric`` and keep a reference to the shared counters."""
        self.metric = RoutingMetric()
        self.stats = stats

    def __call__(self, app, placement, infra, **kwargs):
        """Collect the telemetry of the step and record time and rows."""
        start = time.perf_counter()
        rows = self.metric(app, placement, infra, **kwargs)
        self.stats["metric_time"] += time.perf_counter() - start
        if rows:
            self.stats["rows"] += len(rows["hop"])
        return rows


def telemetry_format(config: dict) -> str | None:
    """Return the report format of the telemetry, or None if it is disabled.

    ``telemetry`` may be False (no telemetry), True (the default format of ECLYPSE,
    CSV) or the name of a format (``"csv"`` or ``"json"``). The Parquet reporter of
    ECLYPSE does not accept the rows of ``RoutingMetric``, one list per column.
    """
    value = config.get("telemetry", False)
    if not value:
        return None
    return value if isinstance(value, str) else "csv"


def folder_size(path: Path) -> int:
    """Return the total size in bytes of the files below ``path``."""
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def run_trial(config: dict, output_dir: Path) -> dict:
    """Run one simulation and return its metrics.

    Args:
        config (dict): The trial configuration (see ``search_space.py``).
        output_dir (Path): The folder where ECLYPSE writes its outputs.

    Returns:
        dict: The metrics of the trial: size of the network, execution times,
            simulated hops, packet counts and end-to-end latency.
    """
    random.seed(config["seed"])
    np.random.seed(config["seed"])

    start = time.perf_counter()
    net = build_network(config)
    size_queues(net, config)
    hosts = reachable_hosts(net)
    app, mapping, traffic = build_application(net, hosts, config)
    build_time = time.perf_counter() - start

    generation = CountingGeneration()
    routing = TimedRouting(config["step_duration_s"], config.get("warmup_steps", 0))
    events = [generation, routing]
    report_format = telemetry_format(config)
    telemetry = {"metric_time": 0.0, "rows": 0}
    if report_format is not None:
        events.append(TimedRoutingMetric(telemetry))
    deliveries = record_deliveries(net, config["step_duration_s"])

    sim_config = SimulationConfig(
        seed=config["seed"],
        max_steps=config["steps"],
        path=output_dir,
        events=events,
        include_default_metrics=False,
        log_level="ERROR",
        remote=False,
        report_format=report_format,
    )
    sim = Simulation(net, simulation_config=sim_config)
    sim.register(app, placement_strategy=StaticStrategy(mapping))
    start = time.perf_counter()
    sim.start()
    sim.wait()
    # The counting of the link traffic is not part of the simulation
    sim_time = time.perf_counter() - start - routing.measure_time
    # Size of the reports written by ECLYPSE; they can be deleted, since the
    # telemetry of a heavy trial takes hundreds of megabytes
    # ECLYPSE may write to a new folder if `output_dir` exists: use the one it chose
    report_dir = Path(sim_config.path)
    report_bytes = folder_size(report_dir)
    if not config.get("keep_reports", True):
        shutil.rmtree(report_dir, ignore_errors=True)

    latency = (
        np.concatenate(deliveries["latency_ms"])
        if deliveries["latency_ms"]
        else np.empty(0)
    )
    path_hops = (
        np.concatenate(deliveries["hops"]) if deliveries["hops"] else np.empty(0)
    )
    routers = set(net.routers)
    router_degrees = [sum(v in routers for v in net.successors(r)) for r in routers]
    # The first step also builds the forwarding tables: throughput excludes it
    routing_rest = sum(routing.durations[1:])
    hops_rest = sum(routing.hops[1:])

    def stat(values: np.ndarray, fn) -> float:
        return float(fn(values)) if len(values) else float("nan")

    # Utilization of the links that carry flows: offered (from the flow rates) and
    # measured (packets accepted per step, over the steps after the warm-up)
    loaded = list(traffic["offered"])
    offered = np.array([traffic["offered"][link] for link in loaded])
    steps = routing.measured_steps
    measured = np.array(
        [
            routing.accepted[f"{u}->{v}"]
            / (steps * packets_per_step_capacity(net.edges[u, v], config))
            if steps
            else np.nan
            for u, v in loaded
        ]
    )
    queues = [
        attrs.get("max_queue_size", np.inf) for _, _, attrs in net.edges(data=True)
    ]
    # Access links (between a host and its router) and core links (between routers)
    host_set = set(net.hosts)
    access = np.array([u in host_set or v in host_set for u, v in loaded], dtype=bool)
    core = ~access

    def part(values: np.ndarray, mask: np.ndarray, fn) -> float:
        return stat(values[mask], fn)

    return {
        # Network
        "n_routers": len(net.routers),
        "n_hosts": len(net.hosts),
        "n_links": net.number_of_edges() // 2,
        "mean_router_degree": float(np.mean(router_degrees)),
        "max_router_degree": int(np.max(router_degrees)),
        "reachable_host_share": len(hosts) / len(net.hosts),
        "n_flows": app.number_of_edges(),
        "queue_min": float(np.min(queues)),
        "queue_max": float(np.max(queues)),
        # Offered traffic
        "rate_per_flow": traffic["rate"],
        "offered_packets_per_step": traffic["packets_per_step"],
        "offered_util_max": stat(offered, np.max),
        "offered_util_mean": stat(offered, np.mean),
        "busiest_is_access": traffic["busiest_is_access"],
        "offered_util_max_access": part(offered, access, np.max),
        "offered_util_max_core": part(offered, core, np.max),
        "loaded_links": len(loaded),
        "loaded_core_links": int(core.sum()),
        "max_flows_per_link": max(traffic["on_link"].values(), default=0),
        # Execution time
        "build_time_s": build_time,
        "sim_time_s": sim_time,
        "routing_time_s": sum(routing.durations),
        "routing_first_step_s": routing.durations[0] if routing.durations else 0.0,
        # The forwarding tables are built before the simulation (in build_time_s)
        "tables_build_s": traffic["tables_time"],
        "measure_time_s": routing.measure_time,
        # Telemetry (RoutingMetric), if enabled
        "telemetry_format": report_format or "none",
        "metric_time_s": telemetry["metric_time"],
        "telemetry_rows": telemetry["rows"],
        "report_mb": report_bytes / 1e6,
        "hops": sum(routing.hops),
        "hops_per_s": hops_rest / routing_rest if routing_rest > 0 else float("nan"),
        # Packets
        "generated": generation.generated,
        "delivered": len(latency),
        "dropped": net.dropped_packets,
        "in_transit_at_end": len(net.in_transit),
        "delivery_ratio": len(latency) / generation.generated
        if generation.generated
        else float("nan"),
        # Delivered packets
        "latency_mean_ms": stat(latency, np.mean),
        "latency_p50_ms": stat(latency, np.median),
        "latency_p95_ms": stat(latency, lambda v: np.percentile(v, 95)),
        "path_hops_mean": stat(path_hops, np.mean),
        # Measured utilization of the loaded links
        "util_max": stat(measured, np.nanmax),
        "util_mean": stat(measured, np.nanmean),
        "util_p95": stat(measured, lambda v: np.nanpercentile(v, 95)),
        "links_above_90": float(np.mean(measured > HIGH_UTILIZATION))
        if len(measured)
        else 0.0,
        "util_max_access": part(measured, access, np.nanmax),
        "util_max_core": part(measured, core, np.nanmax),
        "core_links_above_90": float(np.mean(measured[core] > HIGH_UTILIZATION))
        if core.any()
        else 0.0,
    }
