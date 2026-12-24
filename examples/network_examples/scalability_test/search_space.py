"""Search spaces of the Network benchmark run with Ray Tune.

Every combination of the values given with ``tune.grid_search`` is one trial: one
simulation on a freshly generated network. The other entries are the same for all the
trials.
"""

from ray import tune

SEEDS = [3997, 151195, 300425, 42, 1234, 2718, 31415, 57721, 141421, 161803]
"""Seeds of the main grid: the same ten seeds as the other experiments."""

search_space = {
    # Varied parameters
    "topology": tune.grid_search(["internet_as", "scale_free", "random"]),
    "routers": tune.grid_search([128, 256, 512]),
    # Offered utilization of the most loaded link: the rate of the flows is chosen
    # so that this link receives `load` times the packets it can transmit in a step
    "load": tune.grid_search([0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5]),
    # Each queue holds `queue_margin` times the packets its link transmits in a step
    # (bandwidth * step duration / packet size): once and twice that
    "queue_margin": tune.grid_search([1.0, 2.0]),
    "seed": tune.grid_search(SEEDS),
    # Traffic: `flows` random host pairs, all with the same rate (set by `load`)
    "flows": 100,
    "packet_size_bytes": 1500,
    # Simulation: `steps` steps of `step_duration_s` seconds
    "steps": 100,
    "step_duration_s": 0.01,
    # Steps excluded from the measured link utilization, while the first packets
    # are still reaching the links far from their source
    "warmup_steps": 10,
    # Network: links between a host and its router of 1 Gbps, as the links between
    # routers of the Barabasi-Albert and Erdos-Renyi networks, so that the flows can
    # saturate the links they share in the core
    "host_bandwidth_mbps": 1000.0,
    "ba_m": 2,  # links of each new router in the Barabasi-Albert model
    "er_degree_factor": 1.5,  # Erdos-Renyi p = er_degree_factor * ln(n) / n
    # Whether to also write the per-hop telemetry of RoutingMetric (large files)
    "telemetry": False,
}

# Pilot run (`main.py --suite pilot`): one seed and a finer range of loads, to check
# where and when the network saturates (core or access links) before the whole grid
pilot_space = {
    **search_space,
    "load": tune.grid_search([0.1, 0.25, 0.5, 0.75, 0.9, 1.0, 1.1, 1.25, 1.5]),
    "seed": tune.grid_search([3997]),
}

# Cost of the telemetry (`main.py --suite telemetry`): a subset of the earlier grid
# (1000 flows, access links of 100 Mbps, queues of 1.5 steps), each trial run without
# telemetry and with the telemetry written as JSON. The difference in execution time
# with the trial without telemetry is the cost of `RoutingMetric` and of writing its
# rows. The reports are deleted after measuring their size, since a heavy trial writes
# hundreds of megabytes.
telemetry_space = {
    **search_space,
    "topology": "scale_free",
    "routers": tune.grid_search([128, 256, 512]),
    "load": tune.grid_search([0.25, 0.75, 1.2]),
    "seed": tune.grid_search([3997, 151195, 300425, 42, 1234]),
    "flows": 1000,
    "host_bandwidth_mbps": 100.0,
    "queue_margin": 1.5,
    "telemetry": tune.grid_search([False, "json"]),
    "keep_reports": False,
}
