"""Search space of the Network benchmark run with Ray Tune.

Every combination of the values given with ``tune.grid_search`` is one trial: one
simulation on a freshly generated network. The other entries are the same for all the
trials.
"""

from ray import tune

search_space = {
    # Varied parameters
    "topology": tune.grid_search(["internet_as", "scale_free", "random"]),
    "routers": tune.grid_search([128, 256, 512]),
    # Offered utilization of the most loaded link: the rate of the flows is chosen
    # so that this link receives `load` times the packets it can transmit in a step
    "load": tune.grid_search([0.25, 0.5, 0.75, 0.9, 1.0, 1.2]),
    "seed": tune.grid_search(
        [3997, 151195, 300425, 42, 1234, 2718, 31415, 57721, 141421, 161803]
    ),
    # Traffic: `flows` random host pairs, all with the same rate (set by `load`)
    "flows": 1000,
    "packet_size_bytes": 1500,
    # Simulation: `steps` steps of `step_duration_s` seconds
    "steps": 100,
    "step_duration_s": 0.01,
    # Steps excluded from the measured link utilization, while the first packets
    # are still reaching the links far from their source
    "warmup_steps": 10,
    # Network
    # Each queue holds `queue_margin` times the packets its link transmits in a step
    "queue_margin": 1.5,
    "ba_m": 2,  # links of each new router in the Barabasi-Albert model
    "er_degree_factor": 1.5,  # Erdos-Renyi p = er_degree_factor * ln(n) / n
    # Whether to also write the per-hop telemetry of RoutingMetric (large files)
    "telemetry": False,
}


# Cost of the telemetry (`main.py --suite telemetry`): a subset of the grid, each trial
# run without telemetry and with the telemetry written as JSON. The difference in
# execution time with the trial without telemetry is the cost of `RoutingMetric` and
# of writing its rows. The reports are deleted after measuring
# their size, since a heavy trial writes hundreds of megabytes.
telemetry_space = {
    **search_space,
    "topology": "scale_free",
    "routers": tune.grid_search([128, 256, 512]),
    "load": tune.grid_search([0.25, 0.75, 1.2]),
    "seed": tune.grid_search([3997, 151195, 300425, 42, 1234]),
    "telemetry": tune.grid_search([False, "json"]),
    "keep_reports": False,
}
