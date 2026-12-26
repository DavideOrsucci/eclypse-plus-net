# Network benchmark with Ray Tune

A grid search that simulates traffic on networks of different topology, size and load,
and measures the execution time and the behaviour of the packet-level model. The load
goes from a light one to beyond the saturation of the busiest link. Each
combination of parameters is one Ray Tune trial, so the trials run in parallel on all
the cores of a machine or on a Ray cluster.

| File | Content |
|---|---|
| `search_space.py` | The grid: topologies, numbers of routers, loads, seeds, and the fixed parameters |
| `experiment.py` | One trial, without Ray: builds the network and the application, runs the simulation, returns the metrics |
| `main.py` | Runs the grid with Ray Tune and saves `results.csv` |
| `merge_results.py` | Rebuilds `results.csv` from the trial folders, e.g. after an interrupted run |
| `analyse.ipynb` | Charts of the results |
| `recompute_load.py` | Adds the true offered load to the results of runs made before the fix of the load (see below) |
| `analyse_telemetry.ipynb` | Cost of the per-hop telemetry (`--suite telemetry`) |

## Running

Ray Tune is needed only here; install it in the environment of the project:

```bash
uv add --group bench "ray[tune]>=2.59.0"
```

Then, from this folder:

```bash
uv run python main.py --smoke             # quick check, without Ray
uv run python main.py --suite pilot       # one seed: where the network saturates
uv run python main.py                     # whole grid on a local Ray instance
uv run python main.py --address auto      # whole grid on an existing Ray cluster
uv run python main.py --suite telemetry --max-concurrent 3   # cost of the telemetry
```

Options: `--cpus-per-trial` (CPUs reserved for each trial, default 1),
`--max-concurrent` (maximum number of trials running together, default no limit beyond
the CPUs), `--storage`
(where Ray Tune stores the experiment, default `~/eclypse-sim/ray`), `--suite` (`grid`,
`pilot` or `telemetry`) and `--name` (experiment name, default `network_grid_core`,
`network_pilot` or `network_telemetry`).

The grid (`search_space` in `search_space.py`) has 100 flows, access links of 1 Gbps,
3 topologies, 3 sizes, 8 loads (from 0.25 to 1.5), 2 queue sizes and 10 seeds: 1440
trials. The pilot
(`pilot_space`) has the same networks with one seed and 9 loads from 0.1 to 1.5 (162
trials), to check where and when the network saturates before running the grid.

## Load and queues

The load of a trial is `load`, the **offered utilization of the busiest link**. Before
the simulation, the `flows` random pairs of hosts are routed along the minimum-cost
paths of the forwarding tables of `Network` (followed with `next_hop`, so exactly the
paths of the simulation), and all the flows get the same rate, chosen so
that the busiest link receives `load` times the packets it can transmit in a step
(`bandwidth * step_duration_s / packet size`). With `load` above 1 that link is
overloaded and drops packets. The same seed gives the same flows at every load, so the
loads of a network differ only in the rate. Without `load`, the configuration may give
`packets_per_step` instead, split evenly among the flows, as in the earlier version of
the grid.

The links between a host and its router have the bandwidth `host_bandwidth_mbps`: 1 Gbps
in the grid, as the links between routers of the Barabási–Albert and Erdős–Rényi
networks (from 1 to 100 Gbps in the Internet AS graph), so that the flows can saturate
the core links they share; the builders default to 100 Mbps, used in the earlier runs.
The busiest link can be an access link or a core link: `offered_util_max_access` and
`offered_util_max_core` give the offered utilization of the busiest link of each kind,
`util_max_access` and `util_max_core` the measured one.

The packets of a step reach a link together, at the start of the step, so a queue
smaller than the traffic of a step drops packets even when the link is not saturated.
With `queue_margin`, every queue holds `queue_margin` times the packets its link
transmits in a step, `bandwidth (bit/s) * step_duration_s / (packet size * 8)`: with
steps of 10 ms and packets of 1500 bytes, 833 packets on a 1 Gbps link and 83 on a
100 Mbps link for a margin of 1. The grid compares margins of 1 and 2. Without
`queue_margin`, all the queues have the size `max_queue_size`.

## Earlier runs and the true load

Before the forwarding tables were used to choose the traffic, the paths of the flows
were computed apart, with a Dijkstra on the same link costs. Where several paths have
the same cost, mostly around the hubs of the Barabási–Albert networks, the simulation
could use other paths, and the busiest link then received more than `load` (up to
about 25% more at 512 routers). The measurements of those runs are right; only `load`
is not the true offered utilization. `recompute_load.py` rebuilds the network and the
flows of every trial from its seed, follows them with the forwarding tables and adds
`true_util_max`, `true_util_max_core`, `true_util_max_access`,
`true_max_flows_per_link` and `true_busiest_is_access` to `results.csv` (keeping the
original as `results.csv.bak`); nothing is simulated again, and the networks shared by
several trials are rebuilt once:

```bash
uv run python recompute_load.py                                    # network_grid_core
uv run python recompute_load.py ~/eclypse-sim/ray/network_pilot/results.csv
```

The section "Check of the offered load" of `analyse.ipynb` checks, in every run, that
the busiest link measures `load` up to 1, and for those runs also compares the two loads.

## Outputs

Ray Tune creates one folder per trial in `<storage>/<name>/`, with the configuration of
the trial (`params.json`), its metrics (`result.json`) and the ECLYPSE outputs
(`output/`). At the end, `main.py` saves the metrics of all the trials in
`<storage>/<name>/results.csv`, one row per trial, with the parameters in the columns
`config/<parameter>`.

The metrics of a trial are:

- **network**: `n_routers`, `n_hosts`, `n_links` (all bidirectional links),
  `mean_router_degree`, `max_router_degree`, `reachable_host_share` (hosts in the
  largest connected component, the only ones that exchange traffic), `n_flows`,
  `queue_min` and `queue_max` (smallest and largest queue);
- **offered traffic**: `rate_per_flow` and `offered_packets_per_step` (packets
  generated per step, on average), `offered_util_max` (equal to `load`) and
  `offered_util_mean` (over the links that carry flows), `busiest_is_access`,
  `offered_util_max_access` and `offered_util_max_core` (busiest access and core link),
  `loaded_links` (links that carry flows), `loaded_core_links`, `max_flows_per_link`;
- **execution time**: `build_time_s` (network and application), `sim_time_s`
  (simulation), `routing_time_s` and `routing_first_step_s` (time spent in the routing
  event), `tables_build_s` (time to build the forwarding tables, before the
  simulation and included in `build_time_s`; in runs made before the fix of the load
  the tables were built in the first step, so `routing_first_step_s` included them),
  `hops` (simulated hops),
  `hops_per_s` (hops per second of routing time, first step excluded),
  `measure_time_s` (time spent counting the link traffic, excluded from
  `sim_time_s`);
- **packets**: `generated`, `delivered`, `dropped` (queue full), `in_transit_at_end`
  (still travelling when the simulation ends), `delivery_ratio`;
- **delivered packets**: `latency_mean_ms`, `latency_p50_ms`, `latency_p95_ms`
  (end-to-end, from generation to arrival) and `path_hops_mean`;
- **measured utilization** of the links that carry flows, from the packets they accept
  after the first `warmup_steps` steps: `util_max`, `util_mean`, `util_p95`, and
  `links_above_90` (share of these links above 90%), `util_max_access`,
  `util_max_core` and `core_links_above_90` (the same for the core links only). Above
  saturation the measured utilization stays close to 1, and the excess traffic is
  dropped.

The per-hop telemetry of `RoutingMetric` is not written by default, since it produces
one row per hop; set `"telemetry"` in `search_space.py` to `True` (CSV) or to a format
(`"csv"`, `"json"`) to write it. With the telemetry, the results also have
`telemetry_format`, `metric_time_s` (time spent in `RoutingMetric`), `telemetry_rows`
and `report_mb` (size of the files written by ECLYPSE); with `"keep_reports": False`
the files are deleted after measuring their size.

## Cost of the telemetry

`main.py --suite telemetry` runs a subset of the grid (`telemetry_space` in
`search_space.py`: Barabási–Albert, 128, 256 and 512 routers, loads 0.25, 0.75 and
1.2, five seeds) without telemetry and with the telemetry written as JSON: 90 trials,
saved in `~/eclypse-sim/ray/network_telemetry/results.csv` and analysed in
`analyse_telemetry.ipynb`. The time spent in `RoutingMetric` is measured directly;
the time spent writing its rows, done by the asynchronous reporters of ECLYPSE, is the
difference in execution time with the same trial without telemetry. At 512 routers
and load 1.2 a trial reports about 8 million rows, about 770 MB of files, so the
reports are deleted after measuring their size. A trial with the JSON telemetry at 512
routers takes up to about 3 GB of memory while the reporter of ECLYPSE writes its
rows: limit the trials running together with `--max-concurrent` (for example 3 on a
machine with 12 GB), which also keeps the writes of different trials from slowing each
other down.

ECLYPSE writes the rows of `RoutingMetric` (one list per column) as one line per column
and per step; its Parquet reporter does not accept them, so the suite uses JSON (CSV
can be chosen with `"telemetry": "csv"`).

## Step duration and latency

The grid uses steps of 10 ms (`step_duration_s` in `search_space.py`). A packet moves by
at most one hop per step, and only at the start of a step: a packet that reaches a
router waits for the next step before being forwarded. When the delay of a hop is much
shorter than a step, as in these networks, every hop after the first one waits almost
a whole step, so the end-to-end latency is about `(hops - 1) * 10 ms` plus the delay of
the last hop. The latency metrics (`latency_*_ms`) therefore measure mostly the time
resolution of the simulation, not the network: the comparison with ns-3
(`../ns3_comparison`) shows this difference and how it shrinks with shorter steps.

The execution time metrics are not affected. If the latency matters, use shorter steps
(e.g. 1 ms or 0.1 ms): the simulated time is then shorter for the same number of steps,
and a packet needs more steps to reach its destination.
