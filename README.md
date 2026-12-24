# Protein Pocket Analyzer

Rust implementation and benchmark suite comparing five spatial indices—`BruteForce`, `UniformGrid`, `HashGrid`, `KdTree`, and `DynamicKdTree`—for 3D radius-neighbor queries on protein atom coordinates.

## Quick start

```sh
cargo test --all-targets
cargo run --release --bin gui        # interactive demo (eframe/egui)
```

Other binaries:

```sh
cargo run --release --bin bench -- --suite all --out results/
cargo run --release --bin bench -- --suite all --quick --out results/   # short smoke run
cargo run --release --bin bench_kdtree                                  # KD-tree split/leaf sweep
cargo run --release --bin bench_dynamic                                 # dynamic workload benchmark
```

## Layout

- `src/`: `SpatialIndex` trait and `QueryStats` (`index.rs`), `Point3` (`point.rs`), the five indices (`brute.rs`, `grid.rs`, `hashgrid.rs`, `kdtree.rs`, `dynamic_kdtree.rs`), PDB/mmCIF loading (`pdb.rs`), DSU contact graph construction (`contact_graph.rs`), search tracing for the GUI (`trace.rs`), synthetic generators (`datagen.rs`), and the benchmark harness (`bench.rs`, `report.rs`).
- `src/bin/`: `gui/`, `bench.rs`, `bench_kdtree.rs`, and `bench_dynamic.rs`.
- `tests/`: equivalence, dynamic, contact-graph, trace, real-PDB, and benchmark CLI/harness tests.
- `scripts/`: `download_pdb_ladder.sh` fetches the RCSB structures (`1HSG.pdb`, `4HHB.pdb`, `1C1G.pdb`, `1AON.pdb`, `4V5D.cif.gz`; set `INCLUDE_EXTREME=1` for `3J3Q.cif.gz`) into `data/raw/`. `open_pymol_demo.sh` launches the PyMOL scenes in `demo_pymol.pml` (`PYMOL_ENV`, default `sbvs`).
- `presentation/`: Quarto Reveal.js deck (`presentation.qmd`) and rendered HTML (`presentation.html`).

## Benchmark output

`--suite` accepts `all`, `scaling`, `real`, `grid`, `kdtree`, or `dynamic`. Each suite writes one CSV to `--out` (default `results/`, git-ignored). Every run also writes `meta.txt` with the CPU model, core count, OS, `rustc` version, git commit, build profile, seed, and per-suite runtime.

All data comes from a fixed seed (`report::SEED`), so datasets and work counts repeat identically across runs; only timings vary. Every query on every index is checked against `BruteForce`. A single mismatch aborts the run with the dataset, index, query, and radius, so any completed CSV has `matches_brute` equal to `true` on every row. Missing real structures in `data/raw/` are skipped with a warning.

### Static CSVs (`scaling.csv`, `real.csv`, `grid_sweep.csv`, `kdtree_sweep.csv`)

Columns: `dataset,distribution,n,radius,index,params,build_ms,query_us_median,query_us_p95,dist_sq_calls,nodes_visited,hits,memory_bytes,matches_brute,note`

- `params`: semicolon-separated index settings: `cell=<actual edge>;ratio=<edge/r>` for grids (`UniformGrid` may enlarge the edge to cap the cell count), `split=<policy>;leaf=<capacity>` for `KdTree`, and `-` for `BruteForce`.
- `build_ms`: median of 5 builds.
- `query_us_median`, `query_us_p95`: warm-cache latency per query in microseconds. Each of the 200 query points is timed 5 times, its median is kept, and the median and 95th percentile are taken across the 200 points. Sub-microsecond queries are repeated back to back inside one timed sample because Windows timer resolution is 100 ns.
- `dist_sq_calls`, `nodes_visited`, `hits`: per-query means. `dist_sq_calls` is the main work metric; `nodes_visited` counts cells or tree nodes.
- `memory_bytes`: heap estimate from `memory_bytes()` counting vector lengths or capacities times element size, plus the hash table for `HashGrid`. The shared external point copy is excluded, so `BruteForce` reports `0`. `HashGrid` and `DynamicKdTree` hold no external copy and therefore count their point slots.
- `note`: empty, or the reason a value is missing (for example, if `BruteForce` timing is skipped above `BRUTE_TIMING_MAX_N`, set to `1e6`).

| file | contents | question it answers |
|---|---|---|
| `scaling.csv` | synthetic uniform, clustered (Gaussian blobs of 1000 atoms), and needle (100:1:1 rod) data, `n = 1e3, 1e4, 1e5, 1e6`; `r = 4, 8` Å; `BruteForce`, `UniformGrid` and `HashGrid` (`cell = r`), `KdTree` (default) | How do work and time grow with `n`? Constant density keeps hits per query flat while `BruteForce` grows linearly. |
| `real.csv` | `1HSG`, `4HHB`, `1AON`, `4V5D` at `r = 4, 6, 8, 10, 12` Å (contact to pocket size); same four indices | How do the indices compare on real proteins? |
| `grid_sweep.csv` | `UniformGrid` and `HashGrid` with `cell = r × {0.25, 0.5, 1, 2, 4}`; `r = 4, 8, 12`; uniform `1e5`, clustered `1e5`, `1AON` | What does cell-size tuning do? Small cells require many cell probes; large cells waste distance tests. |
| `kdtree_sweep.csv` | `KdTree` with split policy `{Cyclic, LongestSpread}` × leaf size `{4, 16, 64}`; `r = 4, 8, 12`; uniform, clustered, needle `1e5`, `1AON` | How do split strategy and leaf size affect performance? The needle data separates the two policies. |

### Dynamic CSV (`dynamic.csv`)

Columns: `dataset,distribution,n0,ops,mix,radius,index,params,total_ms,amortized_us_per_op,insert_us,delete_us,query_us,rebuilds,dist_sq_calls,final_n,memory_bytes,matches_brute`

`HashGrid` (`cell = r = 8` Å) and `DynamicKdTree` are each built from `n0 = 1e4` or `1e5` uniform or clustered points, then given the same seeded sequence of 10,000 operations.

- `mix`: insert/delete/query percentages—`50/25/25` (update-heavy) or `10/10/80` (query-heavy).
- `total_ms`: median of 5 runs of the full sequence, excluding the initial build. `amortized_us_per_op` equals `total_ms * 1000 / ops`.
- `insert_us`, `delete_us`, `query_us`: mean time per operation kind from a separate pass that times each operation individually.
- `rebuilds`: full O(n log n) rebuilds during the sequence. `DynamicKdTree` rebuilds when its pending buffer hits `max(√n, 64)` inserts or tombstones reach 25% of the tree. `HashGrid` updates locally and reports `0`.
- `dist_sq_calls`: mean per query.
- `final_n`, `memory_bytes`: values recorded after the sequence finishes.
- Queries are checked against a brute-force scan of a shadow copy of the live points.
