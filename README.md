# Protein Pocket Analyzer

This Rust crate implements and benchmarks five spatial indices (`BruteForce`, `UniformGrid`, `HashGrid`, `KdTree`, and `DynamicKdTree`) for 3D fixed-radius queries, exact `k`-NN queries, and atomic contact-graph construction on protein coordinates.

All five indices reject non-finite coordinates during construction or insertion. Negative radii, `NaN` radii, and non-finite query points return empty results with zero distance evaluations.

## Quick start

```sh
cargo test --all-targets
cargo test --no-default-features --all-targets  # library and bench only (skips eframe)
cargo run --release --bin gui                   # interactive viewer (eframe/egui)
```

Run the benchmark suites:

```sh
cargo run --release --bin bench -- --suite all --out results/
cargo run --release --bin bench -- --suite all --quick --out results/   # short smoke run
```

## Layout

- `src/`: `SpatialIndex` and `QueryStats` (`index.rs`), `Point3` (`point.rs`), the five indices (`brute.rs`, `grid.rs`, `hashgrid.rs`, `kdtree.rs`, `dynamic_kdtree.rs`), streaming PDB and mmCIF parsers (`pdb.rs`), DSU contact-graph construction (`contact_graph.rs`), search-trace recording (`trace.rs`), synthetic point generators (`datagen.rs`), and the benchmark suites (`report.rs`).
- `src/bin/`: `bench.rs` and `gui/` (`main.rs`, `panels.rs`, `canvas.rs`, `engine.rs`, `view.rs`). The `gui` binary sits behind the default-on `gui` Cargo feature so headless builds can pass `--no-default-features`.
- `tests/`: oracle equivalence and boundary checks (`equivalence.rs`), dynamic index contract tests (`dynamic.rs`), contact-graph tests (`contact_graph.rs`), trace invariants (`trace.rs`), real-structure parsing (`pdb_real.rs`), and `bench` CLI smoke tests (`bench_cli.rs`).
- `scripts/`: `download_pdb_ladder.sh` fetches RCSB structures (`1HSG.pdb`, `4HHB.pdb`, `1C1G.pdb`, `1AON.pdb`, `4V5D.cif.gz`; set `INCLUDE_EXTREME=1` for `3J3Q.cif.gz`) into `data/raw/`. `open_pymol_demo.sh` opens the PyMOL scenes in `demo_pymol.pml` (`PYMOL_ENV`, default `sbvs`).
- `presentation/`: Quarto Reveal.js slide deck (`presentation.qmd`) and rendered HTML (`presentation.html`).

## Benchmark suites

`bench --suite` accepts `all`, `scaling`, `real`, `grid`, `kdtree`, `dynamic`, `knn`, or `contact`. Each suite writes one CSV to `--out` (default `results/`, git-ignored), along with `meta.txt` recording the CPU model, logical core count, OS/architecture, `rustc` version, git commit, build profile, seed, and per-suite runtime.

Synthetic inputs and operation sequences use a fixed seed (`report::SEED`), so datasets and work counters repeat identically across runs and only timings vary. Every query checks its output against `BruteForce`; any mismatch aborts the run before the CSV is written, so completed files have `matches_brute` set to `true` on every row. Missing files in `data/raw/` are skipped with a warning.

### Static radius suites (`scaling.csv`, `real.csv`, `grid_sweep.csv`, `kdtree_sweep.csv`)

Columns: `dataset,distribution,n,radius,index,params,build_ms,query_us_median,query_us_p95,dist_sq_calls,nodes_visited,hits,memory_bytes,matches_brute,note`

- `params`: semicolon-separated settings: `cell=<actual edge>;ratio=<edge/r>` for grids (`UniformGrid` enlarges the edge if the cell count would exceed its cap), `split=<policy>;leaf=<capacity>` for `KdTree`, and `-` for `BruteForce`.
- `build_ms`: median of 5 builds.
- `query_us_median`, `query_us_p95`: warm-cache latency per query in microseconds. Each of the 200 query points is timed 5 times, its median is kept, and the median and 95th percentile are taken across the 200 points. Sub-microsecond queries run back to back inside one timed sample to clear Windows' 100 ns timer resolution.
- `dist_sq_calls`, `nodes_visited`, `hits`: per-query means. `dist_sq_calls` is the main work metric; `nodes_visited` counts grid cells or tree nodes.
- `memory_bytes`: heap estimate from `memory_bytes()`. For static indices, the point array is excluded, so `BruteForce` reports `0`, `UniformGrid` counts `cell_start` and `atom_ids`, and `KdTree` counts its 12-byte node arena and `indices`. `HashGrid` and `DynamicKdTree` own their point slots and include them in the total.
- `note`: empty unless a measurement was skipped (for example, `BruteForce` timing above `BRUTE_TIMING_MAX_N = 1e6`).

| file | contents | purpose |
|---|---|---|
| `scaling.csv` | uniform, clustered (Gaussian blobs of 1,000 atoms), and needle (100:1:1 rod) clouds at `n = 1e3, 1e4, 1e5, 1e6`; `r = 4, 8` Å; `BruteForce`, `UniformGrid` and `HashGrid` (`cell = r`), and default `KdTree` | Tracks how work and latency scale with `n` at constant density (flat hit count per query while `BruteForce` grows linearly). |
| `real.csv` | `1HSG`, `4HHB`, `1AON`, and `4V5D` at `r = 4, 6, 8, 10, 12` Å (contact through pocket radii); same four indices | Compares the indices on real protein coordinates across a 190x size range. |
| `grid_sweep.csv` | `UniformGrid` and `HashGrid` with `cell = r * {0.25, 0.5, 1, 2, 4}`; `r = 4, 8, 12`; uniform `1e5`, clustered `1e5`, and `1AON` | Measures the cell-size trade-off between empty-cell probes (small cells) and wasted distance checks (large cells). |
| `kdtree_sweep.csv` | `KdTree` across `{Cyclic, LongestSpread}` x leaf capacity `{4, 16, 64}`; `r = 4, 8, 12`; uniform, clustered, needle `1e5`, and `1AON` | Compares split policies and leaf capacities; the elongated needle cloud separates `LongestSpread` from `Cyclic`. |

### Dynamic workload suite (`dynamic.csv`)

Columns: `dataset,distribution,n0,ops,mix,radius,index,params,total_ms,amortized_us_per_op,insert_us,delete_us,query_us,rebuilds,dist_sq_calls,final_n,memory_bytes,matches_brute`

`HashGrid` (`cell = r = 8` Å) and `DynamicKdTree` start from `n0 = 1e4` or `1e5` uniform or clustered points and execute the same seeded sequence of 10,000 operations.

- `mix`: insert/delete/query percentages (`50/25/25` update-heavy or `10/10/80` query-heavy).
- `total_ms`: median of 5 runs of the full sequence, excluding the initial build. `amortized_us_per_op` is `total_ms * 1000 / ops`.
- `insert_us`, `delete_us`, `query_us`: per-operation means from a separate pass that times each operation individually.
- `rebuilds`: full `O(n log n)` rebuilds triggered during the sequence. `DynamicKdTree` rebuilds when pending inserts reach `max(sqrt(n), 64)` or tombstones reach 25% of the tree; `HashGrid` updates locally and reports `0`.
- `dist_sq_calls`: mean per query. `final_n` and `memory_bytes` are recorded after the final operation.
- Every query in the verification pass is checked against a brute-force scan of a shadow copy of the live points.

### Exact k-NN suite (`knn.csv`)

Columns: `dataset,distribution,n,k,index,params,build_ms,query_us_median,query_us_p95,dist_sq_calls,nodes_visited,memory_bytes,matches_brute`

Compares `BruteForce::knn_query` against `KdTree::knn_query` on synthetic (`uniform`, `clustered`, `needle` at `n = 1e5`) and real proteins (`1HSG`, `4HHB`, `1AON`, `4V5D`) across `k = 1, 8, 16, 32` (`--quick` runs `uniform` at `n = 2,000` and `1HSG` at `k = 1, 8`). Every query result is checked for exact index-order parity against `BruteForce`.

### Contact graph suite (`contact_graph.csv`)

Columns: `dataset,n,contact_radius,index,params,build_ms,query_ms,num_edges,avg_degree,max_degree,num_components,largest_component,dist_sq_calls,nodes_visited,matches_brute`

Builds all-pairs non-covalent contact graphs at `r = 4.0` Å and computes Union-Find connected-component summaries across `1HSG`, `4HHB`, `1C1G`, `1AON`, and `4V5D` (`--quick` runs `1HSG`). Edge lists and component sizes are verified identical across `BruteForce` (`n <= 10,000`), `UniformGrid`, `HashGrid`, and `KdTree`.
