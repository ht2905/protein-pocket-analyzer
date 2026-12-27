# Protein Pocket Analyzer

This Rust crate implements and benchmarks four spatial indices (`BruteForce`, `UniformGrid`, `KdTree`, and `DynamicKdTree`) for 3D fixed-radius queries, exact `k`-NN queries, and atomic contact-graph construction on protein coordinates.

All four indices reject non-finite coordinates during construction or insertion. Negative radii, `NaN` radii, and non-finite query points return empty results with zero distance evaluations.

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

- `src/`: `SpatialIndex`, `DynamicIndex`, and `QueryStats` (`index.rs`), `Point3` (`point.rs`), the four indices (`brute.rs`, `grid.rs`, `kdtree.rs`, `dynamic_kdtree.rs`), streaming PDB and mmCIF parsers (`pdb.rs`), DSU contact-graph construction (`contact_graph.rs`), search-trace recording (`trace.rs`), seeded synthetic point generators for the `uniform`, `clustered`, `needle`, `extreme`, and `multi-density` distributions (`datagen.rs`), and the benchmark suites (`report.rs`).
- `src/bin/`: `bench.rs` and `gui/` (`main.rs`, `panels.rs`, `canvas.rs`, `engine.rs`, `view.rs`). The `gui` binary sits behind the default-on `gui` Cargo feature so headless builds can pass `--no-default-features`.
- `tests/`: oracle equivalence and boundary checks (`equivalence.rs`), dynamic index contract tests (`dynamic.rs`), contact-graph tests (`contact_graph.rs`), trace invariants (`trace.rs`), real-structure parsing (`pdb_real.rs`), and `bench` CLI smoke tests (`bench_cli.rs`).
- `scripts/`: `download_pdb_ladder.sh` fetches RCSB structures (`1HSG.pdb`, `4HHB.pdb`, `1C1G.pdb`, `1AON.pdb`, `4V5D.cif.gz`; set `INCLUDE_EXTREME=1` for `3J3Q.cif.gz`) into `data/raw/`. `open_pymol_demo.sh` opens the PyMOL scenes in `demo_pymol.pml` (`PYMOL_ENV`, default `sbvs`).
- `presentation/`: Quarto Reveal.js slide deck (`presentation.qmd`) and rendered HTML (`presentation.html`).

## Benchmark suites

`bench --suite` accepts `all`, `scaling`, `real`, `grid`, `kdtree`, `radius`, `dynamic`, `knn`, `knn_compare`, or `contact`. Each suite writes one CSV to `--out` (default `results/`), along with `meta.txt` recording the CPU model, logical core count, OS/architecture, `rustc` version, git commit, build profile, seed, and per-suite runtime.

Running a single suite into a directory that already has a `meta.txt` keeps its existing fields and only updates `suite_<name>_s` and `suite_<name>_run` (commit, `rustc`, profile, and flags of that run). The other fields, including `total_s`, still describe the last `--suite all` run.

Synthetic inputs and operation sequences use a fixed seed (`report::SEED`), so datasets and work counters repeat identically across runs and only timings vary. Every query checks its output against `BruteForce`; any mismatch aborts the run before the CSV is written, so completed files have `matches_brute` set to `true` on every row. Missing files in `data/raw/` are skipped with a warning.

The CSVs and `meta.txt` in `results/` are tracked in git, although `.gitignore` lists the directory, so changes to them show up in `git status`. Add a new result file with `git add -f`.

### Static radius suites (`scaling.csv`, `real.csv`, `grid_sweep.csv`, `kdtree_sweep.csv`)

Columns: `dataset,distribution,n,radius,index,params,build_ms,query_us_median,query_us_p95,dist_sq_calls,nodes_visited,hits,memory_bytes,matches_brute,note`

- `params`: semicolon-separated settings: `cell=<actual edge>;ratio=<edge/r>` for `UniformGrid` (which enlarges the edge if the cell count would exceed its cap), `split=<policy>;leaf=<capacity>` for `KdTree`, and `-` for `BruteForce`.
- `build_ms`: median of 5 builds.
- `query_us_median`, `query_us_p95`: warm-cache latency per query in microseconds. Each of the 200 query points is timed 5 times, its median is kept, and the median and 95th percentile are taken across the 200 points. Sub-microsecond queries run back to back inside one timed sample to clear Windows' 100 ns timer resolution.
- `dist_sq_calls`, `nodes_visited`, `hits`: per-query means. `dist_sq_calls` is the main work metric; `nodes_visited` counts grid cells or tree nodes.
- `memory_bytes`: heap estimate from `memory_bytes()`. For static indices, the point array is excluded, so `BruteForce` reports `0`, `UniformGrid` counts `cell_start` and `atom_ids`, and `KdTree` counts its 12-byte node arena and `indices`. `DynamicKdTree` owns its point slots and includes them in the total.
- `note`: empty unless a measurement was skipped (for example, `BruteForce` timing above `BRUTE_TIMING_MAX_N = 1e6`).

| file | contents | purpose |
|---|---|---|
| `scaling.csv` | uniform, clustered (Gaussian blobs of 1,000 atoms), and needle (100:1:1 rod) clouds at `n = 1e3, 1e4, 1e5, 1e6`; `r = 4, 8` Å; `BruteForce`, `UniformGrid` (`cell = r`), and default `KdTree` | Tracks how work and latency scale with `n` at constant density (flat hit count per query while `BruteForce` grows linearly). |
| `real.csv` | `1HSG`, `4HHB`, `1AON`, and `4V5D` at `r = 4, 6, 8, 10, 12` Å (contact through pocket radii); same three indices | Compares the indices on real protein coordinates across a 190x size range. |
| `grid_sweep.csv` | `UniformGrid` with `cell = r * {0.25, 0.5, 1, 2, 4}`; `r = 4, 8, 12`; uniform `1e5`, clustered `1e5`, and `1AON` | Measures the cell-size trade-off between empty-cell probes (small cells) and wasted distance checks (large cells). |
| `kdtree_sweep.csv` | `KdTree` across `{Cyclic, LongestSpread}` x leaf capacity `{4, 16, 64}`; `r = 4, 8, 12`; uniform, clustered, needle `1e5`, and `1AON` | Compares split policies and leaf capacities; the elongated needle cloud separates `LongestSpread` from `Cyclic`. |

### Radius sweep suite (`radius_sweep.csv`)

Columns: the static columns above plus a final `query_set`.

Tests how sensitive the indices are to the query radius and to skewed density: `r = 2, 4, 6, 8, 12, 16, 20, 30` Å at `n = 1e5` (`--n N` overrides `n` and requires `--suite radius`; `--quick` runs `n = 2,000` at `r = 2, 8`).

- `distribution`: `uniform`, `clustered`, or `extreme`. In `extreme`, 90% of the points are uniform in one ball of radius 4 Å at the center and 10% are uniform in the same cube as the `uniform` dataset (side `(n / 0.1)^(1/3)`, 100 Å at `n = 1e5`). It is an adversarial input, not a physical density.
- `query_set`: `mixed` (half uniform in the bounding box, half jittered dataset points, as in the other suites) for `uniform` and `clustered`. `extreme` is measured twice: `cluster` (dataset points inside the ball, jittered by up to 1 Å per axis) and `background` (uniform in the bounding box).
- `index` / `params`: `BruteForce` (`-`), `UniformGrid` with a fixed 4 Å cell (`cell=4.0 fixed`), `UniformGrid` rebuilt for every radius (`cell=r`), and `KdTree` (`split=LongestSpread;leaf=16`).
- `build_ms`: all indices except `cell=r` are built once per dataset, so their value repeats across radii.
- `note`: `cell_enlarged_to=<edge>` if the grid had to enlarge the requested cell to stay under its cell cap.

For `extreme` / `background`, compare the median with `query_us_p95` and the mean `dist_sq_calls`: most queries never reach the ball, while the few that do dominate the mean.

### Dynamic workload suite (`dynamic.csv`)

Columns: `dataset,distribution,n0,ops,mix,radius,index,params,total_ms,amortized_us_per_op,insert_us,delete_us,query_us,rebuilds,dist_sq_calls,final_n,memory_bytes,matches_brute`

`DynamicKdTree` (`r = 8` Å) starts from `n0 = 1e4` or `1e5` uniform or clustered points and executes a seeded sequence of 10,000 operations.

- `mix`: insert/delete/query percentages (`50/25/25` update-heavy or `10/10/80` query-heavy).
- `total_ms`: median of 5 runs of the full sequence, excluding the initial build. `amortized_us_per_op` is `total_ms * 1000 / ops`.
- `insert_us`, `delete_us`, `query_us`: per-operation means from a separate pass that times each operation individually.
- `rebuilds`: full `O(n log n)` rebuilds triggered during the sequence. `DynamicKdTree` rebuilds when pending inserts reach `max(sqrt(n), 64)` or tombstones reach 25% of the tree.
- `dist_sq_calls`: mean per query. `final_n` and `memory_bytes` are recorded after the final operation.
- Every query in the verification pass is checked against a brute-force scan of a shadow copy of the live points.

### Exact k-NN suite (`knn.csv`)

Columns: `dataset,distribution,n,k,index,params,build_ms,query_us_median,query_us_p95,dist_sq_calls,nodes_visited,memory_bytes,matches_brute`

Compares `BruteForce::knn_query` against `KdTree::knn_query` on synthetic (`uniform`, `clustered`, `needle` at `n = 1e5`) and real proteins (`1HSG`, `4HHB`, `1AON`, `4V5D`) across `k = 1, 8, 16, 32` (`--quick` runs `uniform` at `n = 2,000` and `1HSG` at `k = 1, 8`). Every query result is checked for exact index-order parity against `BruteForce`.

This suite has no grid; see `knn_compare` for the three-way comparison.

### k-NN comparison suite (`knn_compare.csv`)

Columns: `dataset,distribution,query_set,n,k,index,params,build_us,query_us_median,query_us_p95,dist_sq_calls,nodes_visited,memory_bytes,matches_brute`

Compares exact k-NN on `BruteForce`, `UniformGrid`, and `KdTree` for `k = 1, 8, 32, 128` (`--quick`: `n = 2,000`, `1HSG`, `k = 1, 8`). All three return atom ids ordered by ascending `(dist_sq, id)`, so ties are deterministic; every ordered result is checked against `BruteForce`, and a mismatch aborts the suite.

`UniformGrid::knn_query` scans rings of cells around the query's cell and keeps the best `k` atoms in a max-heap. It stops when the lower bound to all later rings exceeds the current k-th distance, or when no ring is left inside the grid.

- `distribution`: `uniform`, `multi-density`, and `extreme` at `n = 1e5`, plus `protein` (`1HSG` and `4V5D`). `multi-density` has five Gaussian blobs with sigma 1, 3, 8, 20, and 40 Å holding 5, 10, 20, 25, and 35% of the points, centered at random in the cube of the `uniform` dataset, and 5% uniform background in the bounding box of the blobs.
- `query_set`: 200 points each. `dense` is random atoms jittered by up to 1 Å per axis, so regions are queried in proportion to their population. `sparse` is uniform in the bounding box, which is mostly near-empty space for skewed data; for `uniform` data the two sets have the same density.
- `index` / `params`: `BruteForce` (`-`), `UniformGrid` with a 4 Å cell (`cell=<actual edge>;fixed`), `UniformGrid` with the edge `(8 V / n)^(1/3)` for bounding-box volume `V`, i.e. 8 points per cell on average (`cell=<actual edge>;tuned`), and `KdTree` (`split=LongestSpread;leaf=16`).
- `build_us`: median of 5 builds, in microseconds (the older suites report `build_ms`). Each index is built once per dataset, so the value repeats across rows.
- `nodes_visited`: scanned grid cells, including empty ones, or visited tree nodes. The two are not the same unit of work.

Read `query_us_p95` next to the median: on `multi-density` / `dense`, the 4 Å grid is close to `KdTree` at the median, but its slowest queries (p95) take 2 to 5 times as long as those of `KdTree`. Work counts repeat exactly between runs; index ratios within about 10% of 1 can flip, and absolute times shift with the CPU clock.

### Contact graph suite (`contact_graph.csv`)

Columns: `dataset,n,contact_radius,index,params,build_ms,query_ms,num_edges,avg_degree,max_degree,num_components,largest_component,dist_sq_calls,nodes_visited,matches_brute`

Builds all-pairs non-covalent contact graphs at `r = 4.0` Å and computes Union-Find connected-component summaries across `1HSG`, `4HHB`, `1C1G`, `1AON`, and `4V5D` (`--quick` runs `1HSG`). Edge lists and component sizes are verified identical across `BruteForce` (`n <= 10,000`), `UniformGrid`, and `KdTree`.
