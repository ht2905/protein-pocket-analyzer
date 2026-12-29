# Protein Pocket Analyzer

This Rust crate implements and benchmarks four 3D spatial indices (`BruteForce`, `UniformGrid`, `KdTree`, and `DynamicKdTree`) for fixed-radius queries, exact `k`-NN, and atomic contact graphs on synthetic clouds (`10³` to `10⁶` points) and real RCSB protein structures (`1HSG` to `4V5D`, up to `296,042` atoms).

Built as a two-person final project for **Data Structures and Algorithms (`IT013IU`, HCMIU – VNU-HCM)**, where it scored **90/100 (second highest in the class)**.

- **Interactive Slide Deck:** [presentation/presentation.html](./presentation/presentation.html) (Quarto Reveal.js deck with 14 embedded interactive steppers and live benchmark charts; also hosted at [dsa-pocket.hoangqtran.com](https://dsa-pocket.hoangqtran.com)).
- **Verification:** `103` passing headless tests (`cargo test --no-default-features --all-targets`); every benchmark query asserts exact set- and order-parity (`matches_brute = true`) against `BruteForce`.

![Interactive 3D viewer showing KdTree search trace and 4-index parity on 4HHB](presentation/figures/gui-live-demo.jpg)

## Key Benchmark Highlights

Single-threaded `--release` measurements on `AMD Ryzen AI 7 H 450` (`rustc 1.100.1`, seed `0x5eed2026be7c0001`). Full CSVs and hardware metadata are tracked under [results/](./results/).

| Workload | Baseline (`BruteForce`) | Best Spatial Index | Speedup / Work Reduction |
| :--- | :--- | :--- | :--- |
| Synthetic uniform `n = 1,000,000`, `r = 4 Å` | `1,000,000` `dist²` · `502.9 µs` | `UniformGrid`: `127` `dist²` · `0.18 µs` | **2,874×** faster (`7,877×` fewer checks) |
| Real ribosome `4V5D` (`296,042` atoms), `r = 4 Å` | `296,042` `dist²` · `147.8 µs` | `UniformGrid`: `33` `dist²` · `0.10 µs` | **1,528×** faster (`9,089×` fewer checks) |
| Real hemoglobin `4HHB` (`4,558` atoms), `r = 4 Å` | `4,558` `dist²` · `2.32 µs` | `UniformGrid`: `42` `dist²` · `0.10 µs` | **23×** faster (`108×` fewer checks) |
| Exact `k`-NN on `extreme` dense cluster (`n = 100k`, `k = 1`) | `100,000` `dist²` · `169.3 µs` | `KdTree`: `58` `dist²` · `0.23 µs` (`Grid`: `15.9 µs`) | **69×** faster than `UniformGrid` (`182×` fewer checks) |
| Exact `k`-NN on `4V5D` sparse void (`296,042` atoms, `k = 1`) | `296,042` `dist²` · `770.5 µs` | `KdTree`: `3.10 µs` (`Grid cell=4`: `14.7 µs`) | **4.7×** faster and **1.9×** less RAM (`1.9` vs `3.6 MiB`) |
| All-pairs `4 Å` contact graph + Union-Find on `4V5D` | `O(n²)` infeasible | `UniformGrid`: `2,027,013` edges in `148 ms` | `KdTree`: `190 ms` (identical edge & component counts) |

**No single winner:** `UniformGrid` wins fixed-radius queries on bounded-density clouds (`42/44` main scaling and real-protein settings) and builds faster (`1.8` vs `5.1 ms` at `n = 100k`); `KdTree` (`LongestSpread`, flat `Vec<KdNode>` arena, leaf capacity `16`) wins exact `k`-NN, skewed/elongated geometry (`3.3×` fewer checks than `Cyclic` on 100:1 needles), large variable radii, and sparse bounding boxes; `DynamicKdTree` supports `O(1)` uncompacted inserts/deletes (`~300×` cheaper per insert than rebuilding from scratch at `n = 100k`).

## Authors & Contributions

This repository is a two-person co-authored project (`78` commits total):

- **Trần Quốc Hoàng (`41` commits):** Static `KdTree` (flat arena, `LongestSpread` + introselect median), bounded Max-Heap exact `k`-NN, `DynamicKdTree` (stable IDs, tombstones, pending buffer, amortized compaction), streaming `mmCIF`/`.cif.gz` parser, DSU contact-graph module, GUI feature-gating/polish, `KdTree`/`k`-NN benchmarks, and the Quarto Reveal.js slide deck + algorithm steppers.
- **Nguyễn Phước Lộc (`37` commits):** CSR `UniformGrid` + AABB corner pruning and ring-expanding `k`-NN, legacy PDB parser, `SearchTrace` 3D instrumentation, synthetic/real/radius/`knn_compare` benchmark suites, initial `eframe`/`egui` 3D viewer, Rust systems architecture rationale, and interactive benchmark visualizations.

## Implemented Indices & Safety Invariants

Four spatial indices implement the shared `SpatialIndex` trait (`src/index.rs`):

1. **`BruteForce`** (`src/brute.rs`): linear scan baseline and correctness oracle.
2. **`UniformGrid`** (`src/grid.rs`): 2-pass counting-sort Compressed Sparse Row (CSR) layout, AABB corner pruning for fixed-radius queries, and ring-expanding Max-Heap `k`-NN.
3. **`KdTree`** (`src/kdtree.rs`): flat `Vec<KdNode>` arena, `LongestSpread` / `Cyclic` split policies, `select_nth_unstable_by` median partitioning, near-first traversal, and bounded Max-Heap exact `k`-NN.
4. **`DynamicKdTree`** (`src/dynamic_kdtree.rs`): `O(1)` uncompacted inserts (`pending[]`) and deletes (tombstone flags + LIFO ID recycling) with automatic compaction at `|pending| ≥ max(⌊√live⌋, 64)` or `tombstones ≥ max(25%·tree_len, 64)`.

All four indices reject non-finite coordinates during construction or insertion. Negative radii, `NaN` radii, and non-finite query points return empty results with zero distance evaluations.

## Quick Start

```sh
cargo test --all-targets
cargo test --no-default-features --all-targets  # library and bench only (skips eframe)
cargo run --release --bin gui                   # interactive 3D viewer (eframe/egui)
```

Download the RCSB protein ladder (`1HSG`, `4HHB`, `1C1G`, `1AON`, `4V5D`) and run the benchmark suites:

```sh
./scripts/download_pdb_ladder.sh
cargo run --release --bin bench -- --suite all --out results/
cargo run --release --bin bench -- --suite all --quick --out results/   # short smoke run
```

Rebuild the merged Quarto presentation:

```sh
cd presentation && quarto render presentation.qmd
```

## Repository Layout

- `src/`: `SpatialIndex`, `DynamicIndex`, and `QueryStats` (`index.rs`), `Point3` (`point.rs`), the four indices (`brute.rs`, `grid.rs`, `kdtree.rs`, `dynamic_kdtree.rs`), streaming PDB and mmCIF parsers (`pdb.rs`), DSU contact-graph construction (`contact_graph.rs`), search-trace recording (`trace.rs`), seeded synthetic generators (`uniform`, `clustered`, `needle`, `extreme`, `multi-density` in `datagen.rs`), and benchmark harnesses (`report.rs`).
- `src/bin/`: `bench.rs` and `gui/` (`main.rs`, `panels.rs`, `canvas.rs`, `engine.rs`, `view.rs`). The `gui` binary sits behind the default-on `gui` Cargo feature so headless builds can pass `--no-default-features`.
- `tests/`: oracle equivalence and boundary checks (`equivalence.rs`), dynamic index contract tests (`dynamic.rs`), contact-graph tests (`contact_graph.rs`), trace invariants (`trace.rs`), real-structure parsing (`pdb_real.rs`), and `bench` CLI smoke tests (`bench_cli.rs`).
- `scripts/`: `download_pdb_ladder.sh` fetches RCSB structures (`1HSG.pdb`, `4HHB.pdb`, `1C1G.pdb`, `1AON.pdb`, `4V5D.cif.gz`; set `INCLUDE_EXTREME=1` for `3J3Q.cif.gz`) into `data/raw/`. `open_pymol_demo.sh` opens the PyMOL scenes in `demo_pymol.pml` (`PYMOL_ENV`, default `sbvs`).
- `presentation/`: merged Quarto Reveal.js slide deck (`presentation.qmd`), editorial theme (`editorial_reveal.scss`), 14 interactive HTML/SVG widgets (`widgets/`), static figures (`figures/`), and self-contained rendered HTML (`presentation.html`).

## Benchmark Suites

`bench --suite` accepts `all`, `scaling`, `real`, `grid`, `kdtree`, `radius`, `dynamic`, `knn`, `knn_compare`, or `contact`. Each suite writes one CSV to `--out` (default `results/`), along with `meta.txt` recording CPU model, logical core count, OS/architecture, `rustc` version, git commit, build profile, seed, and per-suite runtime.

Running a single suite into a directory that already has a `meta.txt` keeps its existing fields and updates only `suite_<name>_s` and `suite_<name>_run`. Synthetic inputs and operation sequences use a fixed seed (`report::SEED`), so datasets and work counters repeat identically across runs. Every query checks its output against `BruteForce`; any mismatch aborts before writing the CSV.

The CSVs and `meta.txt` in `results/` are tracked in git even though `.gitignore` lists `results/` (add new result files with `git add -f`).

### Static Radius Suites (`scaling.csv`, `real.csv`, `grid_sweep.csv`, `kdtree_sweep.csv`)

Columns: `dataset,distribution,n,radius,index,params,build_ms,query_us_median,query_us_p95,dist_sq_calls,nodes_visited,hits,memory_bytes,matches_brute,note`

- `params`: `cell=<actual edge>;ratio=<edge/r>` for `UniformGrid` (enlarges the edge if the cell count would exceed its cap), `split=<policy>;leaf=<capacity>` for `KdTree`, and `-` for `BruteForce`.
- `build_ms`: median of 5 builds.
- `query_us_median`, `query_us_p95`: warm-cache latency per query in microseconds (200 query points × 5 timed runs each; sub-microsecond queries batch inside one timed sample).
- `dist_sq_calls`, `nodes_visited`, `hits`: per-query means. `dist_sq_calls` is the hardware-independent primary work metric.
- `memory_bytes`: heap estimate from `memory_bytes()`. For static indices, the point array is excluded (`BruteForce` = `0`, `UniformGrid` = `cell_start` + `atom_ids`, `KdTree` = flat node arena + `indices`); `DynamicKdTree` owns its point slots and includes them.

| File | Contents | Purpose |
| :--- | :--- | :--- |
| `scaling.csv` | `uniform`, `clustered`, and `needle` (100:1:1 rod) at `n = 10³..10⁶`; `r = 4, 8 Å`; `BruteForce`, `UniformGrid` (`cell = r`), `KdTree` | Tracks work and latency scaling with `n` at constant density. |
| `real.csv` | `1HSG`, `4HHB`, `1AON`, and `4V5D` at `r = 4, 6, 8, 10, 12 Å` | Compares indices on real protein coordinates across a 190× size range. |
| `grid_sweep.csv` | `UniformGrid` with `cell = r * {0.25, 0.5, 1, 2, 4}`; `r = 4, 8, 12`; `uniform` `10⁵`, `clustered` `10⁵`, `1AON` | Measures the cell-size trade-off between empty-cell probes and wasted distance checks. |
| `kdtree_sweep.csv` | `KdTree` across `{Cyclic, LongestSpread}` × leaf capacity `{4, 16, 64}`; `r = 4, 8, 12`; `uniform`, `clustered`, `needle` `10⁵`, `1AON` | Compares split policies and leaf capacities; `needle` separates `LongestSpread` from `Cyclic`. |

### Radius Sweep (`radius_sweep.csv`)

Columns: static columns above plus `query_set`.

Tests radius sensitivity and skewed density across `r = 2, 4, 6, 8, 12, 16, 20, 30 Å` at `n = 10⁵` (`--n N` overrides `n` with `--suite radius`). Includes `uniform`, `clustered`, and adversarial `extreme` (90% of points in one `4 Å` central ball, 10% uniform background) with `mixed`, `cluster`, and `background` query sets across `BruteForce`, fixed `cell = 4 Å` `UniformGrid`, rebuilt `cell = r` `UniformGrid`, and `KdTree`.

### Dynamic Workload (`dynamic.csv`)

Columns: `dataset,distribution,n0,ops,mix,radius,index,params,total_ms,amortized_us_per_op,insert_us,delete_us,query_us,rebuilds,dist_sq_calls,final_n,memory_bytes,matches_brute`

`DynamicKdTree` (`r = 8 Å`) starts from `n₀ = 10⁴` or `10⁵` (`uniform` or `clustered`) and runs 10,000 seeded operations under update-heavy (`50/25/25`) and query-heavy (`10/10/80`) mixes. Every query in verification is checked against a brute-force scan of live points.

### Exact `k`-NN (`knn.csv` and `knn_compare.csv`)

- `knn.csv`: compares `BruteForce::knn_query` vs `KdTree::knn_query` on synthetic (`uniform`, `clustered`, `needle`, `n = 10⁵`) and real proteins (`1HSG`, `4HHB`, `1AON`, `4V5D`) across `k = 1, 8, 16, 32`.
- `knn_compare.csv`: three-way exact `k`-NN comparison (`BruteForce`, fixed `4 Å` `UniformGrid`, density-tuned `UniformGrid`, and `KdTree`) across `k = 1, 8, 32, 128` on `uniform`, `multi-density`, `extreme` (`n = 10⁵`), `1HSG`, and `4V5D` with both `dense` and `sparse` query sets. All outputs are ordered by ascending `(dist_sq, id)` and verified against `BruteForce`.

### Contact Graph (`contact_graph.csv`)

Columns: `dataset,n,contact_radius,index,params,build_ms,query_ms,num_edges,avg_degree,max_degree,num_components,largest_component,dist_sq_calls,nodes_visited,matches_brute`

Builds all-pairs non-covalent contact graphs at `r = 4.0 Å` and computes Union-Find connected-component summaries across `1HSG`, `4HHB`, `1C1G`, `1AON`, and `4V5D`. Edge lists and component sizes are verified identical across `BruteForce` (`n ≤ 10,000`), `UniformGrid`, and `KdTree`.

## License

MIT License — see [LICENSE](LICENSE).
