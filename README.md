# Protein Pocket Analyzer

A DSA project that compares spatial indices (BruteForce, UniformGrid, HashGrid,
KdTree, DynamicKdTree) for 3D radius-neighbor queries on protein atom coordinates.
See `CLAUDE.md` for the layout and the core contract.

```sh
cargo test --all-targets
cargo run --release --bin gui        # interactive demo
```

## Benchmark data for the report

```sh
cargo run --release --bin bench -- --suite all --out results/
cargo run --release --bin bench -- --suite all --quick --out results/   # smoke run, seconds
```

`--suite` accepts `all`, `scaling`, `real`, `grid`, `kdtree` or `dynamic`. Each
suite writes one CSV into the `--out` directory, which defaults to `results/` and
is git-ignored. Every run also writes `meta.txt` with the CPU model, core count,
OS, `rustc` version, git commit, build profile, seed and the runtime of each suite.

All data comes from a fixed seed (`report::SEED`), so the data and the work counts
are the same on every run; only the timings vary. Every query of every index is
compared with BruteForce, and one mismatch aborts the run with the dataset, index,
query and radius. So `matches_brute` is always `true` in a file that finished.
Real structures must be present in `data/raw/` (see
`scripts/download_pdb_ladder.sh`); missing ones are skipped with a warning.

### Static CSVs (scaling, real, grid_sweep, kdtree_sweep)

Columns: `dataset,distribution,n,radius,index,params,build_ms,query_us_median,
query_us_p95,dist_sq_calls,nodes_visited,hits,memory_bytes,matches_brute,note`

- `params`: the index configuration, separated by semicolons:
  - grids: `cell=<actual edge>;ratio=<edge/r>` (UniformGrid may enlarge the edge
    to limit the number of cells)
  - KdTree: `split=<policy>;leaf=<capacity>`
  - BruteForce: `-`
- `build_ms`: median of 5 builds.
- `query_us_median`, `query_us_p95`: latency per query in µs, with warm caches.
  - Each of the 200 query points is timed 5 times, and its median is kept.
  - The median and 95th percentile are then taken over the query points.
  - Sub-µs queries are repeated back to back inside one timed sample, because
    the timer resolution is 100 ns on Windows.
- `dist_sq_calls` (the main work metric), `nodes_visited` (cells or tree nodes)
  and `hits`: means per query.
- `memory_bytes`: the index's own heap estimate (`memory_bytes()`), counting
  heap structures only.
  - It counts vector lengths or capacities times element size, plus the hash
    table for HashGrid.
  - The point copy that every index holds is not counted, so BruteForce is 0.
  - HashGrid and DynamicKdTree have no outside copy, so they do count their
    point slots.
- `note`: empty, or why a value is missing. If BruteForce query timing is
  skipped above `BRUTE_TIMING_MAX_N` (1e6, currently never), it says so here.

| file | contents | question it answers |
|---|---|---|
| `scaling.csv` | synthetic uniform, clustered (Gaussian blobs of 1000 atoms) and needle (100:1:1 rod) data, n = 1e3, 1e4, 1e5, 1e6; r = 4, 8 Å; BruteForce, UniformGrid and HashGrid (cell = r), KdTree (default) | How do work and time grow with n? Density is constant, so hits per query stay flat while BruteForce grows linearly. |
| `real.csv` | 1HSG, 4HHB, 1AON, 4V5D at r = 4, 6, 8, 10, 12 Å (contact to pocket size); same four indices | How do the indices compare on real proteins? |
| `grid_sweep.csv` | UniformGrid and HashGrid with cell = r × {0.25, 0.5, 1, 2, 4}; r = 4, 8, 12; uniform 1e5, clustered 1e5, 1AON | What does cell-size tuning do? Small cells mean many cell probes, large cells mean many wasted distance tests. |
| `kdtree_sweep.csv` | KdTree with split policy {Cyclic, LongestSpread} × leaf size {4, 16, 64}; r = 4, 8, 12; uniform, clustered, needle 1e5, 1AON | How do the split strategy and leaf size affect it? The needle data separates the two policies. |

### Dynamic CSV (dynamic.csv)

Columns: `dataset,distribution,n0,ops,mix,radius,index,params,total_ms,
amortized_us_per_op,insert_us,delete_us,query_us,rebuilds,dist_sq_calls,final_n,
memory_bytes,matches_brute`

HashGrid (cell = r = 8 Å) and DynamicKdTree are each built from n0 = 1e4 or 1e5
uniform or clustered points. Each then runs the same seeded sequence of 10,000
operations.
- `mix` is insert/delete/query in percent: `50/25/25` (update-heavy) or
  `10/10/80` (query-heavy).
- `total_ms`: median of 5 runs of the whole sequence, excluding the initial
  build. `amortized_us_per_op` = `total_ms * 1000 / ops`.
- `insert_us`, `delete_us`, `query_us`: mean per operation kind, from a separate
  pass that times each operation on its own.
- `rebuilds`: full O(n log n) rebuilds during the sequence. DynamicKdTree rebuilds
  when its pending buffer reaches max(√n, 64) inserts or tombstones reach 25 % of
  the tree. HashGrid never rebuilds: its updates are local, so it shows 0.
- `dist_sq_calls`: mean per query.
- `final_n`, `memory_bytes`: values after the sequence.
- Queries are checked against a brute-force scan of a shadow copy of the live
  points.
