//! The library is exercised by separate binaries; this one only prints usage.

fn main() {
    println!(
        "Protein Pocket Geometry Analyzer\n\n\
         Binaries:\n  \
         cargo run --release --bin gui     interactive demo (egui; feature `gui`)\n  \
         cargo run --release --bin bench   benchmark suites -> CSV (scaling, real, grid, kdtree, dynamic, knn, contact)"
    );
}
