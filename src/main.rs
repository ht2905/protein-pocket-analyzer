//! The library is exercised by separate binaries; this one only prints usage.

fn main() {
    println!(
        "Protein Pocket Geometry Analyzer\n\n\
         Binaries:\n  \
         cargo run --release --bin gui            interactive demo (egui)\n  \
         cargo run --release --bin bench          benchmark sweep -> CSV\n  \
         cargo run --release --bin bench_kdtree   KD-tree split/leaf sweep\n  \
         cargo run --release --bin bench_dynamic  dynamic index benchmark"
    );
}
