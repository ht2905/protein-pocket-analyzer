//! Smoke test of the report runner: `bench --suite all --quick` must write every
//! CSV with the documented header, well-formed rows, and only verified results.

use std::path::Path;
use std::process::Command;

use protein_pocket_analyzer::report::{
    CONTACT_HEADER, DYNAMIC_HEADER, KNN_COMPARE_HEADER, KNN_HEADER, RADIUS_HEADER, STATIC_HEADER,
};

#[test]
fn quick_run_writes_all_csvs_with_headers() {
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join("bench_quick");
    let _ = std::fs::remove_dir_all(&out);
    let status = Command::new(env!("CARGO_BIN_EXE_bench"))
        .args(["--suite", "all", "--quick", "--out"])
        .arg(&out)
        .status()
        .expect("run bench");
    assert!(status.success(), "bench --quick failed: {status}");

    for (file, header) in [
        ("scaling.csv", STATIC_HEADER),
        ("real.csv", STATIC_HEADER),
        ("grid_sweep.csv", STATIC_HEADER),
        ("kdtree_sweep.csv", STATIC_HEADER),
        ("radius_sweep.csv", RADIUS_HEADER),
        ("dynamic.csv", DYNAMIC_HEADER),
        ("knn.csv", KNN_HEADER),
        ("knn_compare.csv", KNN_COMPARE_HEADER),
        ("contact_graph.csv", CONTACT_HEADER),
    ] {
        let text = std::fs::read_to_string(out.join(file)).expect(file);
        let mut lines = text.lines();
        assert_eq!(lines.next(), Some(header), "{file}: header");
        let columns: Vec<&str> = header.split(',').collect();
        let matches = columns.iter().position(|&c| c == "matches_brute").unwrap();
        let rows: Vec<&str> = lines.collect();
        assert!(!rows.is_empty(), "{file}: no rows");
        for row in rows {
            let fields: Vec<&str> = row.split(',').collect();
            assert_eq!(fields.len(), columns.len(), "{file}: {row}");
            assert_eq!(fields[matches], "true", "{file}: {row}");
        }
    }

    let meta = std::fs::read_to_string(out.join("meta.txt")).expect("meta.txt");
    for key in ["cpu:", "rustc:", "quick: true", "total_s:"] {
        assert!(meta.contains(key), "meta.txt lacks {key}");
    }
}

#[test]
fn single_suite_run_keeps_the_other_meta_fields() {
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join("bench_radius_only");
    let _ = std::fs::remove_dir_all(&out);
    std::fs::create_dir_all(&out).unwrap();
    let old = "cpu: test\nsuite: all\nsuite_grid_s: 1.1\ntotal_s: 32.3\n";
    std::fs::write(out.join("meta.txt"), old).unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_bench"))
        .args(["--suite", "radius", "--quick", "--n", "500", "--out"])
        .arg(&out)
        .status()
        .expect("run bench");
    assert!(status.success(), "bench --suite radius failed: {status}");

    let meta = std::fs::read_to_string(out.join("meta.txt")).unwrap();
    for line in old.lines() {
        assert!(meta.lines().any(|l| l == line), "meta.txt lost {line:?}");
    }
    assert!(meta.contains("suite_radius_s: "), "{meta}");
    assert!(meta.contains("quick=true; n=500"), "{meta}");
    let files = std::fs::read_dir(&out).unwrap().count();
    assert_eq!(files, 2, "only radius_sweep.csv and meta.txt");
}
