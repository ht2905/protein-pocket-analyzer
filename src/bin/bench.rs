//! Report benchmark runner: writes one CSV per suite plus meta.txt.
//!
//! cargo run --release --bin bench -- [--suite all|scaling|real|grid|kdtree|dynamic|knn|contact]
//!                                    [--out DIR] [--quick]
//!
//! Defaults: --suite all --out results/. Every query of every index is checked
//! against BruteForce; a mismatch aborts the run. See README.md for the columns.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use protein_pocket_analyzer::report::{
    Config, SEED, suite_contact, suite_dynamic, suite_grid, suite_kdtree, suite_knn, suite_real,
    suite_scaling,
};

type Suite = fn(Config) -> String;

/// (CLI name, output file, runner), in run order.
const SUITES: [(&str, &str, Suite); 7] = [
    ("scaling", "scaling.csv", suite_scaling),
    ("real", "real.csv", suite_real),
    ("grid", "grid_sweep.csv", suite_grid),
    ("kdtree", "kdtree_sweep.csv", suite_kdtree),
    ("dynamic", "dynamic.csv", suite_dynamic),
    ("knn", "knn.csv", suite_knn),
    ("contact", "contact_graph.csv", suite_contact),
];

fn usage(code: i32) -> ! {
    eprintln!(
        "usage: bench [--suite all|scaling|real|grid|kdtree|dynamic|knn|contact] [--out DIR] [--quick]"
    );
    std::process::exit(code);
}

/// First line of a command's stdout, or "unknown".
fn command_line(cmd: &str, args: &[&str]) -> String {
    Command::new(cmd)
        .args(args)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .next()
                .map(|l| l.trim().to_string())
        })
        .filter(|l| !l.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

/// CPU model by the cheapest source per OS; "unknown" if none works.
fn cpu_model() -> String {
    if cfg!(target_os = "windows") {
        // Registry name, e.g. "AMD Ryzen 7 5800H with Radeon Graphics".
        let out = Command::new("reg")
            .args([
                "query",
                r"HKLM\HARDWARE\DESCRIPTION\System\CentralProcessor\0",
                "/v",
                "ProcessorNameString",
            ])
            .output();
        if let Ok(o) = out {
            let text = String::from_utf8_lossy(&o.stdout);
            if let Some(name) = text
                .lines()
                .find_map(|l| l.split("REG_SZ").nth(1))
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                return name.to_string();
            }
        }
        std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unknown".into())
    } else if cfg!(target_os = "macos") {
        command_line("sysctl", &["-n", "machdep.cpu.brand_string"])
    } else {
        std::fs::read_to_string("/proc/cpuinfo")
            .ok()
            .and_then(|s| {
                s.lines()
                    .find(|l| l.starts_with("model name"))
                    .and_then(|l| l.split(':').nth(1))
                    .map(|m| m.trim().to_string())
            })
            .unwrap_or_else(|| "unknown".into())
    }
}

fn main() {
    let mut suite = "all".to_string();
    let mut out = PathBuf::from("results");
    let mut quick = false;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "-h" | "--help" => usage(0),
            "--quick" => quick = true,
            "--suite" => suite = args.next().unwrap_or_else(|| usage(2)),
            "--out" => out = args.next().unwrap_or_else(|| usage(2)).into(),
            _ => usage(2),
        }
    }
    let selected: Vec<_> = SUITES
        .iter()
        .filter(|(name, _, _)| suite == "all" || suite == *name)
        .collect();
    if selected.is_empty() {
        usage(2);
    }
    let profile = if cfg!(debug_assertions) {
        eprintln!("warning: debug build, timings are meaningless; use --release");
        "debug"
    } else {
        "release"
    };
    std::fs::create_dir_all(&out).expect("create output directory");

    let cfg = Config { quick };
    let start = Instant::now();
    let mut timings = String::new();
    for (name, file, run) in selected {
        let t = Instant::now();
        let csv = run(cfg);
        let path = out.join(file);
        std::fs::write(&path, csv).expect("write CSV");
        let secs = t.elapsed().as_secs_f64();
        eprintln!("wrote {} ({secs:.1} s)", path.display());
        writeln!(timings, "suite_{name}_s: {secs:.1}").unwrap();
    }
    let total = start.elapsed().as_secs_f64();

    let mut meta = String::new();
    writeln!(meta, "cpu: {}", cpu_model()).unwrap();
    let cores = std::thread::available_parallelism().map_or(0, |n| n.get());
    writeln!(meta, "logical_cores: {cores}").unwrap();
    writeln!(
        meta,
        "os_arch: {} {}",
        std::env::consts::OS,
        std::env::consts::ARCH
    )
    .unwrap();
    writeln!(meta, "rustc: {}", command_line("rustc", &["--version"])).unwrap();
    writeln!(
        meta,
        "git_commit: {}",
        command_line("git", &["rev-parse", "HEAD"])
    )
    .unwrap();
    writeln!(meta, "profile: {profile}").unwrap();
    writeln!(meta, "seed: {SEED:#018x}").unwrap();
    writeln!(meta, "quick: {quick}").unwrap();
    writeln!(meta, "suite: {suite}").unwrap();
    meta.push_str(&timings);
    writeln!(meta, "total_s: {total:.1}").unwrap();
    std::fs::write(out.join("meta.txt"), &meta).expect("write meta.txt");
    eprint!("{meta}");
}
