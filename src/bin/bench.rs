//! Report benchmark runner: writes one CSV per suite plus meta.txt.
//!
//! cargo run --release --bin bench -- [--suite all|scaling|real|grid|kdtree|radius|dynamic|knn|
//!                                     knn_compare|contact] [--out DIR] [--quick] [--n N]
//!
//! Defaults: --suite all --out results/. Every query of every index is checked
//! against BruteForce; a mismatch aborts the run. See README.md for the columns.
//! `--n` sets N of the radius suite and needs `--suite radius`.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use protein_pocket_analyzer::report::{
    Config, SEED, suite_contact, suite_dynamic, suite_grid, suite_kdtree, suite_knn,
    suite_knn_compare, suite_radius, suite_real, suite_scaling,
};

type Suite = fn(Config) -> String;

/// (CLI name, output file, runner), in run order.
const SUITES: [(&str, &str, Suite); 9] = [
    ("scaling", "scaling.csv", suite_scaling),
    ("real", "real.csv", suite_real),
    ("grid", "grid_sweep.csv", suite_grid),
    ("kdtree", "kdtree_sweep.csv", suite_kdtree),
    ("radius", "radius_sweep.csv", suite_radius),
    ("dynamic", "dynamic.csv", suite_dynamic),
    ("knn", "knn.csv", suite_knn),
    ("knn_compare", "knn_compare.csv", suite_knn_compare),
    ("contact", "contact_graph.csv", suite_contact),
];

fn usage(code: i32) -> ! {
    eprintln!(
        "usage: bench [--suite all|scaling|real|grid|kdtree|radius|dynamic|knn|knn_compare|contact] \
         [--out DIR] [--quick] [--n N (radius suite only)]"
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

/// Sets `key: value` lines in the text of a meta.txt. A known key is replaced in
/// place, a new one goes before `total_s`; every other line is kept.
fn merge_meta(existing: &str, updates: &[(String, String)]) -> String {
    let mut lines: Vec<String> = existing.lines().map(String::from).collect();
    for (key, value) in updates {
        let line = format!("{key}: {value}");
        let find = |k: &str| {
            lines
                .iter()
                .position(|l| l.split_once(':').is_some_and(|(name, _)| name == k))
        };
        match (find(key), find("total_s")) {
            (Some(i), _) => lines[i] = line,
            (None, Some(i)) => lines.insert(i, line),
            (None, None) => lines.push(line),
        }
    }
    lines.join("\n") + "\n"
}

fn main() {
    let mut suite = "all".to_string();
    let mut out = PathBuf::from("results");
    let mut quick = false;
    let mut n: Option<usize> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "-h" | "--help" => usage(0),
            "--quick" => quick = true,
            "--suite" => suite = args.next().unwrap_or_else(|| usage(2)),
            "--out" => out = args.next().unwrap_or_else(|| usage(2)).into(),
            "--n" => {
                n = args.next().and_then(|v| v.parse().ok()).filter(|&n| n > 0);
                if n.is_none() {
                    usage(2);
                }
            }
            _ => usage(2),
        }
    }
    if n.is_some() && suite != "radius" {
        usage(2);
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

    let cfg = Config { quick, n };
    let start = Instant::now();
    let mut timings: Vec<(String, String)> = Vec::new();
    for (name, file, run) in selected {
        let t = Instant::now();
        let csv = run(cfg);
        let path = out.join(file);
        std::fs::write(&path, csv).expect("write CSV");
        let secs = t.elapsed().as_secs_f64();
        eprintln!("wrote {} ({secs:.1} s)", path.display());
        timings.push((format!("suite_{name}_s"), format!("{secs:.1}")));
    }
    let total = start.elapsed().as_secs_f64();

    let rustc = command_line("rustc", &["--version"]);
    let commit = command_line("git", &["rev-parse", "HEAD"]);
    let meta_path = out.join("meta.txt");

    // A single suite must not erase what meta.txt says about the other CSVs:
    // update only its own lines, including the build it ran with.
    if suite != "all"
        && let Ok(existing) = std::fs::read_to_string(&meta_path)
    {
        let mut run =
            format!("git_commit={commit}; rustc={rustc}; profile={profile}; quick={quick}");
        if let Some(n) = n {
            write!(run, "; n={n}").unwrap();
        }
        timings.push((format!("suite_{suite}_run"), run));
        let meta = merge_meta(&existing, &timings);
        std::fs::write(&meta_path, &meta).expect("write meta.txt");
        eprint!("{meta}");
        return;
    }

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
    writeln!(meta, "rustc: {rustc}").unwrap();
    writeln!(meta, "git_commit: {commit}").unwrap();
    writeln!(meta, "profile: {profile}").unwrap();
    writeln!(meta, "seed: {SEED:#018x}").unwrap();
    writeln!(meta, "quick: {quick}").unwrap();
    writeln!(meta, "suite: {suite}").unwrap();
    writeln!(meta, "total_s: {total:.1}").unwrap();
    let meta = merge_meta(&meta, &timings);
    std::fs::write(&meta_path, &meta).expect("write meta.txt");
    eprint!("{meta}");
}

#[cfg(test)]
mod tests {
    use super::merge_meta;

    #[test]
    fn merge_meta_replaces_or_inserts_and_keeps_the_rest() {
        let up = |k: &str, v: &str| (k.to_string(), v.to_string());
        let old = "cpu: X: 1\nsuite: all\nsuite_grid_s: 1.1\ntotal_s: 9.0\n";
        let new = merge_meta(
            old,
            &[up("suite_radius_s", "2.0"), up("suite_grid_s", "3.0")],
        );
        assert_eq!(
            new,
            "cpu: X: 1\nsuite: all\nsuite_grid_s: 3.0\nsuite_radius_s: 2.0\ntotal_s: 9.0\n"
        );
        assert_eq!(merge_meta(&new, &[up("suite_radius_s", "2.0")]), new);
        assert_eq!(merge_meta("", &[up("a", "1")]), "a: 1\n");
    }
}
