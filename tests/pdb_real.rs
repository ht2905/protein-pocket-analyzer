//! Integration test on a real RCSB structure. Skipped if the file is missing
//! (fetch it with scripts/download_pdb_ladder.sh).

use protein_pocket_analyzer::pdb::{load_pdb, load_structure, positions};
use std::path::Path;

#[test]
fn loads_1hsg() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/raw/1HSG.pdb");
    if !path.exists() {
        eprintln!("skipping: {} not found", path.display());
        return;
    }
    let atoms = load_pdb(&path).unwrap();
    assert!(atoms.len() > 1000, "only {} atoms", atoms.len());
    let pts = positions(&atoms);
    assert_eq!(pts.len(), atoms.len());
    assert!(
        pts.iter()
            .all(|p| p.x.is_finite() && p.y.is_finite() && p.z.is_finite())
    );
}

#[test]
fn loads_4v5d_cif_gz() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/raw/4V5D.cif.gz");
    if !path.exists() {
        eprintln!("skipping: {} not found", path.display());
        return;
    }
    let atoms = load_structure(&path).unwrap();
    assert!(atoms.len() > 100_000, "only {} atoms", atoms.len());
    let pts = positions(&atoms);
    assert_eq!(pts.len(), atoms.len());
    assert!(
        pts.iter()
            .all(|p| p.x.is_finite() && p.y.is_finite() && p.z.is_finite())
    );
}
