//! Integration tests on real RCSB structures. Skipped if the file is missing
//! (fetch it with scripts/download_pdb_ladder.sh).

use flate2::Compression;
use flate2::write::GzEncoder;
use protein_pocket_analyzer::pdb::{
    PdbOptions, load_pdb, load_structure, load_structure_with, positions,
};
use std::io::Write;
use std::path::Path;

#[test]
fn loads_1hsg_and_matches_streaming_gz_and_options() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("data/raw/1HSG.pdb");
    if !path.exists() {
        eprintln!("skipping: {} not found", path.display());
        return;
    }
    let atoms = load_pdb(&path).unwrap();
    assert!(atoms.len() > 1000, "only {} atoms", atoms.len());
    let pts = positions(&atoms);
    assert_eq!(pts.len(), atoms.len());
    assert!(pts.iter().all(|p| p.is_finite()));

    // Streaming .pdb.gz must match uncompressed .pdb atom-for-atom.
    let gz_path = Path::new(env!("CARGO_TARGET_TMPDIR")).join("1HSG_test.pdb.gz");
    let raw = std::fs::read(&path).unwrap();
    let mut enc = GzEncoder::new(
        std::fs::File::create(&gz_path).unwrap(),
        Compression::fast(),
    );
    enc.write_all(&raw).unwrap();
    enc.finish().unwrap();
    let gz_atoms = load_structure(&gz_path).unwrap();
    assert_eq!(gz_atoms, atoms);

    // PdbOptions pre-allocation filter preserves strict subset/superset ordering.
    let no_het = load_structure_with(
        &path,
        PdbOptions {
            include_hetatm: false,
            include_water: false,
        },
    )
    .unwrap();
    let all = load_structure_with(&path, PdbOptions::all()).unwrap();
    assert!(no_het.len() < atoms.len());
    assert!(atoms.len() < all.len());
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
    assert!(pts.iter().all(|p| p.is_finite()));
}
