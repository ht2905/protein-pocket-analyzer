//! Legacy fixed-column PDB parser (ATOM / HETATM records only).
//!
//! Columns are 1-based as in the PDB format guide. Parsing is a single pass
//! over the lines: O(L) time for L lines, O(A) space for the A kept atoms.

use crate::point::Point3;
use std::fmt;
use std::path::Path;

/// One atom record. `pos` is in Angstroms.
#[derive(Clone, Debug, PartialEq)]
pub struct Atom {
    pub name: String,
    pub res_name: String,
    pub chain: char,
    pub res_seq: i32,
    pub element: String,
    pub pos: Point3,
}

/// Which records to keep. Default: ATOM and non-water HETATM (ligands, ions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PdbOptions {
    /// Keep HETATM records (other than water, see `include_water`).
    pub include_hetatm: bool,
    /// Keep water (resName HOH). Only has an effect if `include_hetatm` is set,
    /// because water is always a HETATM record.
    pub include_water: bool,
}

impl Default for PdbOptions {
    fn default() -> Self {
        Self {
            include_hetatm: true,
            include_water: false,
        }
    }
}

impl PdbOptions {
    /// Everything: ATOM, all HETATM, and water.
    pub fn all() -> Self {
        Self {
            include_hetatm: true,
            include_water: true,
        }
    }
}

#[derive(Debug)]
pub enum PdbError {
    Io(std::io::Error),
    /// The ATOM/HETATM line is shorter than 54 characters (no full z column).
    ShortLine {
        line: usize,
        len: usize,
    },
    /// A numeric column could not be parsed (or is not finite).
    BadField {
        line: usize,
        field: &'static str,
    },
}

impl fmt::Display for PdbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PdbError::Io(e) => write!(f, "I/O error: {e}"),
            PdbError::ShortLine { line, len } => {
                write!(f, "line {line}: record too short ({len} < 54 chars)")
            }
            PdbError::BadField { line, field } => {
                write!(f, "line {line}: malformed {field} column")
            }
        }
    }
}

impl std::error::Error for PdbError {}

impl From<std::io::Error> for PdbError {
    fn from(e: std::io::Error) -> Self {
        PdbError::Io(e)
    }
}

/// Parses with default options (see `PdbOptions`).
pub fn parse_pdb(text: &str) -> Result<Vec<Atom>, PdbError> {
    parse_pdb_with(text, PdbOptions::default())
}

/// Parses the first MODEL only. Atoms keep file order, so atom `i` of the
/// result is point `i` of `positions`, matching the `SpatialIndex` contract.
pub fn parse_pdb_with(text: &str, opts: PdbOptions) -> Result<Vec<Atom>, PdbError> {
    let mut atoms = Vec::new();
    // `lines()` also strips a trailing '\r', so CRLF files parse unchanged.
    for (i, line) in text.lines().enumerate() {
        let line_no = i + 1;
        let is_het = if line.starts_with("ATOM") {
            false
        } else if line.starts_with("HETATM") {
            true
        } else if line.starts_with("ENDMDL") {
            break; // end of the first model: later models are ignored
        } else {
            continue;
        };
        let atom = parse_atom_line(line, line_no)?;
        if let Some(atom) = atom
            && keep(&atom, is_het, opts)
        {
            atoms.push(atom);
        }
    }
    Ok(atoms)
}

pub fn load_pdb(path: impl AsRef<Path>) -> Result<Vec<Atom>, PdbError> {
    load_pdb_with(path, PdbOptions::default())
}

pub fn load_pdb_with(path: impl AsRef<Path>, opts: PdbOptions) -> Result<Vec<Atom>, PdbError> {
    let text = std::fs::read_to_string(path)?;
    parse_pdb_with(&text, opts)
}

/// Positions only, in atom order, ready for `SpatialIndex::build`.
pub fn positions(atoms: &[Atom]) -> Vec<Point3> {
    atoms.iter().map(|a| a.pos).collect()
}

fn keep(atom: &Atom, is_het: bool, opts: PdbOptions) -> bool {
    if is_het && !opts.include_hetatm {
        return false;
    }
    atom.res_name != "HOH" || opts.include_water
}

/// Returns `Ok(None)` for an alternate location other than ' ' or 'A'.
fn parse_atom_line(line: &str, line_no: usize) -> Result<Option<Atom>, PdbError> {
    if line.len() < 54 {
        return Err(PdbError::ShortLine {
            line: line_no,
            len: line.len(),
        });
    }
    // 1-based inclusive columns -> `get` on bytes-range; None if not on a char
    // boundary (non-ASCII garbage), which is reported as a malformed field.
    let col = |from: usize, to: usize, field: &'static str| {
        line.get(from - 1..to.min(line.len()))
            .ok_or(PdbError::BadField {
                line: line_no,
                field,
            })
    };
    let num = |from, to, field: &'static str| -> Result<f32, PdbError> {
        col(from, to, field)?
            .trim()
            .parse::<f32>()
            .ok()
            .filter(|v| v.is_finite())
            .ok_or(PdbError::BadField {
                line: line_no,
                field,
            })
    };

    let x = num(31, 38, "x")?;
    let y = num(39, 46, "y")?;
    let z = num(47, 54, "z")?;
    let res_seq = col(23, 26, "resSeq")?
        .trim()
        .parse::<i32>()
        .map_err(|_| PdbError::BadField {
            line: line_no,
            field: "resSeq",
        })?;

    let alt = col(17, 17, "altLoc")?;
    if alt != " " && alt != "A" {
        return Ok(None);
    }
    let chain = col(22, 22, "chainID")?.chars().next().unwrap_or(' ');
    // Element is optional in practice; short lines simply have none.
    let element = if line.len() >= 77 {
        col(77, 78, "element")?.trim().to_string()
    } else {
        String::new()
    };

    Ok(Some(Atom {
        name: col(13, 16, "name")?.trim().to_string(),
        res_name: col(18, 20, "resName")?.trim().to_string(),
        chain,
        res_seq,
        element,
        pos: Point3::new(x, y, z),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a fixed-column record. altLoc goes in column 17.
    fn rec(kind: &str, name: &str, alt: char, res: &str, seq: i32, xyz: (f32, f32, f32)) -> String {
        format!(
            "{kind:<6}{:>5} {name:<4}{alt}{res:>3} A{seq:>4}    {:>8.3}{:>8.3}{:>8.3}  1.00  0.00          {:>2}",
            1, xyz.0, xyz.1, xyz.2, "C"
        )
    }

    #[test]
    fn normal_record_fields() {
        let text = rec("ATOM", " CA ", ' ', "GLY", 7, (1.5, -2.25, 30.125));
        let atoms = parse_pdb(&text).unwrap();
        assert_eq!(atoms.len(), 1);
        let a = &atoms[0];
        assert_eq!(a.name, "CA");
        assert_eq!(a.res_name, "GLY");
        assert_eq!(a.chain, 'A');
        assert_eq!(a.res_seq, 7);
        assert_eq!(a.element, "C");
        assert_eq!(a.pos, Point3::new(1.5, -2.25, 30.125));
    }

    #[test]
    fn ignores_other_records() {
        let text = format!(
            "HEADER    TEST\nREMARK 1\n{}\nTER\nEND\n",
            rec("ATOM", " N  ", ' ', "ALA", 1, (0.0, 0.0, 0.0))
        );
        assert_eq!(parse_pdb(&text).unwrap().len(), 1);
    }

    #[test]
    fn alt_loc_keeps_blank_and_a_only() {
        let text = [
            rec("ATOM", " CA ", ' ', "ALA", 1, (0.0, 0.0, 0.0)),
            rec("ATOM", " CB ", 'A', "ALA", 1, (1.0, 0.0, 0.0)),
            rec("ATOM", " CB ", 'B', "ALA", 1, (2.0, 0.0, 0.0)),
        ]
        .join("\n");
        let atoms = parse_pdb(&text).unwrap();
        let xs: Vec<f32> = atoms.iter().map(|a| a.pos.x).collect();
        assert_eq!(xs, vec![0.0, 1.0]);
    }

    #[test]
    fn multi_model_keeps_first_only() {
        let text = [
            "MODEL        1".to_string(),
            rec("ATOM", " CA ", ' ', "ALA", 1, (1.0, 1.0, 1.0)),
            "ENDMDL".to_string(),
            "MODEL        2".to_string(),
            rec("ATOM", " CA ", ' ', "ALA", 1, (9.0, 9.0, 9.0)),
            "ENDMDL".to_string(),
        ]
        .join("\n");
        let atoms = parse_pdb(&text).unwrap();
        assert_eq!(atoms.len(), 1);
        assert_eq!(atoms[0].pos.x, 1.0);
    }

    #[test]
    fn hetatm_and_water_options() {
        let text = [
            rec("ATOM", " CA ", ' ', "ALA", 1, (0.0, 0.0, 0.0)),
            rec("HETATM", " C1 ", ' ', "LIG", 2, (1.0, 0.0, 0.0)),
            rec("HETATM", " O  ", ' ', "HOH", 3, (2.0, 0.0, 0.0)),
        ]
        .join("\n");
        assert_eq!(parse_pdb(&text).unwrap().len(), 2); // water skipped
        let no_het = PdbOptions {
            include_hetatm: false,
            include_water: false,
        };
        assert_eq!(parse_pdb_with(&text, no_het).unwrap().len(), 1);
        assert_eq!(parse_pdb_with(&text, PdbOptions::all()).unwrap().len(), 3);
    }

    #[test]
    fn positions_helper_keeps_order() {
        let text = [
            rec("ATOM", " CA ", ' ', "ALA", 1, (1.0, 2.0, 3.0)),
            rec("ATOM", " CB ", ' ', "ALA", 1, (4.0, 5.0, 6.0)),
        ]
        .join("\n");
        let pts = positions(&parse_pdb(&text).unwrap());
        assert_eq!(
            pts,
            vec![Point3::new(1.0, 2.0, 3.0), Point3::new(4.0, 5.0, 6.0)]
        );
    }

    #[test]
    fn malformed_coordinate_reports_line_number() {
        let mut bad = rec("ATOM", " CA ", ' ', "ALA", 1, (0.0, 0.0, 0.0));
        bad.replace_range(30..38, "  12.x45");
        let text = format!("HEADER\n{bad}\n");
        match parse_pdb(&text) {
            Err(PdbError::BadField {
                line: 2,
                field: "x",
            }) => {}
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn short_line_is_error_with_line_number() {
        let text = format!(
            "{}\nATOM      2  CA  ALA A   1       1.0\n",
            rec("ATOM", " CA ", ' ', "ALA", 1, (0.0, 0.0, 0.0))
        );
        match parse_pdb(&text) {
            Err(PdbError::ShortLine { line: 2, .. }) => {}
            other => panic!("unexpected: {other:?}"),
        }
    }

    #[test]
    fn non_ascii_garbage_does_not_panic() {
        let mut line = rec("ATOM", " CA ", ' ', "ALA", 1, (0.0, 0.0, 0.0));
        line.replace_range(30..32, "é");
        assert!(parse_pdb(&line).is_err());
    }

    #[test]
    fn crlf_line_endings() {
        let text = format!(
            "{}\r\n{}\r\n",
            rec("ATOM", " CA ", ' ', "ALA", 1, (1.0, 2.0, 3.0)),
            rec("ATOM", " CB ", ' ', "ALA", 1, (4.0, 5.0, 6.0))
        );
        let atoms = parse_pdb(&text).unwrap();
        assert_eq!(atoms.len(), 2);
        assert_eq!(atoms[1].element, "C");
    }

    #[test]
    fn missing_element_column_is_ok() {
        let line = &rec("ATOM", " CA ", ' ', "ALA", 1, (1.0, 2.0, 3.0))[..54];
        let atoms = parse_pdb(line).unwrap();
        assert_eq!(atoms[0].element, "");
    }
}
