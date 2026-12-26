//! Legacy fixed-column PDB parser (ATOM / HETATM records only).
//!
//! Columns are 1-based as in the PDB format guide. Parsing is a single pass
//! over the lines: O(L) time for L lines, O(A) space for the A kept atoms.

use crate::point::Point3;
use flate2::read::GzDecoder;
use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader, Cursor};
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
    parse_pdb_reader(Cursor::new(text.as_bytes()), opts)
}

/// Streams a fixed-column PDB file from any `BufRead` without buffering the
/// entire file into one `String`. Keeps the first MODEL only.
pub fn parse_pdb_reader<R: BufRead>(
    mut reader: R,
    opts: PdbOptions,
) -> Result<Vec<Atom>, PdbError> {
    let mut atoms = Vec::new();
    let mut line = String::new();
    let mut line_no = 0usize;
    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim_end_matches(['\r', '\n']);
        let is_het = if trimmed.starts_with("ATOM") {
            false
        } else if trimmed.starts_with("HETATM") {
            true
        } else if trimmed.starts_with("ENDMDL") {
            break; // end of the first model: later models are ignored
        } else {
            continue;
        };
        if let Some(atom) = parse_atom_line(trimmed, line_no, is_het, opts)? {
            atoms.push(atom);
        }
    }
    Ok(atoms)
}

pub fn load_pdb(path: impl AsRef<Path>) -> Result<Vec<Atom>, PdbError> {
    load_pdb_with(path, PdbOptions::default())
}

pub fn load_pdb_with(path: impl AsRef<Path>, opts: PdbOptions) -> Result<Vec<Atom>, PdbError> {
    let file = File::open(path)?;
    parse_pdb_reader(BufReader::new(file), opts)
}

/// Parses an mmCIF string with default options.
pub fn parse_mmcif(text: &str) -> Result<Vec<Atom>, PdbError> {
    parse_mmcif_with(text, PdbOptions::default())
}

/// Parses an mmCIF string (first model only, keeping file order).
pub fn parse_mmcif_with(text: &str, opts: PdbOptions) -> Result<Vec<Atom>, PdbError> {
    parse_mmcif_reader(Cursor::new(text.as_bytes()), opts)
}

/// Loads either a `.pdb` or `.cif`/`.mmcif` structure (optionally `.gz` compressed)
/// using default `PdbOptions`.
pub fn load_structure(path: impl AsRef<Path>) -> Result<Vec<Atom>, PdbError> {
    load_structure_with(path, PdbOptions::default())
}

/// Loads either a `.pdb` or `.cif`/`.mmcif` structure (optionally `.gz` compressed).
pub fn load_structure_with(
    path: impl AsRef<Path>,
    opts: PdbOptions,
) -> Result<Vec<Atom>, PdbError> {
    let path = path.as_ref();
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let is_gz = name.ends_with(".gz");
    let stem = name.strip_suffix(".gz").unwrap_or(&name);
    let is_cif = stem.ends_with(".cif") || stem.ends_with(".mmcif");

    let file = File::open(path)?;
    match (is_cif, is_gz) {
        (true, true) => parse_mmcif_reader(BufReader::new(GzDecoder::new(file)), opts),
        (true, false) => parse_mmcif_reader(BufReader::new(file), opts),
        (false, true) => parse_pdb_reader(BufReader::new(GzDecoder::new(file)), opts),
        (false, false) => parse_pdb_reader(BufReader::new(file), opts),
    }
}

#[derive(Default)]
struct AtomSiteCols {
    group_pdb: Option<usize>,
    cartn_x: Option<usize>,
    cartn_y: Option<usize>,
    cartn_z: Option<usize>,
    label_alt_id: Option<usize>,
    label_comp_id: Option<usize>,
    auth_comp_id: Option<usize>,
    label_atom_id: Option<usize>,
    auth_atom_id: Option<usize>,
    label_asym_id: Option<usize>,
    auth_asym_id: Option<usize>,
    auth_seq_id: Option<usize>,
    label_seq_id: Option<usize>,
    type_symbol: Option<usize>,
    model_num: Option<usize>,
    num_cols: usize,
}

impl AtomSiteCols {
    fn register(&mut self, header: &str) {
        let idx = self.num_cols;
        self.num_cols += 1;
        match header {
            "_atom_site.group_PDB" => self.group_pdb = Some(idx),
            "_atom_site.Cartn_x" => self.cartn_x = Some(idx),
            "_atom_site.Cartn_y" => self.cartn_y = Some(idx),
            "_atom_site.Cartn_z" => self.cartn_z = Some(idx),
            "_atom_site.label_alt_id" => self.label_alt_id = Some(idx),
            "_atom_site.label_comp_id" => self.label_comp_id = Some(idx),
            "_atom_site.auth_comp_id" => self.auth_comp_id = Some(idx),
            "_atom_site.label_atom_id" => self.label_atom_id = Some(idx),
            "_atom_site.auth_atom_id" => self.auth_atom_id = Some(idx),
            "_atom_site.label_asym_id" => self.label_asym_id = Some(idx),
            "_atom_site.auth_asym_id" => self.auth_asym_id = Some(idx),
            "_atom_site.auth_seq_id" => self.auth_seq_id = Some(idx),
            "_atom_site.label_seq_id" => self.label_seq_id = Some(idx),
            "_atom_site.type_symbol" => self.type_symbol = Some(idx),
            "_atom_site.pdbx_PDB_model_num" => self.model_num = Some(idx),
            _ => {}
        }
    }
}

/// Splits an mmCIF data line into byte ranges `(start, end)`, stripping outer `'...'` or `"..."` quotes.
fn split_mmcif_tokens(line: &str, out: &mut Vec<(usize, usize)>) {
    out.clear();
    let bytes = line.as_bytes();
    let n = bytes.len();
    let mut i = 0;
    while i < n {
        while i < n && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= n {
            break;
        }
        let b = bytes[i];
        if b == b'#' {
            break;
        }
        if b == b'\'' || b == b'"' {
            let quote = b;
            i += 1;
            let start = i;
            while i < n && bytes[i] != quote {
                i += 1;
            }
            out.push((start, i));
            if i < n {
                i += 1;
            }
        } else {
            let start = i;
            while i < n && !bytes[i].is_ascii_whitespace() {
                i += 1;
            }
            out.push((start, i));
        }
    }
}

/// Streams an mmCIF `_atom_site` loop from a `BufRead` without loading the
/// entire file into memory. Keeps the first model only.
pub fn parse_mmcif_reader<R: BufRead>(
    mut reader: R,
    opts: PdbOptions,
) -> Result<Vec<Atom>, PdbError> {
    let mut atoms = Vec::new();
    let mut line = String::new();
    let mut line_no = 0usize;
    let mut in_loop = false;
    let mut in_atom_site_headers = false;
    let mut in_atom_site_rows = false;
    let mut cols = AtomSiteCols::default();
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(24);
    let mut first_model: Option<String> = None;

    loop {
        line.clear();
        if reader.read_line(&mut line)? == 0 {
            break;
        }
        line_no += 1;
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            if in_atom_site_rows && trimmed.starts_with('#') {
                break;
            }
            continue;
        }

        if !in_atom_site_rows {
            if trimmed == "loop_" {
                in_loop = true;
                in_atom_site_headers = false;
                cols = AtomSiteCols::default();
                continue;
            }
            if in_loop && trimmed.starts_with("_atom_site.") {
                in_atom_site_headers = true;
                let header = trimmed.split_whitespace().next().unwrap_or(trimmed);
                cols.register(header);
                continue;
            }
            if in_atom_site_headers {
                if trimmed.starts_with('_') {
                    // Different loop category before data started.
                    in_atom_site_headers = false;
                    in_loop = false;
                    continue;
                }
                in_atom_site_headers = false;
                in_atom_site_rows = true;
            } else {
                if trimmed.starts_with('_') {
                    in_loop = false;
                }
                continue;
            }
        }

        // End of the _atom_site loop block.
        if trimmed == "loop_"
            || trimmed.starts_with('_')
            || trimmed.starts_with("data_")
            || trimmed.starts_with("save_")
            || trimmed == "stop_"
        {
            break;
        }

        split_mmcif_tokens(trimmed, &mut spans);
        if spans.len() < cols.num_cols {
            continue;
        }
        let tok = |i: usize| -> &str {
            let (s, e) = spans[i];
            &trimmed[s..e]
        };

        let group = cols.group_pdb.map(tok).unwrap_or("");
        let is_het = match group {
            "ATOM" => false,
            "HETATM" => true,
            _ => continue,
        };

        if let Some(m_idx) = cols.model_num {
            let model = tok(m_idx);
            if model != "." && model != "?" {
                match &first_model {
                    Some(fm) if fm != model => break,
                    None => first_model = Some(model.to_string()),
                    _ => {}
                }
            }
        }

        if let Some(alt_idx) = cols.label_alt_id {
            let alt = tok(alt_idx);
            if alt != "." && alt != "?" && alt != "A" {
                continue;
            }
        }

        let parse_coord = |idx: Option<usize>, field: &'static str| -> Result<f32, PdbError> {
            let raw = idx
                .filter(|&i| i < spans.len())
                .map(tok)
                .ok_or(PdbError::BadField {
                    line: line_no,
                    field,
                })?;
            raw.parse::<f32>()
                .ok()
                .filter(|v| v.is_finite())
                .ok_or(PdbError::BadField {
                    line: line_no,
                    field,
                })
        };

        let x = parse_coord(cols.cartn_x, "Cartn_x")?;
        let y = parse_coord(cols.cartn_y, "Cartn_y")?;
        let z = parse_coord(cols.cartn_z, "Cartn_z")?;

        let seq_str = cols
            .auth_seq_id
            .or(cols.label_seq_id)
            .map(tok)
            .unwrap_or(".");
        let res_seq = if seq_str == "." || seq_str == "?" {
            0
        } else {
            seq_str.parse::<i32>().map_err(|_| PdbError::BadField {
                line: line_no,
                field: "auth_seq_id",
            })?
        };

        let pick_str = |primary: Option<usize>, fallback: Option<usize>| -> &str {
            for idx in [primary, fallback].into_iter().flatten() {
                let s = tok(idx);
                if s != "." && s != "?" {
                    return s;
                }
            }
            ""
        };

        let res_name_str = pick_str(cols.auth_comp_id, cols.label_comp_id);
        if !keep_res(res_name_str, is_het, opts) {
            continue;
        }

        let name = pick_str(cols.auth_atom_id, cols.label_atom_id).to_string();
        let res_name = res_name_str.to_string();
        let chain = pick_str(cols.auth_asym_id, cols.label_asym_id)
            .chars()
            .next()
            .unwrap_or(' ');
        let element = pick_str(cols.type_symbol, None).to_string();

        atoms.push(Atom {
            name,
            res_name,
            chain,
            res_seq,
            element,
            pos: Point3::new(x, y, z),
        });
    }

    Ok(atoms)
}

/// Positions only, in atom order, ready for `SpatialIndex::build`.
pub fn positions(atoms: &[Atom]) -> Vec<Point3> {
    atoms.iter().map(|a| a.pos).collect()
}

#[inline]
fn keep_res(res_name: &str, is_het: bool, opts: PdbOptions) -> bool {
    if is_het && !opts.include_hetatm {
        return false;
    }
    res_name != "HOH" || opts.include_water
}

/// Returns `Ok(None)` for filtered records or an alternate location other than ' ' or 'A'.
/// Validates required numeric fields first so malformed records are never silently skipped.
fn parse_atom_line(
    line: &str,
    line_no: usize,
    is_het: bool,
    opts: PdbOptions,
) -> Result<Option<Atom>, PdbError> {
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
    let res_name_str = col(18, 20, "resName")?.trim();
    if !keep_res(res_name_str, is_het, opts) {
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
        res_name: res_name_str.to_string(),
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

    #[test]
    fn mmcif_parses_quoted_names_alt_loc_water_and_first_model() {
        let cif = "\
data_TEST
loop_
_atom_site.group_PDB
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM   O  \"O5'\" . U   A -65.530 47.930 -57.034 5 AA 1
ATOM   C  CA    A ALA A  1.000  2.000   3.000  6 AA 1
ATOM   C  CA    B ALA A  9.000  9.000   9.000  6 AA 1
HETATM C  LIG   . LIG B 10.000 11.000 12.000 100 B 1
HETATM O  O     . HOH C 20.000 21.000 22.000 200 C 1
ATOM   C  CA    . GLY A  0.000  0.000   0.000  1 AA 2
#
";
        let atoms = parse_mmcif(cif).unwrap();
        assert_eq!(atoms.len(), 3);
        assert_eq!(atoms[0].name, "O5'");
        assert_eq!(atoms[0].res_name, "U");
        assert_eq!(atoms[0].res_seq, 5);
        assert_eq!(atoms[0].chain, 'A');
        assert_eq!(atoms[0].element, "O");
        assert_eq!(atoms[1].pos, Point3::new(1.0, 2.0, 3.0));
        assert_eq!(atoms[2].res_name, "LIG");

        let all = parse_mmcif_with(cif, PdbOptions::all()).unwrap();
        assert_eq!(all.len(), 4);
    }

    #[test]
    fn mmcif_malformed_coord_returns_bad_field() {
        let cif = "\
loop_
_atom_site.group_PDB
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
ATOM NaN 2.0 3.0
";
        assert!(matches!(
            parse_mmcif(cif),
            Err(PdbError::BadField {
                field: "Cartn_x",
                ..
            })
        ));
    }
}
