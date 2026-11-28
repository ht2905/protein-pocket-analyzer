#!/usr/bin/env bash
# Uses curl directly against files.rcsb.org (NCBI `datasets` covers genomes/genes,
# not 3D macromolecular coordinates from RCSB PDB).
#
# Usage:
#   ./download_pdb_ladder.sh
#   INCLUDE_EXTREME=1 ./download_pdb_ladder.sh   # also fetch 3J3Q (2.4M atoms)

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/../data/raw"
RCSB_BASE_URL="https://files.rcsb.org/download"

# Legacy .pdb structures (< 99,999 atoms) + .cif.gz for large complexes (> 99,999 atoms)
CORE_FILES=(
    "1HSG.pdb"
    "4HHB.pdb"
    "1C1G.pdb"
    "1AON.pdb"
    "4V5D.cif.gz"
)

EXTREME_FILES=(
    "3J3Q.cif.gz"
)

command -v curl >/dev/null 2>&1 || {
    echo "Error: curl is required but not found on PATH." >&2
    exit 1
}

mkdir -p "${OUT_DIR}"

download_file() {
    local filename="$1"
    local dest="${OUT_DIR}/${filename}"
    local url="${RCSB_BASE_URL}/${filename}"

    if [[ -s "${dest}" ]]; then
        echo "[skip] ${filename} already exists"
        return 0
    fi

    echo "[fetch] ${url}"
    # Write to a temp file first so interrupted downloads never leave corrupt files
    curl -fsSL --retry 3 --retry-delay 2 "${url}" -o "${dest}.part"
    mv "${dest}.part" "${dest}"
}

for filename in "${CORE_FILES[@]}"; do
    download_file "${filename}"
done

if [[ "${INCLUDE_EXTREME:-0}" == "1" ]]; then
    for filename in "${EXTREME_FILES[@]}"; do
        download_file "${filename}"
    done
fi

echo
echo "Downloaded structures in ${OUT_DIR}:"
ls -lh "${OUT_DIR}"
