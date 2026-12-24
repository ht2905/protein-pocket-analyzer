#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PML_SCRIPT="$SCRIPT_DIR/demo_pymol.pml"
PSE_PATH="$REPO_ROOT/.scratch/demo_proteins.pse"
PYMOL_ENV="${PYMOL_ENV:-sbvs}"

usage() {
    cat <<EOF
Usage: $(basename "$0") [all|build|1hsg|4hhb|1c1g|1aon|4v5d]

  all    Open pre-built .scratch/demo_proteins.pse (or run demo_pymol.pml if absent)
  build  Headlessly build .scratch/demo_proteins.pse for instant live-demo switching
  1hsg   Open 1HSG pocket scene directly
  4hhb   Open 4HHB tetramer scene directly
  1c1g   Open 1C1G coiled-coil scene directly
  1aon   Open 1AON cage scene directly
  4v5d   Open 4V5D ribosome scene directly

Override conda/mamba environment with PYMOL_ENV=<name> (default: sbvs).
EOF
}

run_pymol() {
    local -a env_args=()
    if [[ -z "${QT_QPA_PLATFORM:-}" && -n "${WAYLAND_DISPLAY:-}" ]]; then
        env_args+=(QT_QPA_PLATFORM=xcb)
    fi
    if [[ -f /usr/lib/libdrm_amdgpu.so.1 && "${LD_PRELOAD:-}" != *libdrm_amdgpu* ]]; then
        env_args+=(LD_PRELOAD="/usr/lib/libdrm_amdgpu.so.1${LD_PRELOAD:+:$LD_PRELOAD}")
    fi
    env "${env_args[@]}" mamba run -n "$PYMOL_ENV" pymol "$@"
}

TARGET="${1:-all}"
cd "$REPO_ROOT"

case "$TARGET" in
    -h|--help)
        usage
        ;;
    build)
        mkdir -p "$REPO_ROOT/.scratch"
        run_pymol -cq "$PML_SCRIPT" -d "save $PSE_PATH"
        ls -lh "$PSE_PATH"
        ;;
    all)
        if [[ -f "$PSE_PATH" ]]; then
            run_pymol "$PSE_PATH"
        else
            run_pymol "$PML_SCRIPT"
        fi
        ;;
    1hsg)
        run_pymol "$PML_SCRIPT" -d "scene 1hsg_pocket, recall"
        ;;
    4hhb)
        run_pymol "$PML_SCRIPT" -d "scene 4hhb_tetramer, recall"
        ;;
    1c1g)
        run_pymol "$PML_SCRIPT" -d "scene 1c1g_coiled_coil, recall"
        ;;
    1aon)
        run_pymol "$PML_SCRIPT" -d "scene 1aon_cage, recall"
        ;;
    4v5d)
        run_pymol "$PML_SCRIPT" -d "scene 4v5d_ribosome, recall"
        ;;
    *)
        echo "Unknown target: $TARGET" >&2
        usage >&2
        exit 2
        ;;
esac
