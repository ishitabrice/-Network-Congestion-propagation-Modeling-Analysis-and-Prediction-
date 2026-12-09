#!/usr/bin/env bash
# Copy the project from the Windows folder into the Ubuntu ns-3 tree.
# Run inside Ubuntu:  bash /mnt/c/Users/rames/OneDrive/Desktop/btp/congestion_project/sync_to_ubuntu.sh
set -euo pipefail
SRC="${PROJECT_SRC:-/mnt/c/Users/rames/OneDrive/Desktop/btp/congestion_project}"
NS3="${NS3_DIR:-$HOME/ns-3-dev}"
PROJ="$NS3/congestion_project"

mkdir -p "$PROJ/src"
# Keep the semester's first single-flow simulator as a non-buildable backup
if [ -f "$NS3/scratch/red_fluid_sim.cc" ] && [ ! -f "$NS3/scratch/red_fluid_sim_v1.cc.bak" ]; then
    cp "$NS3/scratch/red_fluid_sim.cc" "$NS3/scratch/red_fluid_sim_v1.cc.bak"
fi
tr -d '\r' < "$SRC/scratch/red_fluid_sim.cc" > "$NS3/scratch/red_fluid_sim.cc"
for f in "$SRC"/src/*.py; do [ -f "$f" ] || continue; tr -d '\r' < "$f" > "$PROJ/src/$(basename "$f")"; done
for f in run_all.sh README.md; do [ -f "$SRC/$f" ] && tr -d '\r' < "$SRC/$f" > "$PROJ/$f"; done
chmod +x "$PROJ/run_all.sh" 2>/dev/null || true
echo "synced to $PROJ"
