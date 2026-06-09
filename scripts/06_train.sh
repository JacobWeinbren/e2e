#!/usr/bin/env bash
set -euo pipefail
# Cap glibc malloc arenas (long-run RSS growth in workers).
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"

# Soft memory ceiling: at memory.high the kernel throttles + reclaims
# PROACTIVELY, so memory.max (where the OOM killer lives) is never reached.
# Attempted automatically; harmless no-op if the cgroup is read-only or a
# ceiling is already set.
CG=/sys/fs/cgroup
if [ -f "$CG/memory.max" ] && [ -f "$CG/memory.high" ]; then
  MAXB=$(cat "$CG/memory.max" 2>/dev/null || echo max)
  HIGH=$(cat "$CG/memory.high" 2>/dev/null || echo max)
  if [ "$MAXB" != "max" ] && [ "$HIGH" = "max" ]; then
    TARGET=$(( MAXB - 10*1024*1024*1024 ))
    if echo "$TARGET" > "$CG/memory.high" 2>/dev/null; then
      echo "[06] cgroup memory.high set to $(( TARGET/1024/1024/1024 ))G (soft ceiling)"
    else
      echo "[06] memory.high not writable; in-process cache shedding (drop_page_cache) covers it"
    fi
  fi
fi

python train.py --config "${1:-configs/defra.yaml}"
