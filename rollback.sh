#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ "${1:-}" == "--local" ]] || { echo "Use --local solo en el registro aislado"; exit 1; }
docker compose \
  exec -T api python -c "$(cat scripts/rollback_local.py)" --local < examples/jugador.json
