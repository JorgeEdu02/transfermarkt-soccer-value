#!/usr/bin/env bash
# Consistent SQLite + artifact snapshot. Stops only the MLflow service.
set -euo pipefail
cd "$(dirname "$0")/.."
archive="$(realpath -m "${1:-mlflow/snapshot.tar.gz}")"
mkdir -p "$(dirname "$archive")"
[[ ! -e "$archive" && ! -e "$archive.sha256" ]] || { echo 'Snapshot exists; choose another path.' >&2; exit 1; }
cid=$(docker compose ps -q mlflow)
[[ -n "$cid" && $(docker inspect -f '{{.State.Running}}' "$cid") == true ]] || { echo 'MLflow must be running.' >&2; exit 1; }
# Ensure the persistent mount has the expected location.
[[ $(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/mlflow"}}{{.Type}}{{end}}{{end}}' "$cid") == volume ]] || { echo 'Expected named volume at /mlflow.' >&2; exit 1; }
tmp=$(mktemp -d "$(dirname "$archive")/.snapshot.XXXXXX")
restart=0
cleanup() { if (( restart )); then docker compose start mlflow >&2 || true; fi; rm -rf -- "$tmp"; }
trap cleanup EXIT
restart=1
docker compose stop mlflow
mkdir "$tmp/mlflow"
docker cp "$cid:/mlflow/." "$tmp/mlflow/"
python3 - "$tmp/mlflow" <<'PY'
import sqlite3,sys,pathlib
p=pathlib.Path(sys.argv[1]); assert (p/'tracking.db').is_file() and (p/'artifacts').is_dir(), 'Unexpected snapshot layout'
with sqlite3.connect(p/'tracking.db') as con:
    assert con.execute('PRAGMA integrity_check').fetchall()==[('ok',)], 'SQLite integrity failed'
PY
# Restart promptly after copying; compression does not need downtime.
docker compose start mlflow
restart=0
tar -czf "$tmp/snapshot.tar.gz" -C "$tmp" mlflow
mv -- "$tmp/snapshot.tar.gz" "$archive"
(cd "$(dirname "$archive")" && sha256sum "$(basename "$archive")" > "$(basename "$archive").sha256")
ls -lh "$archive" "$archive.sha256"
