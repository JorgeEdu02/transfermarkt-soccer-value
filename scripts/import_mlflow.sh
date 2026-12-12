#!/usr/bin/env bash
# Restore ONLY to a fresh, empty volume. Never deletes existing MLflow data.
set -euo pipefail
cd "$(dirname "$0")/.."
archive="$(realpath "${1:-mlflow/snapshot.tar.gz}")"
(cd "$(dirname "$archive")" && sha256sum -c "$(basename "$archive").sha256")
# Explicitly compare the digest to the named archive (not just any manifest entry).
[[ $(sha256sum "$archive" | cut -d' ' -f1) == $(awk 'NR==1 {print $1}' "$archive.sha256") ]] || exit 1
cid=$(docker compose ps -a -q mlflow)
if [[ -z "$cid" ]]; then docker compose create --build mlflow; cid=$(docker compose ps -a -q mlflow); fi
[[ -n "$cid" && $(docker inspect -f '{{.State.Running}}' "$cid") == false ]] || { echo 'MLflow must be stopped. Use a fresh volume.' >&2; exit 1; }
[[ $(docker inspect -f '{{range .Mounts}}{{if eq .Destination "/mlflow"}}{{.Type}}{{end}}{{end}}' "$cid") == volume ]] || { echo 'Expected named volume at /mlflow.' >&2; exit 1; }
image=$(docker inspect -f '{{.Image}}' "$cid")
# Using the existing MLflow image avoids needing another image or root on the host.
# Stream the archive into the volume, refusing anything but normal files and dirs.
code=$(cat <<'PY'
import pathlib,tarfile,sys,sqlite3
p=pathlib.Path('/mlflow')
if any(p.iterdir()): raise SystemExit('Volume not empty; refusing to overwrite.')
with tarfile.open(fileobj=sys.stdin.buffer,mode='r|gz') as t:
    for m in t:
        q=pathlib.PurePosixPath(m.name)
        if not q.parts or q.parts[0]!='mlflow' or '..' in q.parts or not (m.isfile() or m.isdir()): raise ValueError('Unsafe snapshot member')
        t.extract(m,path='/',filter='data')
assert (p/'tracking.db').is_file() and (p/'artifacts').is_dir(), 'Unexpected snapshot layout'
with sqlite3.connect(p/'tracking.db') as con:
    assert con.execute('PRAGMA integrity_check').fetchall()==[('ok',)], 'SQLite integrity failed'
print('Restored. Start MLflow with docker compose up -d mlflow.')
PY
)
docker run --rm -i --volumes-from "$cid" --entrypoint python "$image" -c "$code" < "$archive"
