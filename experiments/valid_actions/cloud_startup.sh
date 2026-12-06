#!/usr/bin/env bash
# Lote único. Requiere maxRunDuration=7200s y STOP en la VM.
set -Eeuo pipefail
exec > >(tee -a /var/log/rl-valid.log /dev/ttyS0) 2>&1
META=http://metadata.google.internal/computeMetadata/v1/instance/attributes
work=/opt/rl-valid-20261205
bucket=''
mkdir -p "$work"
sync_results() {
    if [ -d "$work/runs" ]; then
        timeout 60 /opt/rl-memory/.venv/bin/python -m experiments.matched_memory.snapshot "$work/runs" "$work/upload"
        timeout 180 gcloud storage rsync -r "$work/upload" "$bucket/valid-20261205/runs"
    fi
    for file in tests.log environment.txt exit.json; do
        if [ -f "$work/$file" ]; then timeout 30 gcloud storage cp "$work/$file" "$bucket/valid-20261205/$file"; fi
    done
    cp /var/log/rl-valid.log "$work/log-snapshot.txt"
    timeout 30 gcloud storage cp "$work/log-snapshot.txt" "$bucket/valid-20261205/startup.log"
}
finish() {
    rc=$?
    trap - EXIT
    set +e
    echo "VALID| exit=$rc; syncing and shutting down"
    printf '{"exit_code":%s,"utc":"%s"}\n' "$rc" "$(date -u +%FT%TZ)" > "$work/exit.json"
    if [[ "$bucket" =~ ^gs://[a-z0-9][a-z0-9.-]+$ ]]; then
        sync_results
    fi
    shutdown -h now
    exit "$rc"
}
trap finish EXIT
bucket=$(curl -fsS -H 'Metadata-Flavor: Google' "$META/artifact-bucket")
[[ "$bucket" =~ ^gs://[a-z0-9][a-z0-9.-]+$ ]] || exit 2
export RL_SOURCE_COMMIT
RL_SOURCE_COMMIT=$(curl -fsS -H 'Metadata-Flavor: Google' "$META/source-commit")
gcloud storage cp "$bucket/valid-source-20261205.tar.gz" "$work/source.tar.gz"
tar -xzf "$work/source.tar.gz" -C "$work"
cd "$work"
source /opt/rl-memory/.venv/bin/activate
export PYTHONPATH=. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
python -m pip freeze > environment.txt
echo 'VALID| full tests with real OpenGL and render-equivalence controls'
timeout 300 xvfb-run -a python -m pytest -q tests > tests.log 2>&1
gcloud storage cp tests.log "$bucket/valid-20261205/tests.log"
echo 'VALID| bounded suite: smoke, uniform/legal random, all/legal actions'
# 90 minutos de suite, margen para tests y respaldo antes del límite externo de 2h.
timeout --signal=TERM --kill-after=30 5400 xvfb-run -a python -m experiments.valid_actions.suite \
    --out runs/batch --workers 4 &
job=$!
while kill -0 "$job" 2>/dev/null; do
    sleep 90
    sync_results || echo 'VALID| sync failed, retry on next cycle'
    echo "VALID| completed jobs: $(find runs/batch/models -name result.json 2>/dev/null | wc -l)"
done
wait "$job"
echo 'VALID| COMPLETE'
