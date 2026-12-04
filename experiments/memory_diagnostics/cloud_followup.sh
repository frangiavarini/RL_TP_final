#!/usr/bin/env bash
# Segundo bloque acotado: control de lectura y diagnóstico largo del bit.
# Requiere el disco de la VM del piloto y el mismo límite externo de dos horas.
set -Eeuo pipefail
exec > >(tee -a /var/log/rl-followup.log /dev/ttyS0) 2>&1
META=http://metadata.google.internal/computeMetadata/v1/instance/attributes
bucket=''
work=/opt/rl-followup
pilot=/opt/rl-memory/runs/memory_diagnostics/pilot
mkdir -p "$work"
finish() {
    rc=$?
    trap - EXIT
    echo "FOLLOWUP| finishing rc=$rc"
    if [[ "$bucket" =~ ^gs://[a-z0-9][a-z0-9.-]+$ ]]; then
        if [ -d "$work/runs" ]; then
            timeout 180 gcloud storage rsync -r "$work/runs" "$bucket/followup" || true
        fi
        for log in tests-followup.log environment.txt; do
            if [ -f "$work/$log" ]; then timeout 30 gcloud storage cp "$work/$log" "$bucket/$log" || true; fi
        done
        timeout 60 gcloud storage cp /var/log/rl-followup.log "$bucket/cloud-followup.log" || true
    fi
    shutdown -h now
    exit "$rc"
}
trap finish EXIT
bucket=$(curl -fsS -H 'Metadata-Flavor: Google' "$META/artifact-bucket")
[[ "$bucket" =~ ^gs://[a-z0-9][a-z0-9.-]+$ ]] || exit 2
RL_SOURCE_COMMIT=$(curl -fsS -H 'Metadata-Flavor: Google' "$META/source-commit")
export RL_SOURCE_COMMIT
gcloud storage cp "$bucket/followup-source.tar.gz" "$work/source.tar.gz"
tar -xzf "$work/source.tar.gz" -C "$work"
cd "$work"
# Mismas dependencias y hardware que el piloto, sin reinstalar paquetes.
source /opt/rl-memory/.venv/bin/activate
export PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
python -m pip freeze > environment.txt
echo 'FOLLOWUP| tests'
xvfb-run -a python -m pytest -q tests > tests-followup.log 2>&1
gcloud storage cp tests-followup.log "$bucket/tests-followup.log"
echo 'FOLLOWUP| A2 current-only controls'
for run in "$pilot"/models/*_A2_*; do
    name=$(basename "$run")
    for size in 3 4; do
        timeout 180 xvfb-run -a python -m experiments.memory_diagnostics.evaluate "$run" \
            --out "runs/readout_controls/$name/size${size}_current_only" --size "$size" \
            --episodes 50 --env-seed 2000000 --action-seed 6000000 --intervention current_only --maps 1
    done
done
gcloud storage rsync -r runs/readout_controls "$bucket/followup/readout_controls"
echo 'FOLLOWUP| 2 matched runs x 2M requested steps; same seed'
timeout --signal=TERM --kill-after=30 5400 xvfb-run -a python -m experiments.memory_diagnostics.suite bit_entropy \
    --out runs/bit_entropy --workers 2 --execute &
job=$!
while kill -0 "$job" 2>/dev/null; do
    sleep 45
    timeout 60 gcloud storage rsync -r runs/bit_entropy "$bucket/followup/bit_entropy" >/dev/null 2>&1 || true
    echo "FOLLOWUP| progress $(find runs/bit_entropy/jobs -name '*.done.json' 2>/dev/null | wc -l) commands"
done
wait "$job"
echo 'FOLLOWUP| COMPLETE'
