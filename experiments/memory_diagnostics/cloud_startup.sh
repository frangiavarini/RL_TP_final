#!/usr/bin/env bash
# VM CPU dedicada. El host debe fijar además --max-run-duration=7200s.
set -Eeuo pipefail
exec > >(tee -a /var/log/rl-diagnostics.log /dev/ttyS0) 2>&1
META=http://metadata.google.internal/computeMetadata/v1/instance/attributes
work=/opt/rl-memory
bucket=''
mkdir -p "$work"
finish() {
    rc=$?
    trap - EXIT
    echo "DIAG| finishing rc=$rc"
    if [[ "$bucket" =~ ^gs://[a-z0-9][a-z0-9.-]+$ ]]; then
      if [ -d "$work/runs/memory_diagnostics/pilot" ]; then
        timeout 180 gcloud storage rsync -r "$work/runs/memory_diagnostics/pilot" "$bucket/pilot" || true
      fi
      if [ -f "$work/tests-cloud.log" ]; then
        timeout 60 gcloud storage cp "$work/tests-cloud.log" "$bucket/tests-cloud.log" || true
      fi
      timeout 60 gcloud storage cp /var/log/rl-diagnostics.log "$bucket/cloud-startup.log" || true
    fi
    shutdown -h now
    exit "$rc"
}
trap finish EXIT
bucket=$(curl -fsS -H 'Metadata-Flavor: Google' "$META/artifact-bucket")
if [[ ! "$bucket" =~ ^gs://[a-z0-9][a-z0-9.-]+$ ]]; then
    echo 'DIAG| invalid artifact-bucket metadata; check shell quoting'
    exit 2
fi
RL_SOURCE_COMMIT=$(curl -fsS -H 'Metadata-Flavor: Google' "$META/source-commit")
export RL_SOURCE_COMMIT
echo 'DIAG| setup'
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv xvfb xauth libgl1 libglu1-mesa libgl1-mesa-dri
gcloud storage cp "$bucket/source.tar.gz" "$work/source.tar.gz"
tar -xzf "$work/source.tar.gz" -C "$work"
cd "$work"
python3 -m venv .venv
source .venv/bin/activate
pip install --quiet --upgrade pip
# El índice de PyTorch no publica todas las dependencias de compilación de sus
# dependencias transitivas. Resolverlas en PyPI y fijar explícitamente torch CPU.
pip install --quiet 'torch==2.9.1+cpu' --extra-index-url https://download.pytorch.org/whl/cpu
pip install --quiet -r requirements.txt
export PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
echo 'DIAG| tests'
xvfb-run -a python -m pytest -q tests > tests-cloud.log 2>&1
gcloud storage cp tests-cloud.log "$bucket/tests-cloud.log"
echo 'DIAG| pilot start: 15 runs x 100k steps, two workers'
# El timeout deja margen para subir resultados antes del límite de la VM.
timeout --signal=TERM --kill-after=30 5700 xvfb-run -a python -m experiments.memory_diagnostics.suite pilot \
    --out runs/memory_diagnostics/pilot --workers 2 --execute &
job=$!
while kill -0 "$job" 2>/dev/null; do
    sleep 45
    timeout 60 gcloud storage rsync -r runs/memory_diagnostics/pilot "$bucket/pilot" >/dev/null 2>&1 || true
    echo "DIAG| progress $(find runs/memory_diagnostics/pilot/jobs -name '*.done.json' 2>/dev/null | wc -l) commands"
done
wait "$job"
echo 'DIAG| PILOT COMPLETE'
