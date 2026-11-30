#!/bin/bash
# Startup script de benchmark: instala el entorno, mide throughput y apaga la VM.
# Todo el progreso va directo a la consola serie (sin buffer):
#   gcloud compute instances get-serial-port-output migas-vm | grep BENCH
log() { echo "BENCH| $(date +%H:%M:%S) $*" > /dev/ttyS0; }
export HOME=/root
log "inicio; setup_ok=$( [ -f /opt/.setup_ok ] && echo si || echo no )"
cd /opt
if [ ! -f /opt/.setup_ok ]; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq xvfb libgl1 libglu1-mesa libgl1-mesa-dri git curl > /dev/null
  log "apt rc=$?"
  curl -LsSf https://astral.sh/uv/install.sh | sh > /dev/null
  [ -d RL_TP_final ] || git clone -q https://github.com/frangiavarini/RL_TP_final.git
  cd RL_TP_final
  /root/.local/bin/uv venv -q --python 3.11 .venv
  /root/.local/bin/uv pip install -q --python .venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
  /root/.local/bin/uv pip install -q --python .venv/bin/python -r requirements.txt
  log "pip rc=$?"
  touch /opt/.setup_ok
fi
cd /opt/RL_TP_final
git pull -q
source .venv/bin/activate
export PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
XV=(xvfb-run -a -s "-screen 0 1024x768x24")
log "pytest..."
log "pytest: $(timeout 600 "${XV[@]}" pytest -q -x tests 2>&1 | tail -1)"
log "nproc=$(nproc)"
for a in A0 A1 A2 A3; do
  timeout 2400 "${XV[@]}" python train.py --agent $a --seed 99 --out /opt/bench \
    --set total_timesteps=100000 --set n_envs=8 > /opt/bench_$a.log 2>&1 &
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do
  sleep 60
  for a in A0 A1 A2 A3; do
    log "$a $(grep -E 'total_timesteps|fps' /opt/bench_$a.log | tail -2 | tr -s ' |' ' ' | tr '\n' ' ') $(grep -m1 -E 'Error|Traceback' /opt/bench_$a.log)"
  done
done
for a in A0 A1 A2 A3; do log "RESULT $a $(tail -1 /opt/bench_$a.log)"; done
log "BENCH_DONE"
shutdown -h now
