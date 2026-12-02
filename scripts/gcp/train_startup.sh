#!/bin/bash
# Startup script de entrenamiento (issues #7 #8 #9). Idempotente: si la VM se reinicia,
# saltea las corridas que ya tienen model.zip y retoma el resto desde cero.
# Progreso: gcloud compute instances get-serial-port-output migas-vm | grep TRAIN
# Resultados: gs://migas-de-pan-runs/runs/
log() { echo "TRAIN| $(date +%H:%M:%S) $*" > /dev/ttyS0; }
export HOME=/root
BUCKET=gs://migas-de-pan-runs
cd /opt/RL_TP_final || { log "falta /opt/RL_TP_final"; exit 1; }
git pull -q
source .venv/bin/activate
export PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
XV=(xvfb-run -a -s "-screen 0 1024x768x24")
COMMON=(--set total_timesteps=2000000 --set n_envs=8)
mkdir -p runs logs
log "inicio commit=$(git rev-parse --short HEAD)"

sync_up() { gcloud storage rsync -r -q runs "$BUCKET/runs" > /dev/null 2>&1; gcloud storage rsync -r -q logs "$BUCKET/logs" > /dev/null 2>&1; }

# Cola: lo más largo primero (A1 es ~3x más lento).
JOBS=()
for s in 0 1 2; do JOBS+=("A1 $s goal"); done
for s in 0 1 2; do for a in A3 A2 A0; do JOBS+=("$a $s goal"); done; JOBS+=("A3 $s none"); done

train() {  # agente semilla shaping
  local name="$1_$3_s$2"
  if [ -f "runs/$name/model.zip" ]; then log "skip $name (ya está)"; return; fi
  log "start $name"
  timeout 6h "${XV[@]}" python train.py --agent "$1" --seed "$2" "${COMMON[@]}" --set env.shaping="$3" \
    > "logs/train_$name.log" 2>&1
  log "end $name rc=$? $(tail -1 logs/train_$name.log)"
  sync_up
}

for j in "${JOBS[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge 4 ]; do
    sleep 300
    sync_up
    for f in logs/train_*.log; do
      st=$(grep -E 'total_timesteps' "$f" | tail -1 | tr -s ' |' ' ')
      [ -n "$st" ] && ! grep -q Listo "$f" && log "$(basename $f .log) $st"
    done
  done
  train $j &
  sleep 5
done
wait
log "entrenamiento terminado"

# Evaluación: normal (+ mapas) para todos; test causal (hidden/random) para A2/A3.
EV=()
for d in runs/*/; do
  [ -f "$d/model.zip" ] || continue
  EV+=("$d normal")
  if grep -qE "mark_mode: (fixed|learned)" "$d/run.yaml"; then EV+=("$d hidden" "$d random"); fi
done
for e in "${EV[@]}"; do
  set -- $e
  while [ "$(jobs -rp | wc -l)" -ge 12 ]; do sleep 20; done
  extra=(); [ "$2" = normal ] && extra=(--save-maps 10)
  ( timeout 2h "${XV[@]}" python evaluate.py "$1" --mark-view "$2" "${extra[@]}" \
      > "logs/eval_$(basename $1)_$2.log" 2>&1; log "eval $(basename $1) $2 rc=$?" ) &
done
wait
python scripts/summarize.py runs > results.md 2>&1
cp results.md logs/
sync_up
log "TODO_LISTO"
shutdown -h now
