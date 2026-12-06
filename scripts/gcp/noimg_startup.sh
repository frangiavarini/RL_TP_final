#!/bin/bash
# Startup script: A0–A3 × semillas 0–2 en MiniWorld SIN imagen (configs/miniworld_noimg.yaml).
# El código se baja del bucket (code.tar.gz), así no hace falta pushear a GitHub.
# Reusa el entorno ya instalado en /opt/RL_TP_final/.venv (ver bench_startup.sh).
# Progreso: gcloud compute instances get-serial-port-output migas-vm | grep NOIMG
# Resultados: gs://migas-de-pan-runs/runs_noimg/ y gs://migas-de-pan-runs/logs_noimg/
log() { echo "NOIMG| $(date +%H:%M:%S) $*" > /dev/ttyS0; }
export HOME=/root
BUCKET=gs://migas-de-pan-runs
cd /opt/RL_TP_final || { log "falta /opt/RL_TP_final"; exit 1; }
gcloud storage cp -q "$BUCKET/code/code.tar.gz" /tmp/code.tar.gz && tar xzf /tmp/code.tar.gz -C /opt/RL_TP_final
log "código: $(cat CODE_VERSION 2>/dev/null)"
source .venv/bin/activate
export PYTHONPATH=. OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
XV=(xvfb-run -a -s "-screen 0 1024x768x24")
CFG=configs/miniworld_noimg.yaml
OUT=runs_noimg
mkdir -p $OUT logs_noimg
log "tests: $(timeout 600 "${XV[@]}" python -m pytest -q tests 2>&1 | tail -1)"

sync_up() { gcloud storage rsync -r -q $OUT "$BUCKET/$OUT" > /dev/null 2>&1; gcloud storage rsync -r -q logs_noimg "$BUCKET/logs_noimg" > /dev/null 2>&1; }

JOBS=()
for s in 0 1 2; do JOBS+=("A1 $s"); done
for s in 0 1 2; do for a in A0 A2 A3; do JOBS+=("$a $s"); done; done

train() {
  local name="$1_none_s$2"
  if [ -f "$OUT/$name/model.zip" ]; then log "skip $name"; return; fi
  log "start $name"
  timeout 6h "${XV[@]}" python train.py --agent "$1" --seed "$2" --config $CFG --out $OUT \
    > "logs_noimg/train_$name.log" 2>&1
  log "end $name rc=$? $(tail -1 logs_noimg/train_$name.log)"
  sync_up
}

for j in "${JOBS[@]}"; do
  while [ "$(jobs -rp | wc -l)" -ge 6 ]; do sleep 60; done
  train $j &
  sleep 5
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do
  sleep 300; sync_up
  for f in logs_noimg/train_*.log; do
    st=$(grep -E 'total_timesteps' "$f" | tail -1 | tr -s ' |' ' ')
    [ -n "$st" ] && ! grep -q Listo "$f" && log "$(basename $f .log) $st"
  done
done
log "entrenamiento terminado"

for d in $OUT/*/; do
  [ -f "$d/model.zip" ] || continue
  views=(normal); grep -qE "mark_mode: (fixed|learned)" "$d/run.yaml" && views+=(hidden random)
  for v in "${views[@]}"; do
    while [ "$(jobs -rp | wc -l)" -ge 16 ]; do sleep 10; done
    extra=(); [ "$v" = normal ] && extra=(--save-maps 10)
    ( timeout 2h "${XV[@]}" python evaluate.py "$d" --mark-view $v "${extra[@]}" \
        > "logs_noimg/eval_$(basename $d)_$v.log" 2>&1; log "eval $(basename $d) $v rc=$?" ) &
  done
done
wait
python scripts/summarize.py $OUT > logs_noimg/results.md 2>&1
sync_up
log "TODO_LISTO"
shutdown -h now
