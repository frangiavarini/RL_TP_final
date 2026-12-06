#!/bin/bash
# Experimentos para explicar por qué las marcas ayudan en la grilla y no en MiniWorld:
#   grid_200: más pasos (hipótesis del presupuesto)   grid_ego: orientación (seguir paredes)
# A0 y A3 x semillas 0-2, 1M pasos, y evaluación normal / marcas ocultas.
set -u
cd "$(dirname "$0")/.."
PY=.venv/bin/python
export PYTHONPATH=. OMP_NUM_THREADS=2
for exp in ${EXPS:-grid_200 grid_ego}; do
  mkdir -p runs_$exp logs_$exp
  for a in A0 A3; do for s in 0 1 2; do
    while [ "$(jobs -rp | wc -l)" -ge 3 ]; do sleep 10; done
    ( [ -f runs_$exp/${a}_none_s$s/model.zip ] || $PY train.py --agent $a --seed $s --config configs/$exp.yaml --out runs_$exp > logs_$exp/train_${a}_s$s.log 2>&1
      for v in normal hidden; do
        [ $a = A0 ] && [ $v = hidden ] && continue
        $PY evaluate.py runs_$exp/${a}_none_s$s --mark-view $v > logs_$exp/eval_${a}_s${s}_$v.log 2>&1
      done; echo "listo $exp $a s$s" ) &
  done; done
done
wait
for exp in ${EXPS:-grid_200 grid_ego}; do $PY scripts/summarize.py runs_$exp > logs_$exp/results.md; done
echo TODO_LISTO
