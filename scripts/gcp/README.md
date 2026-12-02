# Entrenamiento en Google Cloud

Así se corrieron los entrenamientos del 28/11 (issues #5, #7, #8, #9). No hay SSH a la VM
(la política de OS Login de la organización lo rechaza), así que todo corre como
*startup script* y el progreso se escribe en la consola serie.

| Archivo | Qué hace |
|---|---|
| `bench_startup.sh` | Instala el entorno (uv, Python 3.11, torch CPU, xvfb), corre los tests y 4 entrenamientos cortos (A0–A3, 100k pasos, 8 envs) en paralelo; reporta pasos/s y apaga la VM |
| `train_startup.sh` | A0–A3 × semillas 0–2 + A3 sin shaping × 3, 2M pasos, 8 envs, 4 corridas a la vez (A1 primero, es la más lenta). Después evalúa todo (normal + `hidden`/`random` para A2/A3), genera `results.md`, sube todo al bucket y apaga la VM. Es idempotente: si la VM se reinicia, saltea las corridas que ya tienen `model.zip` |

## Comandos

```bash
P=<proyecto>; Z=us-central1-a; B=gs://<bucket>   # train_startup.sh tiene el bucket hardcodeado
gcloud compute instances create migas-vm --project=$P --zone=$Z --machine-type=c2d-highcpu-32 \
  --image-family=debian-12 --image-project=debian-cloud --boot-disk-size=50GB \
  --metadata=enable-oslogin=TRUE --scopes=storage-rw,logging-write,monitoring-write
gcloud storage buckets create $B --project=$P --location=us-central1

# 1) benchmark (instala el entorno la primera vez)
gcloud compute instances add-metadata migas-vm --project=$P --zone=$Z \
  --metadata-from-file=startup-script=scripts/gcp/bench_startup.sh
gcloud compute instances reset migas-vm --project=$P --zone=$Z

# 2) entrenamiento + evaluación
gcloud compute instances add-metadata migas-vm --project=$P --zone=$Z \
  --metadata-from-file=startup-script=scripts/gcp/train_startup.sh
gcloud compute instances start migas-vm --project=$P --zone=$Z

# progreso y resultados
gcloud compute instances get-serial-port-output migas-vm --project=$P --zone=$Z | grep -E "BENCH|TRAIN"
gcloud storage rsync -r $B/runs runs && gcloud storage rsync -r $B/logs logs
```

Notas:
- El límite de cuota era 32 vCPU por proyecto, por eso c2d-highcpu-32 (~USD 1,2/h).
- Ubuntu 24.04 no sirvió: el agente de Google no puede recargar `sshd.service` (se llama `ssh.service`).
- `OMP_NUM_THREADS=2` por proceso para no sobresuscribir los 32 núcleos.
- Costo total (benchmark + entrenamiento + evaluación): ~USD 11.
