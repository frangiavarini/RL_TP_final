"""Página local para comparar los videos de los agentes: videos/index.html.

Usa videos/*/info.json (de make_videos.py), runs/*/eval/*/summary.json (de evaluate.py)
y las figuras de figs/ (de plot_curves.py). Abrir con el navegador: open videos/index.html
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

GROUPS = [
    ("A0_goal", "A0 — sin memoria",
     "PPO con una CNN. No recuerda nada: cada decisión depende solo de lo que ve en ese instante."),
    ("A1_goal", "A1 — memoria interna (LSTM)",
     "RecurrentPPO: una LSTM guarda un resumen de lo que vio antes. Es la referencia de “memoria dentro de la red”."),
    ("A2_goal", "A2 — marca fija",
     "El ambiente pinta de amarillo cada celda que el agente pisa (regla fija). El agente ve esas marcas pero no decide escribirlas."),
    ("A3_goal", "A3 — marca aprendida",
     "El agente decide en cada paso si escribe una marca en la celda donde está. La memoria vive en el piso del laberinto."),
    ("A3_none", "A3 sin shaping — ablación",
     "Igual que A3, pero entrenado solo con la recompensa original (sin la recompensa extra por acercarse al objetivo)."),
]
VIEWS = [("normal", "marcas normales"), ("hidden", "marcas ocultas"), ("random", "marcas aleatorias")]


def pct(x):
    return "—" if x is None else f"{100 * x:.1f} %"


def num(x):
    return "—" if x is None else f"{x:.1f}"


def summary(runs: Path, group: str, view: str):
    vals = []
    for s in (0, 1, 2):
        p = runs / f"{group}_s{s}" / "eval" / f"{view}_model" / "summary.json"
        if p.exists():
            vals.append(json.load(open(p)))
    if not vals:
        return None
    def ms(k):
        xs = [v[k]["mean"] for v in vals if v[k]["mean"] is not None]
        return (sum(xs) / len(xs)) if xs else None
    return dict(success=ms("success"), steps=ms("steps_success"), revisit=ms("revisit_frac"),
                write=ms("write_rate"), per_seed=[v["write_rate"]["mean"] for v in vals])


def badge(s):
    ok = s["success"]
    w = f" · {s['writes']} marcas" if s.get("writes") else ""
    return (f'<span class="badge {"ok" if ok else "bad"}">{"éxito" if ok else "fallo"} · '
            f'{s["steps"]} pasos · {pct(s["revisit_frac"])} revisitadas{w}</span>')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", type=Path, default=Path("videos"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    args = ap.parse_args()

    rows = []
    for g, title, _ in GROUPS:
        s = summary(args.runs, g, "normal")
        if s:
            write = pct(s["write"]) if g.startswith("A3") else "—"
            rows.append(f"<tr><td>{title}</td><td>{pct(s['success'])}</td><td>{num(s['steps'])}</td>"
                        f"<td>{pct(s['revisit'])}</td><td>{write}</td></tr>")
    causal = []
    for g, title, _ in GROUPS:
        if not g.startswith(("A2", "A3")):
            continue
        cells = []
        for v, _ in VIEWS:
            s = summary(args.runs, g, v)
            cells.append(f"<td>{pct(s['success']) if s else '—'}<br><small>{pct(s['revisit']) if s else ''} rev.</small></td>")
        causal.append(f"<tr><td>{title}</td>{''.join(cells)}</tr>")

    sections = []
    for g, title, desc in GROUPS:
        cards = []
        for s in (0, 1, 2):
            d = args.videos / f"{g}_s{s}"
            if not (d / "info.json").exists():
                continue
            info = json.load(open(d / "info.json"))
            prog = "".join(f"<li><b>{p['checkpoint'] / 1e6:g}M</b> {badge(p)}</li>" for p in info["progression"])
            finals = "".join(
                f'<figure><video src="{d.name}/final_ep{f["maze"]}.mp4" controls muted loop preload="metadata"></video>'
                f'<figcaption>laberinto {f["maze"]} {badge(f)}</figcaption></figure>' for f in info["final"])
            sm = summary(args.runs, g, "normal")
            seed_w = ""
            if g.startswith("A3") and sm:
                seed_w = f'<p class="note">Tasa de escritura de esta semilla en evaluación: <b>{pct(sm["per_seed"][s])}</b></p>'
            cards.append(f"""
      <div class="seed">
        <h4>Semilla {s}</h4>{seed_w}
        <video src="{d.name}/progresion.mp4" controls muted preload="metadata"></video>
        <p class="note">Progresión en el laberinto 0 (un solo episodio por etapa, con acciones muestreadas):</p>
        <ul class="prog">{prog}</ul>
        <details><summary>Modelo final en otros 3 laberintos</summary><div class="finals">{finals}</div></details>
      </div>""")
        sections.append(f"""
    <section id="{g}">
      <h2>{html.escape(title)}</h2>
      <p>{html.escape(desc)}</p>
      <div class="seeds">{''.join(cards)}</div>
    </section>""")

    nav = " · ".join(f'<a href="#{g}">{t.split(" — ")[0] if " — " in t else t}</a>' for g, t, _ in GROUPS)
    page = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Videos de los agentes</title>
<style>
:root {{ --bg:#fafaf8; --fg:#1d1d1b; --muted:#666; --card:#fff; --line:#e3e3df; --ok:#1e8c3c; --bad:#be2828; --accent:#1f77b4; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#161615; --fg:#ececea; --muted:#a3a3a0; --card:#20201f; --line:#353533; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 -apple-system,system-ui,sans-serif; }}
main {{ max-width:1500px; margin:0 auto; padding:24px 16px 80px; }}
h1 {{ margin:0 0 4px; font-size:28px; }} h2 {{ margin:40px 0 4px; font-size:22px; }} h4 {{ margin:0 0 6px; }}
nav {{ position:sticky; top:0; background:var(--bg); padding:10px 0; border-bottom:1px solid var(--line); z-index:2; }}
a {{ color:var(--accent); }}
.lead, .note {{ color:var(--muted); }} .note {{ font-size:13px; margin:6px 0; }}
.grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:16px; }}
.box {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }}
table {{ border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; }}
td, th {{ padding:6px 8px; border-bottom:1px solid var(--line); text-align:right; }}
td:first-child, th:first-child {{ text-align:left; }}
img {{ max-width:100%; border-radius:6px; background:#fff; }}
.seeds {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:16px; }}
.seed {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:12px; min-width:0; }}
video {{ width:100%; border-radius:6px; background:#000; }}
.prog {{ list-style:none; padding:0; margin:0; font-size:13px; }} .prog li {{ margin:2px 0; }}
.badge {{ display:inline-block; font-size:12px; padding:1px 8px; border-radius:10px; color:#fff; }}
.badge.ok {{ background:var(--ok); }} .badge.bad {{ background:var(--bad); }}
.finals {{ display:grid; gap:10px; margin-top:8px; }} figure {{ margin:0; }} figcaption {{ font-size:13px; }}
details summary {{ cursor:pointer; margin-top:8px; color:var(--accent); }}
@media (max-width:480px) {{ .seeds {{ grid-template-columns:1fr; }} }}
</style></head>
<body><main>
<h1>Cómo aprendió cada agente</h1>
<p class="lead">Laberinto 3D (MiniWorld, 3×3 habitaciones = grilla de 9×9 celdas) que cambia en cada episodio.
El agente solo ve su cámara frontal (izquierda en los videos) y tiene 300 pasos para llegar a la caja roja.
El mapa de la derecha es para nosotros: gris = celdas visitadas, amarillo = marcas, línea azul = recorrido, flecha = agente.
Todos los laberintos de los videos son de evaluación: el agente nunca los vio al entrenar.</p>
<nav>{nav} · <a href="#curvas">curvas</a> · <a href="#causal">test causal</a></nav>

<h2>Resultados finales</h2>
<p class="note">Media de 3 semillas, 100 laberintos no vistos por modelo. Un agente que se mueve al azar llega ~37 % de las veces.</p>
<div class="box"><table><tr><th>Agente</th><th>Éxito</th><th>Pasos (si llega)</th><th>% celdas revisitadas</th><th>Tasa de escritura</th></tr>
{''.join(rows)}</table></div>

<h2 id="curvas">Curvas de aprendizaje</h2>
<p class="note">Durante el entrenamiento (2M pasos). Mejor indicador del aprendizaje que un episodio suelto: los videos muestran
un solo episodio por etapa y con acciones al azar según la política, así que pueden salir mejor o peor que el promedio.</p>
<div class="grid2"><div class="box"><img src="../figs/curvas.png" alt="Curvas de aprendizaje"></div>
<div class="box"><img src="../figs/entropia_bit.png" alt="Entropía de la cabeza del bit">
<p class="note">Entropía del bit de A3: cerca de 0,69 = escribe al azar; cerca de 0 = siempre hace lo mismo.
Sin shaping (naranja) colapsa a “no escribir nunca”.</p></div></div>

<h2 id="causal">Test causal: ¿usan las marcas?</h2>
<p class="note">Mismo modelo evaluado con las marcas normales, ocultas (se escriben pero no se ven) o aleatorias.
Si ocultarlas no cambia nada, el agente no las está usando.</p>
<div class="box"><table><tr><th>Agente</th><th>Normales</th><th>Ocultas</th><th>Aleatorias</th></tr>
{''.join(causal)}</table></div>
{''.join(sections)}
<p class="note" style="margin-top:40px">Generado con scripts/make_videos.py y scripts/make_video_page.py.</p>
</main></body></html>"""
    (args.videos / "index.html").write_text(page, encoding="utf-8")
    print(f"Listo: {args.videos / 'index.html'}")


if __name__ == "__main__":
    main()
