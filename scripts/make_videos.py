"""Videos de episodios: cámara del agente (alta resolución) + vista cenital con marcas.

Por cada corrida genera en videos/<corrida>/:
    progresion.mp4   el mismo laberinto con los checkpoints de 500k, 1M, 1,5M y 2M pasos
    final_epN.mp4    el modelo final en otros laberintos (N = --final-eps)
    info.json        éxito, pasos y escrituras de cada episodio (para la página de comparación)

Los laberintos son los de evaluación (semilla 1_000_000 + N), nunca vistos en entrenamiento.
Las acciones se muestrean (igual que en evaluate.py), con semilla fija para reproducir.

Uso:
    python scripts/make_videos.py runs/A3_goal_s0 runs/A1_goal_s0 ...
    python scripts/make_videos.py runs/*_s* --final-eps 1 2 3
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

import marcas  # noqa: F401
import marcas.env
from evaluate import EVAL_SEED_OFFSET, load_model

FPS = 10
PANEL = (480, 360)            # tamaño de cada panel (cámara / cenital)
HEADER = 64
NAMES = {"A0": "A0 sin memoria", "A1": "A1 LSTM", "A2": "A2 marca fija", "A3": "A3 marca aprendida"}
MOVES = ["girar izq.", "girar der.", "avanzar"]


def font(size):
    for f in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


F_BIG, F_SMALL = font(22), font(16)


def run_label(meta) -> str:
    s = NAMES[meta["agent"]]
    if meta["env_kwargs"].get("shaping") == "none":
        s += " (sin shaping)"
    return f"{s} — semilla {meta['seed']}"


def draw_top(u):
    """Mapa 2D: celdas visitadas (gris), marcas, paredes, recorrido, agente y objetivo."""
    w, h = PANEL
    R, C = u.grid_rows, u.grid_cols
    s = (h - 20) // max(R, C)
    ox, oy = (w - s * C) // 2, (h - s * R) // 2
    img = Image.new("RGB", PANEL, (255, 255, 255))
    d = ImageDraw.Draw(img)
    px = lambda c, r: (ox + c * s, oy + r * s)  # noqa: E731
    for (r, c) in u.visited:
        d.rectangle([*px(c, r), *px(c + 1, r + 1)], fill=(225, 225, 225))
    for r in range(R):
        for c in range(C):
            v = int(u.marks[r, c])
            if v:
                col = tuple(int(255 * x) for x in marcas.env.MARK_COLORS[v])
                d.rectangle([ox + c * s + s * 0.15, oy + r * s + s * 0.15,
                             ox + (c + 0.85) * s, oy + (r + 0.85) * s], fill=col)
    gr, gc = u.goal_cell
    d.rectangle([ox + gc * s + s * 0.2, oy + gr * s + s * 0.2, ox + (gc + 0.8) * s, oy + (gr + 0.8) * s],
                fill=(220, 30, 30))
    for r in range(R):
        for c in range(C):
            if c + 1 < C and not u.accessible((r, c), (r, c + 1)):
                d.line([*px(c + 1, r), *px(c + 1, r + 1)], fill=(0, 0, 0), width=3)
            if r + 1 < R and not u.accessible((r, c), (r + 1, c)):
                d.line([*px(c, r + 1), *px(c + 1, r + 1)], fill=(0, 0, 0), width=3)
    d.rectangle([*px(0, 0), *px(C, R)], outline=(0, 0, 0), width=4)
    traj = [(ox + (c + 0.5) * s, oy + (r + 0.5) * s) for r, c in u.trajectory]
    if len(traj) > 1:
        d.line(traj, fill=(31, 119, 180), width=2)
    # agente: posición continua dentro de su celda + flecha de dirección
    r, c = u.pos_to_cell(u.agent.pos)
    cx, cz = u.cell_center((r, c))
    ax_ = ox + (c + 0.5 + float(u.agent.pos[0]) - cx) * s
    ay_ = oy + (r + 0.5 + float(u.agent.pos[2]) - cz) * s
    dx, dz = float(u.agent.dir_vec[0]), float(u.agent.dir_vec[2])
    tip = (ax_ + dx * s * 0.45, ay_ + dz * s * 0.45)
    side = (-dz * s * 0.22, dx * s * 0.22)
    d.polygon([tip, (ax_ + side[0], ay_ + side[1]), (ax_ - side[0], ay_ - side[1])], fill=(31, 119, 180))
    return np.asarray(img)


def compose(cam, top, title, line2, wrote, done_msg=None):
    w, h = PANEL
    img = Image.new("RGB", (2 * w, h + HEADER), (250, 250, 250))
    img.paste(Image.fromarray(cam).resize(PANEL), (0, HEADER))
    img.paste(Image.fromarray(top), (w, HEADER))
    d = ImageDraw.Draw(img)
    d.text((10, 6), title, fill=(20, 20, 20), font=F_BIG)
    d.text((10, 36), line2, fill=(60, 60, 60), font=F_SMALL)
    d.text((10, HEADER + 6), "cámara del agente", fill=(255, 255, 255), font=F_SMALL)
    d.text((w + 10, HEADER + h - 22), "mapa (el agente no lo ve)", fill=(90, 90, 90), font=F_SMALL)
    if wrote:
        d.rectangle([2 * w - 150, 8, 2 * w - 10, 52], fill=(255, 217, 0))
        d.text((2 * w - 138, 18), "escribe marca", fill=(0, 0, 0), font=F_SMALL)
    if done_msg:
        ok = done_msg.startswith("ÉXITO")
        d.rectangle([w - 190, HEADER + h // 2 - 30, w + 190, HEADER + h // 2 + 30],
                    fill=(30, 140, 60) if ok else (190, 40, 40))
        d.text((w - 170, HEADER + h // 2 - 12), done_msg, fill=(255, 255, 255), font=F_BIG)
    return np.asarray(img)


def card(lines):
    w, h = PANEL
    img = Image.new("RGB", (2 * w, h + HEADER), (30, 30, 30))
    d = ImageDraw.Draw(img)
    for i, (txt, big) in enumerate(lines):
        d.text((40, 120 + 44 * i), txt, fill=(255, 255, 255), font=F_BIG if big else F_SMALL)
    return np.asarray(img)


def episode(model, meta, env, maze_ep, title, sample_seed):
    """Corre un episodio y devuelve (frames, resumen)."""
    u = env.unwrapped
    model.set_random_seed(sample_seed)
    torch.manual_seed(sample_seed)
    obs, info = env.reset(seed=EVAL_SEED_OFFSET + maze_ep)
    lstm, start = None, np.ones((1,), dtype=bool)
    frames, t, writes = [], 0, 0

    def snap(wrote, done_msg=None, last=""):
        cam = u.render_obs(u.vis_fb)
        top = draw_top(u)
        line2 = f"laberinto {maze_ep} · paso {t}/{u.max_episode_steps} · marcas escritas: {writes} {last}"
        return compose(cam, top, title, line2, wrote, done_msg)

    frames.append(snap(False))
    while True:
        if meta["recurrent"]:
            action, lstm = model.predict(obs, state=lstm, episode_start=start, deterministic=False)
            start = np.zeros((1,), dtype=bool)
        else:
            action, _ = model.predict(obs, deterministic=False)
        obs, _, term, trunc, info = env.step(action)
        t += 1
        writes += int(info["wrote"])
        frames.append(snap(info["wrote"], last=f"· {MOVES[int(action[0])]}"))
        if term or trunc:
            m = info["episode_metrics"]
            msg = f"ÉXITO en {t} pasos" if term else f"FALLO: {t} pasos sin llegar"
            frames += [snap(False, msg)] * (2 * FPS)
            return frames, dict(maze=maze_ep, success=bool(term), steps=t, writes=writes,
                                write_rate=float(m["write_rate"]), revisit_frac=float(m["revisit_frac"]),
                                cells_visited=int(m["cells_visited"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, default=Path("videos"))
    ap.add_argument("--progress-ep", type=int, default=0, help="laberinto de la progresión")
    ap.add_argument("--final-eps", type=int, nargs="*", default=[1, 2, 3])
    args = ap.parse_args()

    for run in args.runs:
        meta = yaml.safe_load(open(run / "run.yaml"))
        env = gym.make("MarkedMaze-v0", **dict(meta["env_kwargs"], mark_view="normal"))
        out = args.out / run.name
        out.mkdir(parents=True, exist_ok=True)
        label = run_label(meta)
        info = dict(run=run.name, agent=meta["agent"], seed=meta["seed"], label=label,
                    shaping=meta["env_kwargs"].get("shaping"), progression=[], final=[])

        ckpts = sorted((run / "checkpoints").glob("model_*_steps.zip"),
                       key=lambda p: int(re.search(r"(\d+)_steps", p.name).group(1)))
        frames = [card([(label, True), ("Progresión: el mismo laberinto a lo largo del entrenamiento", False),
                        (f"laberinto de evaluación {args.progress_ep} (no visto al entrenar)", False)])] * (2 * FPS)
        for ck in ckpts:
            n = int(re.search(r"(\d+)_steps", ck.name).group(1))
            model = load_model(run / "checkpoints", ck.name, meta["recurrent"], "cpu")
            tag = f"{n / 1e6:g}M pasos de entrenamiento"
            frames += [card([(tag, True), (label, False)])] * FPS
            fr, s = episode(model, meta, env, args.progress_ep, f"{label} · {tag}", sample_seed=0)
            frames += fr
            info["progression"].append(dict(s, checkpoint=n))
            print(f"{run.name} {tag}: {'éxito' if s['success'] else 'fallo'} en {s['steps']} pasos")
        imageio.mimwrite(out / "progresion.mp4", frames, fps=FPS, macro_block_size=8, quality=7)

        model = load_model(run, "model.zip", meta["recurrent"], "cpu")
        for ep in args.final_eps:
            fr, s = episode(model, meta, env, ep, f"{label} · modelo final (2M)", sample_seed=ep)
            imageio.mimwrite(out / f"final_ep{ep}.mp4", fr, fps=FPS, macro_block_size=8, quality=7)
            info["final"].append(s)
            print(f"{run.name} final laberinto {ep}: {'éxito' if s['success'] else 'fallo'} en {s['steps']} pasos")
        json.dump(info, open(out / "info.json", "w"), indent=2, ensure_ascii=False)
        env.close()


if __name__ == "__main__":
    main()
