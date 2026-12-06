"""Videos de la grilla sin imagen: varios agentes a la vez en el mismo laberinto (2x2).

    python scripts/grid_videos.py --mazes 4 17 --out videos_grid
genera videos_grid/comparacion_lab<N>.mp4 (A0, A1, A2, A3) y
videos_grid/causal_lab<N>.mp4 (A2 y A3 con marcas normales vs ocultas).

Cada panel muestra el mapa (que el agente NO ve): gris = visitadas, amarillo = marcas,
línea azul = recorrido, círculo azul = agente, rojo = objetivo. El recuadro verde marca
lo único que el agente percibe: su celda y las 4 vecinas. Con marcas ocultas, las
marcas se dibujan en gris claro (se escriben pero el agente no las ve).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

import marcas  # noqa: F401
from evaluate import EVAL_SEED_OFFSET, load_model
from marcas.grid_env import DIRS

FPS = 6
P = 400          # lado de cada panel
HEAD = 58
NAMES = {"A0": "A0 sin memoria", "A1": "A1 LSTM", "A2": "A2 marca fija", "A3": "A3 marca aprendida"}


def font(size):
    for f in ("/System/Library/Fonts/Helvetica.ttc", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


F1, F2, F3 = font(20), font(15), font(26)


def draw(u, title, sub, hidden, banner=None):
    img = Image.new("RGB", (P, P + HEAD), (255, 255, 255))
    d = ImageDraw.Draw(img)
    d.text((10, 6), title, fill=(20, 20, 20), font=F1)
    d.text((10, 32), sub, fill=(90, 90, 90), font=F2)
    R, C = u.grid_rows, u.grid_cols
    s = (P - 20) // max(R, C)
    ox, oy = (P - s * C) // 2, HEAD + (P - s * R) // 2
    box = lambda r, c, m=0.0: [ox + (c + m) * s, oy + (r + m) * s, ox + (c + 1 - m) * s, oy + (r + 1 - m) * s]  # noqa: E731
    for (r, c) in u.visited:
        d.rectangle(box(r, c), fill=(228, 228, 228))
    for r, c in zip(*np.nonzero(u.marks)):
        d.rectangle(box(r, c, 0.15), fill=(205, 205, 205) if hidden else (255, 215, 0))
    d.rectangle(box(*u.goal_cell, 0.2), fill=(220, 30, 30))
    for r in range(R):
        for c in range(C):
            if c + 1 < C and not u.accessible((r, c), (r, c + 1)):
                d.line([ox + (c + 1) * s, oy + r * s, ox + (c + 1) * s, oy + (r + 1) * s], fill=0, width=3)
            if r + 1 < R and not u.accessible((r, c), (r + 1, c)):
                d.line([ox + c * s, oy + (r + 1) * s, ox + (c + 1) * s, oy + (r + 1) * s], fill=0, width=3)
    d.rectangle([ox, oy, ox + C * s, oy + R * s], outline=0, width=4)
    if len(u.trajectory) > 1:
        d.line([(ox + (c + .5) * s, oy + (r + .5) * s) for r, c in u.trajectory], fill=(31, 119, 180), width=2)
    r, c = u.agent_cell
    for cell in [(r, c)] + [(r + dr, c + dc) for dr, dc in DIRS]:
        if u.in_grid(cell):
            d.rectangle(box(*cell, 0.04), outline=(40, 170, 70), width=2)
    d.ellipse(box(r, c, 0.28), fill=(31, 119, 180))
    if banner:
        ok = banner.startswith("ÉXITO")
        y = HEAD + P // 2
        d.rectangle([30, y - 26, P - 30, y + 26], fill=(30, 140, 60) if ok else (190, 40, 40))
        d.text((50, y - 14), banner, fill=(255, 255, 255), font=F3)
    return np.asarray(img)


def run_episode(run: Path, maze: int, view: str, sample_seed: int):
    meta = yaml.safe_load(open(run / "run.yaml"))
    env = gym.make(meta["env_id"], **dict(meta["env_kwargs"], mark_view=view))
    u = env.unwrapped
    model = load_model(run, "model.zip", meta["recurrent"], "cpu")
    model.set_random_seed(sample_seed)
    torch.manual_seed(sample_seed)
    obs, _ = env.reset(seed=EVAL_SEED_OFFSET + maze)
    title = NAMES[meta["agent"]] + (" · marcas OCULTAS" if view == "hidden" else "")
    lstm, start, t, writes = None, np.ones((1,), dtype=bool), 0, 0
    frames = [draw(u, title, "paso 0", view == "hidden")]
    while True:
        if meta["recurrent"]:
            a, lstm = model.predict(obs, state=lstm, episode_start=start, deterministic=False)
            start = np.zeros((1,), dtype=bool)
        else:
            a, _ = model.predict(obs, deterministic=False)
        obs, _, term, trunc, info = env.step(a)
        t += 1
        writes += int(info["wrote"])
        sub = f"paso {t}/{u.max_episode_steps}" + (f" · marcas escritas {writes}" if meta["agent"] == "A3" else "")
        if term or trunc:
            m = info["episode_metrics"]
            banner = f"ÉXITO en {t} pasos" if term else "FALLO: no llegó"
            sub += f" · {100 * m['revisit_frac']:.0f} % revisitadas"
            frames.append(draw(u, title, sub, view == "hidden", banner))
            return frames, bool(term), t
        frames.append(draw(u, title, sub, view == "hidden"))


def grid_video(panels, path: Path, header: str):
    n = max(len(f) for f, *_ in panels) + 2 * FPS
    out = []
    for i in range(n):
        tiles = [f[min(i, len(f) - 1)] for f, *_ in panels]
        top = np.concatenate(tiles[:2], axis=1)
        bot = np.concatenate(tiles[2:4], axis=1)
        frame = np.concatenate([top, bot], axis=0)
        img = Image.new("RGB", (frame.shape[1], frame.shape[0] + 40), (30, 30, 30))
        img.paste(Image.fromarray(frame), (0, 40))
        ImageDraw.Draw(img).text((12, 9), header, fill=(255, 255, 255), font=F1)
        out.append(np.asarray(img))
    imageio.mimwrite(path, out, fps=FPS, macro_block_size=8, quality=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs_grid"))
    ap.add_argument("--seed", type=int, default=0, help="semilla de entrenamiento de los modelos")
    ap.add_argument("--mazes", type=int, nargs="+", default=[0])
    ap.add_argument("--out", type=Path, default=Path("videos_grid"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rd = lambda a: args.runs / f"{a}_none_s{args.seed}"  # noqa: E731
    for mz in args.mazes:
        panels = [run_episode(rd(a), mz, "normal", mz) for a in ("A0", "A1", "A2", "A3")]
        grid_video(panels, args.out / f"comparacion_lab{mz}.mp4",
                   f"Laberinto {mz} (no visto) · los 4 agentes a la vez · recuadro verde = lo que percibe")
        print(f"lab {mz}:", [(a, ok, t) for a, (_, ok, t) in zip(("A0", "A1", "A2", "A3"), panels)])
        panels = [run_episode(rd(a), mz, v, mz) for a in ("A2", "A3") for v in ("normal", "hidden")]
        grid_video(panels, args.out / f"causal_lab{mz}.mp4",
                   f"Laberinto {mz} · test causal: marcas normales (izq.) vs ocultas (der.)")
        print(f"causal {mz}:", [(ok, t) for _, ok, t in panels])


if __name__ == "__main__":
    main()
