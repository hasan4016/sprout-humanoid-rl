"""Watch a training run live: a grid of robots runs the newest checkpoint, falls are shown and explained.

    # run on the Mac mini, watch on the laptop (pulls each new checkpoint over ssh)
    python scripts/watch.py --host mac
    # a run on this machine
    python scripts/watch.py --run logs/<run>

Robots get the same conditions as in training: random velocity commands, pushes, randomized
friction/mass/gains (--nominal turns that off). When a robot falls it respawns, and a red ghost stays
where it fell for a few seconds, labelled with the cause. Overlays show the checkpoint, fall statistics
for that checkpoint, and the reward / episode-length curves from progress.csv.

Mouse: rotate / zoom / pan as usual. Double-click a robot then Ctrl+right-drag to push robot 0 (the
real one the viewer owns; the others are drawn copies). Press Q (or close the window) to stop.
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from play import exit_after_viewer, load_policy, make_env  # noqa: E402

GHOST_SECONDS = 3.0
GHOST_RGBA = (0.9, 0.15, 0.1, 0.55)


# ------------------------------------------------------------------------------ checkpoint sources

def _iteration(path: str) -> int:
    return int(Path(path).stem.split("_")[-1])


class Source:
    """Finds the newest checkpoint of a run, locally or on a remote host (copied into a local cache)."""

    def __init__(self, run: str | None, host: str | None, remote_root: str):
        self.host, self.remote_root, self.run = host, remote_root, run
        self.cache = ROOT / "logs" / "watch_cache"

    def _ssh(self, cmd: str) -> str:
        r = subprocess.run(["ssh", "-o", "ConnectTimeout=8", self.host, cmd], capture_output=True, text=True,
                           timeout=60)
        if r.returncode:
            raise RuntimeError(r.stderr.strip() or f"ssh exited {r.returncode}")
        return r.stdout

    def poll(self) -> tuple[Path | None, Path | None, str]:
        """Return (local checkpoint, local progress.csv, run name)."""
        if self.host is None:
            run = Path(self.run) if self.run else max((ROOT / "logs").glob("*/progress.csv"),
                                                      key=lambda p: p.stat().st_mtime).parent
            ckpts = sorted(run.glob("model_*.pt"), key=lambda p: _iteration(str(p)))
            prog = run / "progress.csv"
            if ckpts:
                self.run = str(run)  # stay on this run (a newer run may be a different task)
            return (ckpts[-1] if ckpts else None), (prog if prog.exists() else None), run.name
        run = self.run or self._ssh(f"cd {self.remote_root}/logs && ls -td */ | head -1").strip().rstrip("/")
        names = self._ssh(f"cd {self.remote_root}/logs/{run} && ls model_*.pt 2>/dev/null || true").split()
        local_dir = self.cache / run
        local_dir.mkdir(parents=True, exist_ok=True)
        prog = local_dir / "progress.csv"
        prog.write_text(self._ssh(f"cat {self.remote_root}/logs/{run}/progress.csv"))
        if not names:
            return None, prog, run
        self.run = run  # stay on this run (a newer run may be a different task)
        newest = max(names, key=_iteration)
        local = local_dir / newest
        if not local.exists():
            tmp = local.with_suffix(".part")
            with open(tmp, "wb") as f:
                subprocess.run(["ssh", self.host, f"cat {self.remote_root}/logs/{run}/{newest}"], stdout=f,
                               check=True, timeout=120)
            tmp.rename(local)
        return local, prog, run


class Poller(threading.Thread):
    def __init__(self, source: Source, every: float):
        super().__init__(daemon=True)
        self.source, self.every = source, every
        self.latest: tuple[Path | None, Path | None, str] = (None, None, "")
        self.error = ""
        self.lock = threading.Lock()

    def run(self):
        while True:
            try:
                res = self.source.poll()
                with self.lock:
                    self.latest, self.error = res, ""
            except Exception as e:  # network hiccups, half-written files: try again next round
                with self.lock:
                    self.error = str(e).splitlines()[-1][:80] if str(e) else type(e).__name__
            time.sleep(self.every)


def read_progress(path: Path | None) -> dict[str, np.ndarray]:
    if path is None or not path.exists():
        return {}
    with open(path) as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if r.get("mean_episode_length")]
    if not rows:
        return {}
    return {k: np.array([float(r[k]) for r in rows]) for k in ("iteration", "mean_reward", "mean_episode_length")}


# ----------------------------------------------------------------------------------------- drawing

def grid_offsets(n: int, spacing: float) -> np.ndarray:
    cols = int(np.ceil(np.sqrt(n)))
    ij = np.array([(i % cols, i // cols) for i in range(n)], dtype=float)
    return np.c_[ij * spacing, np.zeros(n)]


def add_robot(scn: mujoco.MjvScene, m, d, opt, pert, offset, rgba=None, label: str = ""):
    """Append one robot's visual geoms to a scene, shifted by `offset`, optionally recoloured."""
    start = scn.ngeom
    mujoco.mjv_addGeoms(m, d, opt, pert, mujoco.mjtCatBit.mjCAT_DYNAMIC, scn)
    for g in range(start, scn.ngeom):
        scn.geoms[g].pos[:] += offset
        if rgba is not None:
            scn.geoms[g].rgba[:] = rgba
    if label and scn.ngeom < scn.maxgeom:
        g = scn.geoms[scn.ngeom]
        mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_SPHERE, np.array([0.02, 0, 0]),
                            d.qpos[:3] + offset + [0, 0, 0.35], np.eye(3).ravel(), np.array([1, 1, 1, 0.0]))
        g.label = label[:99]
        scn.ngeom += 1


def make_figure(title: str, x: np.ndarray, y: np.ndarray, rgb) -> mujoco.MjvFigure:
    fig = mujoco.MjvFigure()
    mujoco.mjv_defaultFigure(fig)
    fig.title = title
    fig.xlabel = "iteration"
    fig.flg_extend = 1
    fig.gridsize[:] = (3, 3)
    fig.figurergba[:] = (0.1, 0.1, 0.12, 0.75)
    fig.linergb[0] = rgb
    if len(x):
        idx = np.linspace(0, len(x) - 1, min(len(x), 500)).astype(int)
        pts = np.c_[x[idx], y[idx]].ravel()
        fig.linedata[0][:len(pts)] = pts
        fig.linepnt[0] = len(idx)
    return fig


# ------------------------------------------------------------------------------------------ main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", help="ssh host running the training (e.g. mac); omit for a local run")
    ap.add_argument("--remote-root", default="~/sprout-rl", help="project folder on the host")
    ap.add_argument("--run", help="run folder name (remote) or path (local); default: newest run with a checkpoint")
    ap.add_argument("--checkpoint", help="watch one fixed checkpoint instead of following a run")
    ap.add_argument("--robots", type=int, default=16)
    ap.add_argument("--spacing", type=float, default=3.0, help="metres between robots' start points")
    ap.add_argument("--poll", type=float, default=15.0, help="seconds between checks for a new checkpoint")
    ap.add_argument("--nominal", action="store_true", help="no pushes or physics randomization")
    args = ap.parse_args()
    torch.set_num_threads(1)

    poller = None
    if args.checkpoint:
        ckpt_path, prog_path, run_name = Path(args.checkpoint), Path(args.checkpoint).parent / "progress.csv", ""
    else:
        poller = Poller(Source(args.run, args.host, args.remote_root), args.poll)
        poller.start()
        print("waiting for the first checkpoint ...")
        while True:
            with poller.lock:
                (ckpt_path, prog_path, run_name), err = poller.latest, poller.error
            if ckpt_path:
                break
            if err:
                print("  ", err)
            time.sleep(1)

    ac, cfg = load_policy(str(ckpt_path))
    env = make_env(cfg, args.robots, randomize=not args.nominal, seed=int(time.time()))
    m, datas = env.model, env.datas
    offsets = grid_offsets(args.robots, args.spacing)
    ghosts_pool = [mujoco.MjData(m) for _ in range(args.robots)]
    ghosts: list[tuple[int, float, str]] = []  # (pool index, expiry wall time, label)
    prev_qpos = np.array([d.qpos.copy() for d in datas])

    stats = {"episodes": 0, "falls": 0, "since": time.time(), "causes": Counter()}
    log: deque[str] = deque(maxlen=6)
    progress = read_progress(prog_path)
    last_prog_read = time.time()

    opt = mujoco.MjvOption()
    opt.geomgroup[1] = 0
    pert = mujoco.MjvPerturb()

    quit_flag = []

    def on_key(key):
        if key == ord("Q"):
            quit_flag.append(True)

    with mujoco.viewer.launch_passive(m, datas[0], key_callback=on_key, show_left_ui=False,
                                      show_right_ui=False) as v:
        v.opt.geomgroup[1] = 0
        centre = offsets.mean(0)
        v.cam.lookat[:] = centre + [0, 0, 0.4]
        v.cam.distance = max(4.0, args.spacing * np.sqrt(args.robots) * 1.1)
        v.cam.elevation, v.cam.azimuth = -28, 135
        sim_t = 0.0
        while v.is_running() and not quit_flag:
            t0 = time.time()

            # new checkpoint from the trainer?
            if poller:
                with poller.lock:
                    (new_ckpt, prog_path, run_name), net_err = poller.latest, poller.error
                if new_ckpt and new_ckpt != ckpt_path:
                    try:
                        ac, _ = load_policy(str(new_ckpt))
                        ckpt_path = new_ckpt
                        stats = {"episodes": 0, "falls": 0, "since": time.time(), "causes": Counter()}
                        log.appendleft(f"loaded {ckpt_path.name}")
                    except Exception as e:  # noqa: BLE001 - keep watching the old one
                        log.appendleft(f"could not load {new_ckpt.name}: {e}")
            else:
                net_err = ""
            if time.time() - last_prog_read > 5:
                progress, last_prog_read = read_progress(prog_path), time.time()

            with v.lock():
                for i, d in enumerate(datas):
                    prev_qpos[i] = d.qpos
                obs, _ = env.get_obs()
                with torch.no_grad():
                    act = ac.act_inference(torch.as_tensor(obs)).numpy()
                _, _, _, done, info = env.step(act)
                sim_t += env.dt

                stats["episodes"] += int(done.sum())
                for i, reason in info.get("fall_reasons", {}).items():
                    stats["falls"] += 1
                    stats["causes"][reason] += 1
                    log.appendleft(f"{sim_t:6.1f}s  robot {i:2d}: {reason}")
                    g = ghosts_pool[i]
                    g.qpos[:] = prev_qpos[i]
                    mujoco.mj_kinematics(m, g)
                    ghosts[:] = [x for x in ghosts if x[0] != i] + [(i, time.time() + GHOST_SECONDS, reason)]

                scn = v.user_scn
                scn.ngeom = 0
                for i in range(1, args.robots):
                    add_robot(scn, m, datas[i], opt, pert, offsets[i] - offsets[0])
                now = time.time()
                ghosts[:] = [x for x in ghosts if x[1] > now]
                for i, _, reason in ghosts:
                    add_robot(scn, m, ghosts_pool[i], opt, pert, offsets[i] - offsets[0], GHOST_RGBA, reason)

            # overlays
            it = _iteration(str(ckpt_path))
            total_it = cfg.get("max_iterations", 0)
            mins = (time.time() - stats["since"]) / 60
            ended = max(stats["episodes"], 1)
            top = [f"run  {run_name or ckpt_path.parent.name}",
                   f"checkpoint  {ckpt_path.name}   (iteration {it}" + (f" of {total_it})" if total_it else ")"),
                   f"conditions  {'nominal physics' if args.nominal else 'training: pushes + randomized physics'}",
                   (f"robot 0 command  vx {env.commands[0, 0]:+.2f}  vy {env.commands[0, 1]:+.2f}  "
                    f"wz {env.commands[0, 2]:+.2f}") if hasattr(env, "commands") else
                   f"robot 0 clip  {env.lib.names[env.clip[0]]}  t {env.t[0] * env.dt:.1f} s"]
            if progress:
                top.append(f"trainer  reward {progress['mean_reward'][-1]:.1f}   episode length "
                           f"{progress['mean_episode_length'][-1] * env.dt:.1f} s of {env.cfg.episode_length_s:.0f}"
                           f"   (iteration {int(progress['iteration'][-1])})")
            if net_err:
                top.append(f"connection: {net_err}")
            right = [f"{args.robots} robots, this checkpoint for {mins:.1f} min",
                     f"falls {stats['falls']}   time-outs {stats['episodes'] - stats['falls']}"
                     f"   ({100 * (1 - stats['falls'] / ended):.0f}% of episodes survive)" if stats["episodes"]
                     else f"falls {stats['falls']}"]
            right += [f"{n:3d} x {c}" for c, n in stats["causes"].most_common(5)]
            texts = [(mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT, "\n".join(top), ""),
                     (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPRIGHT, "\n".join(right), "")]
            if log:
                texts.append((mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                              "recent events (red ghost = where a robot fell)\n" + "\n".join(log), ""))
            v.set_texts(texts)
            if progress:
                vp = v.viewport
                w, h = (vp.width // 4, vp.height // 4) if vp else (320, 200)
                x0 = (vp.width - w) if vp else 0
                v.set_figures([
                    (mujoco.MjrRect(x0, h, w, h),
                     make_figure("mean reward", progress["iteration"], progress["mean_reward"], (0.3, 0.8, 1.0))),
                    (mujoco.MjrRect(x0, 0, w, h),
                     make_figure("episode length (s)", progress["iteration"],
                                 progress["mean_episode_length"] * env.dt, (1.0, 0.7, 0.2)))])
            v.sync()
            time.sleep(max(0.0, env.dt - (time.time() - t0)))


if __name__ == "__main__":
    main()
    exit_after_viewer()
