"""Render synchronized SUMO comparison files for the dashboard."""

from __future__ import annotations

import argparse
import io
import math
import json
from copy import deepcopy
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from stable_baselines3 import PPO

from env.traffic_env import TrafficSignalEnv
from evaluation.evaluate import shared_route_file
from training.baseline import run_baseline
from training.config import (
    ensure_output_directories,
    load_config,
    resolve_path,
    setup_logger,
)


def _parse_network_lanes(net_file: Path) -> List[List[Tuple[float, float]]]:
    """net.xml içindeki dış şeritlerin (non-internal) koordinat çizgilerini okur."""
    tree = ET.parse(net_file)
    root = tree.getroot()
    lanes: List[List[Tuple[float, float]]] = []
    for edge in root.findall("edge"):
        if edge.attrib.get("function") == "internal":
            continue
        for lane in edge.findall("lane"):
            shape_str = lane.attrib.get("shape", "").strip()
            if not shape_str:
                continue
            pts = []
            for pair in shape_str.split():
                x_s, y_s = pair.split(",")
                pts.append((float(x_s), float(y_s)))
            if len(pts) >= 2:
                lanes.append(pts)
    return lanes


def _light_color_from_char(ch: str) -> str:
    if ch in ("G", "g"):
        return "#22C55E"
    if ch in ("y", "Y"):
        return "#FACC15"
    return "#EF4444"


def _render_frame(
    lanes: List[List[Tuple[float, float]]],
    vehicles: List[Dict[str, Any]],
    tls_state: str,
    sim_time: float,
    halting_count: int,
    approach_queues: Dict[str, int],
    title_label: str,
    accent_color: str,
    view_radius: float = 135.0,
    dpi: int = 110,
) -> np.ndarray:
    """Tek bir simülasyon adımının üstten görünüm karesini RGB numpy dizisi olarak çizer."""
    cx, cy = 200.0, 200.0
    fig, ax = plt.subplots(figsize=(6.4, 6.6), dpi=dpi)
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#162133")

    # Arka plan şehir blokları (görsel derinlik için)
    block_color = "#1E293B"
    block_edge = "#334155"
    road_half = 8.2
    blocks = [
        (cx - view_radius, cy + road_half + 2.5, view_radius - road_half - 2.5, view_radius - road_half - 2.5),
        (cx + road_half + 2.5, cy + road_half + 2.5, view_radius - road_half - 2.5, view_radius - road_half - 2.5),
        (cx - view_radius, cy - view_radius, view_radius - road_half - 2.5, view_radius - road_half - 2.5),
        (cx + road_half + 2.5, cy - view_radius, view_radius - road_half - 2.5, view_radius - road_half - 2.5),
    ]
    for bx, by, bw, bh in blocks:
        ax.add_patch(
            patches.Rectangle(
                (bx, by), bw, bh, facecolor=block_color, edgecolor=block_edge, linewidth=0.9, zorder=1
            )
        )

    # Asfalt yollar (Kuzey-Güney ve Doğu-Batı)
    road_color = "#2D3748"
    ax.add_patch(
        patches.Rectangle(
            (cx - road_half, cy - view_radius),
            road_half * 2,
            view_radius * 2,
            facecolor=road_color,
            edgecolor="none",
            zorder=2,
        )
    )
    ax.add_patch(
        patches.Rectangle(
            (cx - view_radius, cy - road_half),
            view_radius * 2,
            road_half * 2,
            facecolor=road_color,
            edgecolor="none",
            zorder=2,
        )
    )

    # Merkez kavşak kutusu
    ax.add_patch(
        patches.Rectangle(
            (cx - 10.4, cy - 10.4),
            20.8,
            20.8,
            facecolor="#334155",
            edgecolor="#475569",
            linewidth=1.0,
            zorder=2.5,
        )
    )

    # Orta refüj çizgileri (sarı çift çizgi)
    ax.plot([cx, cx], [cy + 10.8, cy + view_radius], color="#F59E0B", linewidth=1.2, alpha=0.85, zorder=3)
    ax.plot([cx, cx], [cy - view_radius, cy - 10.8], color="#F59E0B", linewidth=1.2, alpha=0.85, zorder=3)
    ax.plot([cx + 10.8, cx + view_radius], [cy, cy], color="#F59E0B", linewidth=1.2, alpha=0.85, zorder=3)
    ax.plot([cx - view_radius, cx - 10.8], [cy, cy], color="#F59E0B", linewidth=1.2, alpha=0.85, zorder=3)

    # Kesikli şerit ayırıcıları
    dash_kw = {"color": "#CBD5E1", "linewidth": 0.7, "linestyle": (0, (5, 5)), "alpha": 0.55, "zorder": 3}
    for offset in (-3.2, 3.2):
        ax.plot([cx + offset, cx + offset], [cy + 11.2, cy + view_radius], **dash_kw)
        ax.plot([cx + offset, cx + offset], [cy - view_radius, cy - 11.2], **dash_kw)
        ax.plot([cx + 11.2, cx + view_radius], [cy + offset, cy + offset], **dash_kw)
        ax.plot([cx - view_radius, cx - 11.2], [cy + offset, cy + offset], **dash_kw)

    # Gerçek net.xml şerit merkez hatları (ince referans)
    for pts in lanes:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        ax.plot(xs, ys, color="#64748B", linewidth=0.35, alpha=0.25, zorder=2.8)

    # Trafik ışığı dur çizgileri (gerçek 16-karakter tls_state üzerinden)
    ns_col = _light_color_from_char(tls_state[1] if len(tls_state) > 1 else "r")
    ew_col = _light_color_from_char(tls_state[5] if len(tls_state) > 5 else "r")

    # Kuzey giriş (top0A0: x in [193.6, 200], y=210.4)
    ax.plot([193.2, 199.6], [210.6, 210.6], color=ns_col, linewidth=4.2, solid_capstyle="butt", zorder=5)
    # Güney giriş (bottom0A0: x in [200, 206.4], y=189.6)
    ax.plot([200.4, 206.8], [189.4, 189.4], color=ns_col, linewidth=4.2, solid_capstyle="butt", zorder=5)
    # Doğu giriş (right0A0: x=210.4, y in [200, 206.4])
    ax.plot([210.6, 210.6], [200.4, 206.8], color=ew_col, linewidth=4.2, solid_capstyle="butt", zorder=5)
    # Batı giriş (left0A0: x=189.6, y in [193.6, 200])
    ax.plot([189.4, 189.4], [193.2, 199.6], color=ew_col, linewidth=4.2, solid_capstyle="butt", zorder=5)

    # Araçları çiz (gerçek TraCI konumu, açısı, tipi ve durma durumu)
    type_colors = {
        "car": "#38BDF8",
        "van": "#FBBF24",
        "bus": "#F472B6",
    }
    type_dims = {
        "car": (4.5, 2.0),
        "van": (5.8, 2.2),
        "bus": (10.5, 2.5),
    }

    for veh in vehicles:
        vx, vy = veh["x"], veh["y"]
        if abs(vx - cx) > view_radius + 10 or abs(vy - cy) > view_radius + 10:
            continue
        vtype = veh["type"]
        speed = veh["speed"]
        angle_deg = veh["angle"]  # SUMO: 0=Kuzey, 90=Doğu, 180=Güney, 270=Batı
        length, width = type_dims.get(vtype, (4.5, 2.0))

        # SUMO pozisyonu ön tampon ortasıdır; merkeze kaydır
        rad = math.radians(angle_deg)
        dx = math.sin(rad)
        dy = math.cos(rad)
        center_x = vx - dx * (length * 0.5)
        center_y = vy - dy * (length * 0.5)

        # Duran araçları kırmızı kenarlıkla vurgula
        is_stopped = speed < 0.1
        facecolor = "#EF4444" if is_stopped else type_colors.get(vtype, "#38BDF8")
        edgecolor = "#FEF2F2" if is_stopped else "#0F172A"

        # Dikdörtgen köşe noktalarını döndür
        px, py = -dy, dx  # yön vektörüne dik birim vektör
        hl, hw = length * 0.5, width * 0.5
        corners = [
            (center_x + dx * hl + px * hw, center_y + dy * hl + py * hw),
            (center_x + dx * hl - px * hw, center_y + dy * hl - py * hw),
            (center_x - dx * hl - px * hw, center_y - dy * hl - py * hw),
            (center_x - dx * hl + px * hw, center_y - dy * hl + py * hw),
        ]
        poly = patches.Polygon(
            corners,
            closed=True,
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=0.75 if is_stopped else 0.5,
            zorder=6,
        )
        ax.add_patch(poly)

    # Yön ve yaklaşım kuyruk etiketleri
    badge_kw = {
        "fontsize": 8.5,
        "fontweight": "bold",
        "color": "#F8FAFC",
        "ha": "center",
        "va": "center",
        "bbox": {"boxstyle": "round,pad=0.3", "facecolor": "#0F172A", "edgecolor": "#475569", "alpha": 0.9},
        "zorder": 8,
    }
    ax.text(cx, cy + view_radius - 13, f"KUZEY (Kuyruk: {approach_queues.get('north', 0)})", **badge_kw)
    ax.text(cx, cy - view_radius + 13, f"GÜNEY (Kuyruk: {approach_queues.get('south', 0)})", **badge_kw)
    ax.text(cx + view_radius - 32, cy + 20, f"DOĞU\nKuyruk: {approach_queues.get('east', 0)}", **badge_kw)
    ax.text(cx - view_radius + 32, cy + 20, f"BATI\nKuyruk: {approach_queues.get('west', 0)}", **badge_kw)

    # Alt köşe renk göstergesi
    ax.text(
        cx - view_radius + 6,
        cy - view_radius + 30,
        "● Hareketli (Mavi/Sarı/Pembe)   ● Duran Araç (Kırmızı)",
        fontsize=7.5,
        color="#CBD5E1",
        ha="left",
        va="bottom",
        zorder=8,
    )

    ax.set_xlim(cx - view_radius, cx + view_radius)
    ax.set_ylim(cy - view_radius, cy + view_radius)
    ax.set_aspect("equal")
    ax.axis("off")

    # Üst sunum başlık bandı
    fig.suptitle(
        f"{title_label}",
        fontsize=13.5,
        fontweight="bold",
        color=accent_color,
        y=0.975,
    )
    ax.set_title(
        f"Simülasyon Zamanı: {int(sim_time):4d} sn   |   Toplam Duran Araç (Kuyruk): {halting_count:2d}",
        fontsize=10.0,
        fontweight="bold",
        color="#E2E8F0",
        pad=6,
    )

    plt.subplots_adjust(left=0.02, right=0.98, top=0.89, bottom=0.02)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    img = Image.open(buf).convert("RGB")
    return np.array(img)


def _collect_frame_snapshot(conn: Any, approaches: Dict[str, str], tls_id: str) -> Tuple[List[Dict[str, Any]], str, int, Dict[str, int]]:
    """Mevcut TraCI adımından araç koordinatlarını, ışığı ve kuyrukları okur."""
    tls_state = str(conn.trafficlight.getRedYellowGreenState(tls_id))
    approach_queues = {
        name: max(0, int(conn.edge.getLastStepHaltingNumber(edge_id)))
        for name, edge_id in approaches.items()
    }
    total_halting = sum(approach_queues.values())

    vehicles: List[Dict[str, Any]] = []
    for vid in conn.vehicle.getIDList():
        x, y = conn.vehicle.getPosition(vid)
        vehicles.append(
            {
                "id": vid,
                "x": float(x),
                "y": float(y),
                "angle": float(conn.vehicle.getAngle(vid)),
                "speed": float(conn.vehicle.getSpeed(vid)),
                "type": str(conn.vehicle.getTypeID(vid)),
            }
        )
    return vehicles, tls_state, total_halting, approach_queues


def _save_gif(frames: List[np.ndarray], output_path: Path, fps: int) -> Path:
    if not frames:
        raise RuntimeError(f"GIF oluşturulamadı: {output_path} için hiç kare yakalanamadı.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Kompakt boyut ve yüksek kalite için Pillow palet optimizasyonu
    pil_frames = [Image.fromarray(frame).convert("P", palette=Image.Palette.ADAPTIVE, colors=128) for frame in frames]
    duration_ms = int(round(1000.0 / max(1, fps)))
    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError(f"GIF dosyası diske yazılamadı veya boş: {output_path}")
    return output_path


def generate_all_gifs(model_path: Optional[str | Path] = None) -> Dict[str, str]:
    cfg = load_config()
    ensure_output_directories(cfg)
    logger = setup_logger("generate_gif", cfg["paths"]["logs_dir"] + "/gif.log")
    render_cfg = cfg["gif"]
    sim = cfg["simulation"]
    start = render_cfg["start_time"]
    end = min(sim["duration"], start + render_cfg["num_steps"])
    stride = render_cfg["frame_stride"]
    if not 0 < start < end or stride < 1:
        raise ValueError("Video kesiti simülasyon süresinde olmalıdır.")
    if any(abs(second / sim["step_length"] - round(second / sim["step_length"])) > 1e-8
           for second in (start, stride)):
        raise ValueError("Video örnekleme aralığı SUMO adımına bölünebilmelidir.")
    times = list(range(start, end + 1, stride))
    lanes = _parse_network_lanes(resolve_path(cfg["paths"]["net_file"]))
    model = PPO.load(str(resolve_path(model_path or cfg["paths"]["best_model_path"])), device="cpu")
    scenario = cfg["evaluation"]["main_scenario"]
    seed = cfg["evaluation"]["main_seed"]

    def capture(frames, title, color):
        def on_step(connection, time):
            if len(frames) == len(times) or abs(time - times[len(frames)]) > 1e-8:
                return
            vehicles, state, halting, queues = _collect_frame_snapshot(connection, sim["approaches"], sim["tls_id"])
            frames.append(_render_frame(
                lanes=lanes, vehicles=vehicles, tls_state=state, sim_time=int(time),
                halting_count=halting, approach_queues=queues, title_label=title,
                accent_color=color, view_radius=render_cfg["view_radius"], dpi=render_cfg["dpi"],
            ))
        return on_step

    baseline_frames, rl_frames = [], []
    with shared_route_file(cfg, scenario, seed, sim["duration"]) as route:
        logger.info("Sabit zamanlı kontrol kaydediliyor (%d–%d sn).", start, end)
        run_baseline(cfg, scenario, seed, route, save_results=False,
                     frame_callback=capture(baseline_frames, "SABİT ZAMANLI", "#F59E0B"))
        logger.info("PPO kontrolü kaydediliyor (%d–%d sn).", start, end)
        env_config = deepcopy(cfg)
        env_config["ppo"]["include_clock"] = model.observation_space.shape == (17,)
        env = TrafficSignalEnv(config=env_config, scenario_name=scenario, seed=seed, route_file=route)
        env.frame_callback = capture(rl_frames, "PPO KONTROLCÜ", "#10B981")
        try:
            observation, _ = env.reset(seed=seed)
            while len(rl_frames) < len(times):
                action, _ = model.predict(observation, deterministic=True)
                observation, _, terminated, truncated, _ = env.step(int(action))
                if terminated or truncated:
                    break
        finally:
            env.close()

    if len(baseline_frames) != len(times) or len(rl_frames) != len(times):
        raise RuntimeError("Sabit kontrolcü ve PPO kareleri zaman çizelgesiyle eşleşmedi.")
    base_gif = _save_gif(baseline_frames, resolve_path(cfg["paths"]["baseline_gif_path"]), render_cfg["fps"])
    rl_gif = _save_gif(rl_frames, resolve_path(cfg["paths"]["rl_gif_path"]), render_cfg["fps"])
    video_path = resolve_path(cfg["paths"]["comparison_video_path"])
    temp_video = video_path.with_suffix(".tmp.mp4")
    playback_fps = 10
    with imageio.get_writer(temp_video, fps=playback_fps, codec="libx264",
                            pixelformat="yuv420p", macro_block_size=2,
                            output_params=["-movflags", "+faststart"]) as writer:
        for idx, (baseline, rl) in enumerate(zip(baseline_frames, rl_frames)):
            frame = np.concatenate((baseline, rl), axis=1)
            repetitions = (times[idx + 1] - times[idx]) * playback_fps if idx + 1 < len(times) else playback_fps
            for _ in range(repetitions):
                writer.append_data(frame)
    temp_video.replace(video_path)
    video_path.with_suffix(".json").write_text(json.dumps({
        "scenario": scenario, "seed": seed, "seconds": times, "sim_seconds_per_video_second": 1,
    }, indent=2), encoding="utf8")
    return {"baseline_gif": str(base_gif), "rl_gif": str(rl_gif), "video": str(video_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline ve RL simülasyon GIF'lerini üretir.")
    parser.add_argument("--model", type=str, default=None, help="PPO model yolu")
    args = parser.parse_args()
    out = generate_all_gifs(model_path=args.model)
    print("Video ve GIF üretimi tamamlandı:", out)


if __name__ == "__main__":
    main()
