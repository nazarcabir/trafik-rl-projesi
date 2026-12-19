"""
PPO Pekiştirmeli Öğrenme Ajanı Eğitim Modülü (training/train_rl.py).

Stable-Baselines3 PPO algoritması ile tek kavşak akıllı trafik ışığı
kontrolcüsünü eğitir. Özellikleri:
  - Tüm hiperparametreler merkezi config.yaml dosyasından okunur.
  - Eğitim ilerlemesi CSV olarak (outputs/logs/training_log.csv) kaydedilir.
  - Belirli aralıklarla checkpoint (latest_checkpoint.zip ve checkpoints/)
    oluşturulur; kesinti sonrası --resume ile kaldığı yerden devam edilebilir.
  - Deterministik değerlendirme sonuçlarına göre en iyi model ayrı kaydedilir
    (outputs/models/best_model.zip) ve önceki en iyi model yanlışlıkla silinmez.
  - Eğitim sonunda sunum kalitesinde öğrenme eğrisi grafiği
    (outputs/graphs/learning_curve.png) üretilir.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
from copy import deepcopy
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecEnv

from env.traffic_env import TrafficSignalEnv
from training.config import (
    ensure_output_directories,
    get_project_root,
    load_config,
    log_exception_turkish,
    resolve_path,
    setup_logger,
    validate_sumo_environment,
)


CSV_COLUMNS = [
    "episode",
    "timesteps",
    "episode_reward",
    "rolling_mean_reward",
    "avg_waiting_time_s",
    "avg_queue_length",
    "total_co2_g",
    "total_vehicles_passed",
    "phase_changes",
    "safety_overrides",
    "elapsed_seconds",
]


def safe_save_model(model: PPO, target_path: Path) -> None:
    """Modeli önce geçici dosyaya yazıp atomik olarak taşır (bozulmayı önler)."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".tmp.zip")
    model.save(str(tmp_path))
    if tmp_path.exists():
        tmp_path.replace(target_path)


def evaluate_policy_deterministic(
    model: PPO,
    config: Dict[str, Any],
    scenario_name: Optional[str] = None,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """Modeli öğrenme kapalı (deterministic=True) olarak tek bölümde değerlendirir."""
    eval_env = TrafficSignalEnv(
        config=config,
        scenario_name=scenario_name or config["evaluation"]["main_scenario"],
        seed=seed if seed is not None else int(config["evaluation"]["main_seed"]),
        use_gui=False,
        randomize_traffic=False,
    )
    try:
        obs, _ = eval_env.reset(
            seed=seed if seed is not None else int(config["evaluation"]["main_seed"])
        )
        terminated = False
        truncated = False
        total_reward = 0.0
        while not (terminated or truncated):
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, _ = eval_env.step(int(action))
            total_reward += float(reward)
        metrics = eval_env.get_episode_metrics()
        metrics["eval_reward"] = round(total_reward, 4)
        return metrics
    finally:
        eval_env.close()


def evaluate_validation(model: PPO, config: Dict[str, Any]) -> Dict[str, Any]:
    seeds = config["evaluation"]["validation_seeds"]
    runs = [evaluate_policy_deterministic(model, config, seed=int(seed)) for seed in seeds]
    metrics = ("eval_reward", "avg_waiting_time_s", "avg_queue_length", "total_co2_g")
    summary = {
        key: float(np.mean([row[key] for row in runs])) if all(row[key] is not None for row in runs) else None
        for key in metrics
    }
    return {**summary, "seeds": seeds, "runs": runs}


def plot_learning_curve(csv_path: Path, output_png: Path) -> bool:
    """
    training_log.csv dosyasından sunum kalitesinde Türkçe öğrenme eğrisi grafiği
    (ödül gelişimi + bekleme/kuyruk gelişimi) üretir.
    """
    if not csv_path.exists():
        return False

    df = pd.read_csv(csv_path)
    if df.empty or "episode_reward" not in df.columns:
        return False

    df = df.sort_values("timesteps").reset_index(drop=True)
    window = max(3, min(10, len(df) // 4 if len(df) >= 12 else 3))
    df["smooth_reward"] = df["episode_reward"].rolling(window=window, min_periods=1).mean()
    df["smooth_wait"] = df["avg_waiting_time_s"].rolling(window=window, min_periods=1).mean()
    df["smooth_queue"] = df["avg_queue_length"].rolling(window=window, min_periods=1).mean()

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7.6), dpi=150, sharex=True)
    fig.patch.set_facecolor("#FFFFFF")

    # Üst Panel: Bölüm Ödülü ve Hareketli Ortalama
    ax1.plot(
        df["timesteps"],
        df["episode_reward"],
        color="#60A5FA",
        alpha=0.38,
        linewidth=1.2,
        label="Bölüm Ödülü (Episode Reward)",
    )
    ax1.plot(
        df["timesteps"],
        df["smooth_reward"],
        color="#1D4ED8",
        linewidth=2.6,
        label=f"Hareketli Ortalama Ödül (Son {window} Bölüm)",
    )
    best_idx = df["smooth_reward"].idxmax()
    ax1.scatter(
        [df.loc[best_idx, "timesteps"]],
        [df.loc[best_idx, "smooth_reward"]],
        color="#10B981",
        s=75,
        zorder=5,
        label=f"En Yüksek Ortalama ({df.loc[best_idx, 'smooth_reward']:.1f})",
    )
    ax1.set_title(
        "PPO Akıllı Trafik Kontrolcüsü — Eğitim Öğrenme Eğrisi",
        fontsize=14,
        fontweight="bold",
        pad=12,
        color="#0F172A",
    )
    ax1.set_ylabel("Toplam Bölüm Ödülü", fontsize=11, fontweight="bold", color="#1E293B")
    ax1.legend(loc="lower right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Alt Panel: Eğitim Boyunca Bekleme Süresi ve Kuyruk Uzunluğu
    color_wait = "#EA580C"
    color_queue = "#0D9488"
    l1 = ax2.plot(
        df["timesteps"],
        df["smooth_wait"],
        color=color_wait,
        linewidth=2.3,
        label="Ort. Bekleme Süresi (s) — Hareketli Ort.",
    )
    ax2.set_xlabel("Eğitim Adımı (Timesteps)", fontsize=11, fontweight="bold", color="#1E293B")
    ax2.set_ylabel("Ort. Bekleme Süresi (s)", fontsize=11, fontweight="bold", color=color_wait)
    ax2.tick_params(axis="y", labelcolor=color_wait)
    ax2.grid(True, linestyle="--", alpha=0.5)

    ax2_twin = ax2.twinx()
    l2 = ax2_twin.plot(
        df["timesteps"],
        df["smooth_queue"],
        color=color_queue,
        linewidth=2.2,
        linestyle="--",
        label="Ort. Kuyruk Uzunluğu (araç) — Hareketli Ort.",
    )
    ax2_twin.set_ylabel("Ort. Kuyruk (araç)", fontsize=11, fontweight="bold", color=color_queue)
    ax2_twin.tick_params(axis="y", labelcolor=color_queue)

    lines = l1 + l2
    labels = [line.get_label() for line in lines]
    ax2.legend(lines, labels, loc="upper right", frameon=True, facecolor="#F8FAFC", edgecolor="#CBD5E1")

    validation_csv = csv_path.parent / "validation_curve.csv"
    if validation_csv.exists():
        validation = pd.read_csv(validation_csv)
        ax1.plot(validation["timesteps"], validation["eval_reward"], marker="o",
                 color="#7C3AED", label="Sabit doğrulama kümesi")
        ax1.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


class TrafficTrainingCallback(BaseCallback):
    """
    Eğitim sırasında bölüm metriklerini CSV'ye kaydeden, düzenli checkpoint alan
    ve deterministik doğrulama ile en iyi modeli koruyan Stable-Baselines3 callback'i.
    """

    def __init__(
        self,
        config: Dict[str, Any],
        csv_path: Path,
        best_model_path: Path,
        latest_ckpt_path: Path,
        checkpoints_dir: Path,
        learning_curve_path: Path,
        checkpoint_freq: int,
        eval_freq: int,
        logger: Any,
        start_episode: int = 0,
        initial_best_reward: float = -float("inf"),
        verbose: int = 1,
    ) -> None:
        super().__init__(verbose=verbose)
        self.config = config
        self.csv_path = csv_path
        self.best_model_path = best_model_path
        self.latest_ckpt_path = latest_ckpt_path
        self.checkpoints_dir = checkpoints_dir
        self.learning_curve_path = learning_curve_path
        self.checkpoint_freq = max(1000, int(checkpoint_freq))
        self.eval_freq = max(1000, int(eval_freq))
        self.app_logger = logger

        self.episode_count = start_episode
        self.recent_rewards: List[float] = []
        self.best_eval_reward = initial_best_reward
        self.last_checkpoint_step = 0
        self.last_eval_step = 0
        self.validation_history: List[Dict[str, Any]] = []
        self.start_time = time.perf_counter()

        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(CSV_COLUMNS)

    def _on_training_start(self) -> None:
        self.last_checkpoint_step = self.last_eval_step = self.num_timesteps

    def _on_rollout_start(self) -> None:
        tracked = ("approx_kl", "clip_fraction", "entropy_loss", "value_loss", "explained_variance")
        values = {
            name: float(self.model.logger.name_to_value[f"train/{name}"])
            for name in tracked if f"train/{name}" in self.model.logger.name_to_value
        }
        if values:
            path = self.csv_path.parent / "ppo_diagnostics.jsonl"
            with path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"timesteps": self.num_timesteps, **{
                    key: value if np.isfinite(value) else None for key, value in values.items()
                }}) + "\n")

    def record_validation(self, metrics: Dict[str, Any], step: int) -> None:
        self.validation_history.append({
            "timesteps": step, **{key: metrics[key] for key in
            ("eval_reward", "avg_waiting_time_s", "avg_queue_length", "total_co2_g")}
        })
        if metrics["eval_reward"] > self.best_eval_reward:
            safe_save_model(self.model, self.best_model_path)
            self.best_eval_reward = metrics["eval_reward"]

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])

        for done, info in zip(dones, infos):
            if done and isinstance(info, dict) and "episode_metrics" in info:
                ep_m = info["episode_metrics"]
                self.episode_count += 1
                ep_reward = float(ep_m.get("episode_reward", info.get("episode_reward", 0.0)))
                self.recent_rewards.append(ep_reward)
                rolling_mean = float(np.mean(self.recent_rewards[-10:]))
                elapsed = time.perf_counter() - self.start_time

                row = [
                    self.episode_count,
                    int(self.num_timesteps),
                    round(ep_reward, 4),
                    round(rolling_mean, 4),
                    ep_m.get("avg_waiting_time_s", 0.0),
                    ep_m.get("avg_queue_length", 0.0),
                    ep_m.get("total_co2_g", 0.0),
                    ep_m.get("total_vehicles_passed", 0),
                    ep_m.get("phase_changes", 0),
                    ep_m.get("safety_overrides", 0),
                    round(elapsed, 2),
                ]
                with self.csv_path.open("a", newline="", encoding="utf-8") as f:
                    csv.writer(f).writerow(row)

                self.app_logger.info(
                    "Bölüm #%03d | Adım: %6d | Ödül: %7.2f (Ort10: %7.2f) | "
                    "Bekleme: %5.2fs | Kuyruk: %5.2f | CO2: %8.1fg",
                    self.episode_count,
                    self.num_timesteps,
                    ep_reward,
                    rolling_mean,
                    ep_m.get("avg_waiting_time_s", 0.0),
                    ep_m.get("avg_queue_length", 0.0),
                    ep_m.get("total_co2_g", 0.0),
                )

        # Periyodik checkpoint kaydı
        if self.num_timesteps - self.last_checkpoint_step >= self.checkpoint_freq:
            self.last_checkpoint_step = self.num_timesteps
            ckpt_file = self.checkpoints_dir / f"ppo_traffic_{self.num_timesteps}_steps.zip"
            safe_save_model(self.model, ckpt_file)
            safe_save_model(self.model, self.latest_ckpt_path)
            plot_learning_curve(self.csv_path, self.learning_curve_path)
            self.app_logger.info("Checkpoint kaydedildi: %s", ckpt_file)

        # Deterministik doğrulama ve en iyi model güncelleme
        if self.num_timesteps - self.last_eval_step >= self.eval_freq:
            self.last_eval_step = self.num_timesteps
            self.record_validation(evaluate_validation(self.model, self.config), self.num_timesteps)

        return True


def _make_env_fn(config: Dict[str, Any], rank: int, base_seed: int, randomize: bool) -> Callable[[], TrafficSignalEnv]:
    def _init() -> TrafficSignalEnv:
        return TrafficSignalEnv(
            config=config,
            scenario_name=config["evaluation"]["main_scenario"],
            seed=base_seed + rank * 17,
            use_gui=False,
            randomize_traffic=randomize,
        )

    return _init


def assess_learning_progress(csv_path: Path) -> Dict[str, Any]:
    """Eğitim başında ve sonunda ödül / bekleme süresi değişimini objektif analiz eder."""
    if not csv_path.exists():
        return {"training_trend_improved": False, "summary": "Eğitim log dosyası bulunamadı."}
    df = pd.read_csv(csv_path)
    if len(df) < 4:
        return {"training_trend_improved": False, "summary": "Öğrenme eğilimini ölçmek için yeterli bölüm yok."}

    k = max(2, len(df) // 5)
    early = df.iloc[:k]
    late = df.iloc[-k:]

    early_rew = float(early["episode_reward"].mean())
    late_rew = float(late["episode_reward"].mean())
    early_wait = float(early["avg_waiting_time_s"].mean())
    late_wait = float(late["avg_waiting_time_s"].mean())
    early_q = float(early["avg_queue_length"].mean())
    late_q = float(late["avg_queue_length"].mean())

    reward_gain = late_rew - early_rew
    learned = bool(reward_gain > 0.0 and late_wait < early_wait)

    return {
        "training_trend_improved": learned,
        "total_episodes": int(len(df)),
        "early_mean_reward": round(early_rew, 3),
        "late_mean_reward": round(late_rew, 3),
        "reward_gain": round(reward_gain, 3),
        "early_mean_waiting_s": round(early_wait, 3),
        "late_mean_waiting_s": round(late_wait, 3),
        "early_mean_queue": round(early_q, 3),
        "late_mean_queue": round(late_q, 3),
        "summary": (
            f"İlk {k} bölüm ort. ödül: {early_rew:.2f} -> Son {k} bölüm ort. ödül: {late_rew:.2f} "
            f"(Değişim: {reward_gain:+.2f}); "
            f"Bekleme: {early_wait:.2f}s -> {late_wait:.2f}s; "
            f"Kuyruk: {early_q:.2f} -> {late_q:.2f} araç."
        ),
    }


def train_ppo(
    config: Optional[Dict[str, Any]] = None,
    total_timesteps: Optional[int] = None,
    n_envs: int = 4,
    resume: bool = False,
) -> Dict[str, Any]:
    """PPO ajanını eğitir, checkpoint ve en iyi modeli kaydeder, öğrenme grafiği çizer."""
    cfg = config if config is not None else load_config()
    ensure_output_directories(cfg)
    validate_sumo_environment(require_gui=False)

    logger = setup_logger("train_rl", cfg["paths"]["logs_dir"] + "/training.log")
    error_log = resolve_path(cfg["paths"]["training_error_log"])

    ppo_cfg = cfg["ppo"]
    seed = int(ppo_cfg["seed"])
    steps_target = int(total_timesteps if total_timesteps is not None else ppo_cfg["total_timesteps"])
    randomize = bool(ppo_cfg.get("domain_randomization", True))

    csv_path = resolve_path(cfg["paths"]["training_log_csv"])
    best_model_path = resolve_path(cfg["paths"]["best_model_path"])
    latest_ckpt_path = resolve_path(cfg["paths"]["latest_checkpoint_path"])
    checkpoints_dir = resolve_path(cfg["paths"]["checkpoints_dir"])
    learning_curve_path = resolve_path(cfg["paths"]["learning_curve_path"])

    if steps_target <= 0:
        raise ValueError("Eğitim adımı pozitif olmalıdır.")
    if resume and (not latest_ckpt_path.exists() or not best_model_path.exists()):
        raise FileNotFoundError("--resume için son checkpoint ve seçilmiş model bulunmalıdır.")
    validation_seeds = set(cfg["evaluation"]["validation_seeds"])
    test_seeds = set(cfg["evaluation"]["multi_seeds"]) | {cfg["evaluation"]["main_seed"]}
    reserved_seeds = validation_seeds | test_seeds
    if (not validation_seeds or validation_seeds & test_seeds or seed in reserved_seeds
            or (randomize and any(1_000_000 <= value < 2_000_000 for value in reserved_seeds))):
        raise ValueError("Eğitim, doğrulama ve test seed kümeleri ayrık olmalıdır.")
    validation_path = csv_path.parent / "validation_curve.csv"
    n_workers = max(1, min(int(n_envs), os.cpu_count() or 1))
    logger.info(
        "PPO eğitimi başlıyor | Hedef adım: %d | Paralel ortam: %d | Seed: %d | Devam (resume): %s",
        steps_target,
        n_workers,
        seed,
        resume,
    )
    logger.info(
        "Not: Eğitim süresi donanım performansına göre değişir (standart laptop CPU'da %d paralel ortamla tahmini 5–15 dakika).",
        n_workers,
    )

    vec_env: Optional[VecEnv] = None
    start_time = time.perf_counter()

    try:
        env_fns = [_make_env_fn(cfg, i, seed, randomize) for i in range(n_workers)]
        vec_env = SubprocVecEnv(env_fns) if n_workers > 1 else DummyVecEnv(env_fns)

        start_episode = 0
        initial_best_reward = -float("inf")

        previous_validation = []
        if resume:
            logger.info("Önceki checkpoint yükleniyor: %s", latest_ckpt_path)
            model = PPO.load(str(latest_ckpt_path), device="cpu")
            previous_best = PPO.load(str(best_model_path), device="cpu")
            for path, saved_model in ((latest_ckpt_path, model), (best_model_path, previous_best)):
                if (saved_model.observation_space != vec_env.observation_space
                        or saved_model.action_space != vec_env.action_space):
                    raise ValueError(
                        f"--resume: {path.name} mevcut ortamla uyumsuz. "
                        f"Kayıtlı gözlem ve eylem uzayları: {saved_model.observation_space}, {saved_model.action_space}. "
                        f"Beklenen: {vec_env.observation_space}, {vec_env.action_space}. "
                        "Modelin eğitim ayarlarıyla devam edin veya yeni bir çıktı dizininde eğitim başlatın."
                    )
            if model.n_envs == vec_env.num_envs:
                model.set_env(vec_env)
            else:
                model = PPO.load(str(latest_ckpt_path), env=vec_env, device="cpu")
            if csv_path.exists():
                prev_df = pd.read_csv(csv_path)
                start_episode = len(prev_df)
            initial_best_reward = evaluate_validation(previous_best, cfg)["eval_reward"]
            if validation_path.exists():
                previous_validation = pd.read_csv(validation_path).to_dict("records")
            reset_num_timesteps = False
        else:
            # Yeni eğitim başlatılıyorsa eski CSV ve en iyi modeli yedekle, silme!
            if csv_path.exists() and csv_path.stat().st_size > 0:
                backup_csv = csv_path.with_name(f"training_log_backup_{int(time.time())}.csv")
                shutil.copy2(csv_path, backup_csv)
                csv_path.unlink()
                logger.info("Önceki eğitim logu yedeklendi: %s", backup_csv)

            if best_model_path.exists():
                backup_model = best_model_path.with_name(f"best_model_backup_{int(time.time())}.zip")
                shutil.copy2(best_model_path, backup_model)
                logger.info("Önceki en iyi model yedeklendi: %s", backup_model)

            # n_steps paralel ortam sayısına göre dengelenir
            per_env_steps = max(128, int(ppo_cfg["n_steps"]) // n_workers)
            model = PPO(
                policy="MlpPolicy",
                env=vec_env,
                learning_rate=float(ppo_cfg["learning_rate"]),
                n_steps=per_env_steps,
                batch_size=int(ppo_cfg["batch_size"]),
                n_epochs=int(ppo_cfg["n_epochs"]),
                gamma=float(ppo_cfg["gamma"]),
                gae_lambda=float(ppo_cfg["gae_lambda"]),
                clip_range=float(ppo_cfg["clip_range"]),
                ent_coef=float(ppo_cfg["ent_coef"]),
                vf_coef=float(ppo_cfg.get("vf_coef", 0.5)),
                max_grad_norm=float(ppo_cfg.get("max_grad_norm", 0.5)),
                seed=seed,
                verbose=0,
                device="cpu",
                policy_kwargs={"net_arch": [64, 64]},
            )
            reset_num_timesteps = True
            (csv_path.parent / "ppo_diagnostics.jsonl").unlink(missing_ok=True)
            safe_save_model(model, best_model_path.with_name("initial_policy.zip"))

        # Başlangıç deterministik değerlendirmesi (eğitim öncesi referans)
        init_eval = evaluate_validation(model, cfg)
        logger.info(
            "[BAŞLANGIÇ DOĞRULAMA] Ödül: %.2f | Ort. Bekleme: %.2fs | Ort. Kuyruk: %.2f",
            init_eval["eval_reward"],
            init_eval["avg_waiting_time_s"],
            init_eval["avg_queue_length"],
        )

        if not resume:
            initial_best_reward = init_eval["eval_reward"]
            safe_save_model(model, best_model_path)

        callback = TrafficTrainingCallback(
            config=cfg,
            csv_path=csv_path,
            best_model_path=best_model_path,
            latest_ckpt_path=latest_ckpt_path,
            checkpoints_dir=checkpoints_dir,
            learning_curve_path=learning_curve_path,
            checkpoint_freq=int(ppo_cfg["checkpoint_freq"]),
            eval_freq=int(ppo_cfg["eval_freq"]),
            logger=logger,
            start_episode=start_episode,
            initial_best_reward=initial_best_reward,
        )

        starting_step = int(model.num_timesteps)
        model.learn(
            total_timesteps=steps_target,
            callback=callback,
            reset_num_timesteps=reset_num_timesteps,
            progress_bar=False,
        )

        # Son checkpoint'i kaydet
        safe_save_model(model, latest_ckpt_path)

        # Eğitim sonu deterministik doğrulama ve en iyi model kontrolü
        final_eval = evaluate_validation(model, cfg)
        callback.record_validation(final_eval, int(model.num_timesteps))
        validation_rows = previous_validation + [{
            "timesteps": starting_step,
            **{key: init_eval[key] for key in ("eval_reward", "avg_waiting_time_s", "avg_queue_length", "total_co2_g")},
        }] + callback.validation_history
        validation_frame = pd.DataFrame(validation_rows).drop_duplicates("timesteps", keep="last")
        validation_frame.to_csv(validation_path, index=False)

        # Öğrenme eğrisi grafiğini oluştur
        plot_ok = plot_learning_curve(csv_path, learning_curve_path)
        learning_report = assess_learning_progress(csv_path)
        elapsed_total = time.perf_counter() - start_time

        summary = {
            "total_timesteps": int(model.num_timesteps),
            "elapsed_seconds": round(elapsed_total, 2),
            "n_envs": n_workers,
            "seed": seed,
            "best_eval_reward": round(float(callback.best_eval_reward), 4),
            "initial_eval": init_eval,
            "best_validation_timestep": int(validation_frame.loc[validation_frame["eval_reward"].idxmax(), "timesteps"]),
            "validation_seeds": cfg["evaluation"]["validation_seeds"],
            "test_seeds": sorted(test_seeds),
            "final_eval": final_eval,
            "learning_assessment": learning_report,
            "learning_curve_created": plot_ok,
            "best_model_path": Path(os.path.relpath(best_model_path, get_project_root())).as_posix(),
            "latest_checkpoint_path": Path(os.path.relpath(latest_ckpt_path, get_project_root())).as_posix(),
        }

        summary_path = resolve_path(cfg["paths"]["logs_dir"]) / "training_summary.json"
        with summary_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        logger.info("Eğitim tamamlandı (%.1f sn). Öğrenme değerlendirmesi: %s", elapsed_total, learning_report["summary"])
        return summary

    except KeyboardInterrupt:
        logger.warning("Eğitim kullanıcı tarafından durduruldu; son checkpoint kaydediliyor...")
        if "model" in locals():
            safe_save_model(model, latest_ckpt_path)
            plot_learning_curve(csv_path, learning_curve_path)
        raise
    except Exception as exc:
        msg = log_exception_turkish(
            logger,
            "PPO eğitimi sırasında beklenmeyen bir hata oluştu.",
            exc,
            error_log_path=error_log,
        )
        raise RuntimeError(msg) from exc
    finally:
        if vec_env is not None:
            try:
                vec_env.close()
            except Exception:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description="PPO trafik ışığı kontrol ajanını eğitir.")
    parser.add_argument("--timesteps", type=int, default=None, help="Toplam eğitim adımı")
    parser.add_argument("--n-envs", type=int, default=4, help="Paralel SUMO ortam sayısı")
    parser.add_argument("--seed", type=int, default=None, help="PPO eğitim seed değeri")
    parser.add_argument("--run-dir", type=str, default=None, help="Bu eğitim için bağımsız çıktı dizini")
    parser.add_argument("--resume", action="store_true", help="Son checkpoint'ten devam et")
    args = parser.parse_args()

    cfg = load_config()
    if args.seed is not None:
        cfg["ppo"]["seed"] = args.seed
    if args.run_dir:
        run_dir = resolve_path(args.run_dir)
        for key, value in cfg["paths"].items():
            if value.startswith("outputs/"):
                cfg["paths"][key] = str(run_dir / Path(value).relative_to("outputs"))
    result = train_ppo(
        config=cfg,
        total_timesteps=args.timesteps,
        n_envs=args.n_envs,
        resume=args.resume,
    )
    print("\n=== PPO EĞİTİM ÖZETİ ===")
    print(json.dumps(result["learning_assessment"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
