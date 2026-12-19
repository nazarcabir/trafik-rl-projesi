"""
Ödül Fonksiyonu (Reward) Modülü (training/reward.py).

Matematiksel yapı:
    R_t = -(w1 * W_norm + w2 * Q_norm + w3 * E_norm)

Burada:
    - W_norm = W_t / waiting_scale      (Yaklaşımlardaki bekleme süresi)
    - Q_norm = Q_t / queue_scale        (Yaklaşımlardaki duran araç / kuyruk sayısı)
    - E_norm = E_t / emission_scale     (CO2 emisyon hızı veya vekil ölçüt)
    - w1, w2, w3: config.yaml üzerinden yönetilen ağırlıklar.

Farklı ölçeklerdeki metriklerin (ör. mg/s cinsinden CO2 ile araç sayısı)
birbirini bastırmasını önlemek için tüm bileşenler normalizasyon ölçeklerine
bölünür ve nihai ödül kararlılık için [clip_min, clip_max] aralığında kırpılır.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict


@dataclass
class RewardBreakdown:
    """Bir karar adımındaki ödül bileşenlerinin açıklanabilir dökümü."""

    reward: float
    w_raw: float
    q_raw: float
    e_raw: float
    w_norm: float
    q_norm: float
    e_norm: float
    w_weighted: float
    q_weighted: float
    e_weighted: float
    used_proxy: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reward": round(self.reward, 6),
            "w_raw": round(self.w_raw, 4),
            "q_raw": round(self.q_raw, 4),
            "e_raw": round(self.e_raw, 4),
            "w_norm": round(self.w_norm, 6),
            "q_norm": round(self.q_norm, 6),
            "e_norm": round(self.e_norm, 6),
            "w_weighted": round(self.w_weighted, 6),
            "q_weighted": round(self.q_weighted, 6),
            "e_weighted": round(self.e_weighted, 6),
            "used_proxy": self.used_proxy,
        }


class TrafficRewardCalculator:
    """Merkezi config.yaml parametreleriyle çok amaçlı trafik ödül hesaplayıcısı."""

    def __init__(self, reward_config: Dict[str, Any]) -> None:
        self.w_waiting = float(reward_config.get("w_waiting", 0.45))
        self.w_queue = float(reward_config.get("w_queue", 0.35))
        self.w_emission = float(reward_config.get("w_emission", 0.20))

        self.waiting_scale = max(1e-6, float(reward_config.get("waiting_scale", 300.0)))
        self.queue_scale = max(1e-6, float(reward_config.get("queue_scale", 25.0)))
        self.emission_scale = max(1e-6, float(reward_config.get("emission_scale", 50000.0)))
        self.proxy_emission_scale = max(
            1e-6, float(reward_config.get("proxy_emission_scale", 30.0))
        )

        self.clip_min = float(reward_config.get("clip_min", -5.0))
        self.clip_max = float(reward_config.get("clip_max", 0.0))

        if self.w_waiting < 0 or self.w_queue < 0 or self.w_emission < 0:
            raise ValueError("Ödül ağırlıkları negatif olamaz.")

    def compute(
        self,
        waiting_time: float,
        queue_length: float,
        emission_rate: float,
        used_proxy: bool = False,
        normalized_emission: bool = False,
    ) -> RewardBreakdown:
        """
        Normalleştirilmiş, kararlı ve açıklanabilir ödül değerini hesaplar.

        Args:
            waiting_time: Karar aralığındaki ortalama toplam yaklaşım bekleme süresi (araç·s).
            queue_length: Karar aralığındaki ortalama duran araç sayısı (araç).
            emission_rate: Karar aralığındaki ortalama CO2 hızı (mg/s) veya vekil ölçüt.
            used_proxy: CO2 yerine vekil ölçüt kullanılıp kullanılmadığı.
        """
        w_raw = max(0.0, float(waiting_time)) if math.isfinite(float(waiting_time)) else 0.0
        q_raw = max(0.0, float(queue_length)) if math.isfinite(float(queue_length)) else 0.0
        e_raw = max(0.0, float(emission_rate)) if math.isfinite(float(emission_rate)) else 0.0

        w_norm = w_raw / self.waiting_scale
        q_norm = q_raw / self.queue_scale
        e_scale = self.proxy_emission_scale if used_proxy else self.emission_scale
        e_norm = e_raw if normalized_emission else e_raw / e_scale

        w_weighted = self.w_waiting * w_norm
        q_weighted = self.w_queue * q_norm
        e_weighted = self.w_emission * e_norm

        raw_reward = -(w_weighted + q_weighted + e_weighted)
        clipped_reward = float(max(self.clip_min, min(self.clip_max, raw_reward)))

        return RewardBreakdown(
            reward=clipped_reward,
            w_raw=w_raw,
            q_raw=q_raw,
            e_raw=e_raw,
            w_norm=w_norm,
            q_norm=q_norm,
            e_norm=e_norm,
            w_weighted=w_weighted,
            q_weighted=q_weighted,
            e_weighted=e_weighted,
            used_proxy=used_proxy,
        )
