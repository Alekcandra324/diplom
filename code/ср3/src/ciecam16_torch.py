"""
Дифференцируемый слой CIECAM16 на PyTorch
========================================

Этот модуль реализует прямой проход модели цветоощущения CIECAM16 как
полностью дифференцируемый пайплайн на ``torch.Tensor``.

Главная цель:
- повторить шаги классического пайплайна CIECAM16 (Step 0 ... Step 9),
- сохранить подробные комментарии по каждому шагу,
- обеспечить пригодность для обучения в нейросетях (autograd).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn as nn


# Матрица CAT16 (из colour-science / CIECAM16).
MATRIX_16 = torch.tensor(
    [
        [0.401288, 0.650173, -0.051461],
        [-0.250268, 1.204414, 0.045854],
        [-0.002079, 0.048952, 0.953127],
    ],
    dtype=torch.float32,
)


@dataclass(frozen=True)
class InductionFactorsCIECAM16:
    """Индукционные факторы окружения CIECAM16."""

    F: float
    c: float
    N_c: float


VIEWING_CONDITIONS_CIECAM16: Dict[str, InductionFactorsCIECAM16] = {
    "Average": InductionFactorsCIECAM16(F=1.0, c=0.69, N_c=1.0),
    "Dim": InductionFactorsCIECAM16(F=0.9, c=0.59, N_c=0.95),
    "Dark": InductionFactorsCIECAM16(F=0.8, c=0.525, N_c=0.8),
}


def _spow(x: torch.Tensor, p: float) -> torch.Tensor:
    """Signed power: sign(x) * |x|**p (дифференцируемо почти везде)."""

    return torch.sign(x) * torch.pow(torch.clamp(torch.abs(x), min=1e-12), p)


def _hue_angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hue angle в градусах [0, 360)."""

    h = torch.rad2deg(torch.atan2(b, a))
    return torch.remainder(h, 360.0)


def _eccentricity_factor(h: torch.Tensor) -> torch.Tensor:
    """Эксцентриситет e_t по CIECAM16."""

    return 0.25 * (torch.cos(torch.deg2rad(h) + 2.0) + 3.8)


def _degree_of_adaptation(F: float, L_A: torch.Tensor) -> torch.Tensor:
    """Степень адаптации D."""

    return F * (1.0 - (1.0 / 3.6) * torch.exp((-L_A - 42.0) / 92.0))


def _viewing_parameters(Y_b: torch.Tensor, Y_w: torch.Tensor, L_A: torch.Tensor):
    """Параметры, зависящие от условий наблюдения: n, F_L, N_bb, N_cb, z."""

    k = 1.0 / (5.0 * L_A + 1.0)
    k4 = k**4
    F_L = 0.2 * k4 * (5.0 * L_A) + 0.1 * (1.0 - k4) ** 2 * torch.pow(5.0 * L_A, 1.0 / 3.0)
    n = Y_b / Y_w
    z = 1.48 + torch.sqrt(torch.clamp(n, min=1e-12))
    N_bb = 0.725 * torch.pow(torch.clamp(1.0 / n, min=1e-12), 0.2)
    N_cb = N_bb
    return n, F_L, N_bb, N_cb, z


def f_q(F_L: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Функция компрессии f(q)."""

    F_L_q_100 = _spow((F_L * q) / 100.0, 0.42)
    return (400.0 * F_L_q_100) / (27.13 + F_L_q_100)


def d_f_q(F_L: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Производная f'(q)."""

    F_L_q_100 = (F_L * q) / 100.0
    return (1.68 * 27.13 * F_L * _spow(F_L_q_100, -0.58)) / (27.13 + _spow(F_L_q_100, 0.42)) ** 2


def f_e_forward(RGB_c: torch.Tensor, F_L: torch.Tensor) -> torch.Tensor:
    """Post-adaptation response compression с линейными хвостами."""

    q_L, q_U = 0.26, 150.0
    f_u = f_q(F_L[..., None], torch.full_like(RGB_c, q_U))
    f_l = f_q(F_L[..., None], torch.full_like(RGB_c, q_L))
    f_x = f_q(F_L[..., None], RGB_c)
    df_u = d_f_q(F_L[..., None], torch.full_like(RGB_c, q_U))

    mid = (RGB_c >= q_L) & (RGB_c <= q_U)
    hi = RGB_c > q_U
    lo = RGB_c < q_L

    return torch.where(hi, f_u + df_u * (RGB_c - q_U), torch.where(mid, f_x, f_l * RGB_c / q_L))


class CIECAM16Torch(nn.Module):
    """Дифференцируемый слой CIECAM16 (прямой проход XYZ -> J, C, h, s, Q, M)."""

    def __init__(self, surround: str = "Average", discount_illuminant: bool = False):
        super().__init__()
        if surround not in VIEWING_CONDITIONS_CIECAM16:
            raise ValueError(f"Unknown surround: {surround}")
        self.surround = VIEWING_CONDITIONS_CIECAM16[surround]
        self.discount_illuminant = discount_illuminant

    def forward(
        self,
        XYZ: torch.Tensor,
        XYZ_w: torch.Tensor,
        L_A: torch.Tensor,
        Y_b: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Прямой проход CIECAM16.

        Ожидаемые диапазоны:
        - XYZ и XYZ_w в шкале [0, 100]
        - L_A в кд/м^2
        - Y_b в [0, 100]
        """

        M16 = MATRIX_16.to(device=XYZ.device, dtype=XYZ.dtype)

        # Step 0
        # Переводим опорный белый XYZ_w в sharpened RGB по CAT16.
        RGB_w = XYZ_w @ M16.T
        Y_w = XYZ_w[..., 1]

        # Степень адаптации D (либо вычисляется, либо полностью фиксируется = 1).
        if self.discount_illuminant:
            D = torch.ones_like(L_A)
        else:
            D = torch.clamp(_degree_of_adaptation(self.surround.F, L_A), 0.0, 1.0)

        # Параметры viewing conditions.
        n, F_L, N_bb, N_cb, z = _viewing_parameters(Y_b, Y_w, L_A)

        # Хроматическая адаптация для белой точки.
        D_RGB = D[..., None] * 100.0 / RGB_w + 1.0 - D[..., None]
        RGB_wc = D_RGB * RGB_w

        # Нелинейная компрессия белой точки.
        RGB_aw = f_e_forward(RGB_wc, F_L) + 0.1

        # Ахроматический отклик белой точки A_w.
        A_w = (2.0 * RGB_aw[..., 0] + RGB_aw[..., 1] + 0.05 * RGB_aw[..., 2] - 0.305) * N_bb

        # Step 1
        # Переводим входной стимул XYZ -> RGB.
        RGB = XYZ @ M16.T

        # Step 2
        # Применяем ту же хроматическую адаптацию к стимулу.
        RGB_c = D_RGB * RGB

        # Step 3
        # Нелинейная компрессия откликов колбочек.
        RGB_a = f_e_forward(RGB_c, F_L) + 0.1

        # Step 4
        # Оппонентные координаты a, b.
        a = RGB_a[..., 0] - 12.0 * RGB_a[..., 1] / 11.0 + RGB_a[..., 2] / 11.0
        b = (RGB_a[..., 0] + RGB_a[..., 1] - 2.0 * RGB_a[..., 2]) / 9.0

        # Угол тона h.
        h = _hue_angle(a, b)

        # Step 5
        # Эксцентриситет e_t.
        e_t = _eccentricity_factor(h)

        # Step 6
        # Ахроматический отклик стимула A.
        A = (2.0 * RGB_a[..., 0] + RGB_a[..., 1] + 0.05 * RGB_a[..., 2] - 0.305) * N_bb

        # Step 7
        # Lightness correlate J.
        J = 100.0 * torch.pow(torch.clamp(A / A_w, min=1e-12), self.surround.c * z)

        # Step 8
        # Brightness correlate Q.
        Q = (4.0 / self.surround.c) * torch.sqrt(J / 100.0) * (A_w + 4.0) * torch.pow(F_L, 0.25)

        # Step 9
        # Chroma C -> Colourfulness M -> Saturation s.
        t_num = (50000.0 / 13.0) * self.surround.N_c * N_cb * e_t * torch.sqrt(a * a + b * b)
        t_den = RGB_a[..., 0] + RGB_a[..., 1] + 21.0 / 20.0 * RGB_a[..., 2]
        t = t_num / torch.clamp(t_den, min=1e-12)
        alpha = torch.pow(torch.clamp(t, min=1e-12), 0.9) * torch.pow(1.64 - torch.pow(0.29, n), 0.73)
        C = alpha * torch.sqrt(J / 100.0)
        M = C * torch.pow(F_L, 0.25)
        s = 100.0 * torch.sqrt(torch.clamp(M / torch.clamp(Q, min=1e-12), min=0.0))

        return {"J": J, "C": C, "h": h, "s": s, "Q": Q, "M": M}
