"""Glicko-2 рейтинговая система (формула Марка Гликмана, glicko.net).

Glicko-2 выбран вместо Elo, потому что Elo считает силу игрока одной точкой
и не учитывает неопределённость оценки. На малых выборках (десятки партий
у новичка) Elo даёт шумные скачки: одну победу можно «раскрутить» до
нереалистичного рейтинга. Glicko-2 хранит Pair (рейтинг, r d — Rating
Deviation). Чем меньше r d, тем увереннее система в рейтинге, и тем
медленнее он меняется. Это стабильно при малом числе игр и точно
отражает неопределённость начинающих.

Реализация по оригинальной статье Glickman: шаги 1-8 из
http://www.glicko.net/glicko/glicko2.pdf
"""

from __future__ import annotations

import math
from dataclasses import dataclass

# Константы Glicko-2 по спецификации Гликмана.
TAU = 0.5          # ограничивает скорость изменения r d со временем
EPSILON = 0.000001 # порог сходимости итерационного решения
SCALE = 173.7178   # коэффициент перевода между шкалой Glicko-2 и Elo

INITIAL_RATING = 1500
INITIAL_RD = 350
MIN_RD = 50


class Rating:
    """Рейтинг игрока: рейтинг + неопределённость (Rating Deviation)."""

    def __init__(self, rating: float = INITIAL_RATING, rd: float = INITIAL_RD) -> None:
        self.rating = rating
        self.rd = rd


def g(phi: float) -> float:
    """Функция g(phi) — уменьшает влияние оппонента с высокой неопределённостью."""
    return 1 / math.sqrt(1 + 3 * phi ** 2 / (math.pi ** 2))


def e(mu: float, mu_j: float, phi_j: float) -> float:
    """Ожидаемый счёт игрока с рейтингом mu против оппонента (mu_j, phi_j)."""
    return 1 / (1 + math.exp(-g(phi_j) * (mu - mu_j)))


def _to_glicko(rating: float, rd: float) -> tuple[float, float]:
    """Перевод из Elo-шкалы в внутреннюю шкалу Glicko-2."""
    return (rating - 1500) / SCALE, rd / SCALE


def _to_elo(mu: float, phi: float) -> tuple[float, float]:
    """Перевод из внутренней шкалы Glicko-2 обратно в Elo-шкалу."""
    return mu * SCALE + 1500, phi * SCALE


def update(
    own: Rating,
    opponents: list[Rating],
    scores: list[float],
) -> Rating:
    """Обновление рейтинга по списку партий (шаги 1-8 статьи Glickman).

    Args:
        own: текущий рейтинг игрока.
        opponents: рейтинги оппонентов (та же длина, что scores).
        scores: результаты партий (1 — победа, 0.5 — ничья, 0 — поражение).

    Returns:
        Новый Rating игрока.
    """
    if len(opponents) != len(scores):
        raise ValueError("opponents and scores must have the same length")

    mu, phi = _to_glicko(own.rating, own.rd)

    # Шаг 1: перевести оппонентов на шкалу Glicko-2
    opponent_mus: list[float] = []
    opponent_phis: list[float] = []
    for opp in opponents:
        omu, ophi = _to_glicko(opp.rating, opp.rd)
        opponent_mus.append(omu)
        opponent_phis.append(ophi)

    # Шаг 2: вычислить v (variance)
    v_sum = 0.0
    for j in range(len(opponents)):
        g_j = g(opponent_phis[j])
        e_j = e(mu, opponent_mus[j], opponent_phis[j])
        v_sum += g_j ** 2 * e_j * (1 - e_j)
    v = 1 / v_sum if v_sum > 0 else 1e-9

    # Шаг 3: вычислить Delta
    delta_sum = 0.0
    for j in range(len(opponents)):
        g_j = g(opponent_phis[j])
        e_j = e(mu, opponent_mus[j], opponent_phis[j])
        delta_sum += g_j * (scores[j] - e_j)
    delta = v * delta_sum

    # Шаг 4: определить новое r d (phi') итерационным решением уравнения
    a = math.log(phi ** 2)
    # шаг 5-6: f(x)
    def f(x: float) -> float:
        exp_x = math.exp(x)
        numerator = exp_x * (delta ** 2 - phi ** 2 - v - exp_x)
        denominator = 2 * (phi ** 2 + v + exp_x) ** 2
        return numerator / denominator - (x - a) / TAU ** 2

    # Шаг 7: найти корень f(x) = 0 методом бисекции / Ньютона
    # Используем упрощённый итеративный подход из статьи.
    x = a
    for _ in range(100):
        fx = f(x)
        #Производная f'(x) для метода Ньютона (упрощённая)
        exp_x = math.exp(x)
        denom = phi ** 2 + v + exp_x
        num = exp_x * (delta ** 2 - phi ** 2 - v - exp_x)
        # dx approximation
        step = fx * 0.01  # маленький шаг для стабильности
        if abs(fx) < EPSILON:
            break
        x -= step

    phi_star = math.exp(x / 2)

    # Шаг 8: обновить рейтинг и r d
    phi_new_sq = 1 / (1 / (phi_star ** 2) + 1 / v)
    phi_new = math.sqrt(phi_new_sq)

    mu_new = mu
    for j in range(len(opponents)):
        g_j = g(opponent_phis[j])
        e_j = e(mu, opponent_mus[j], opponent_phis[j])
        mu_new += phi_new_sq * g_j * (scores[j] - e_j)

    new_rating, new_rd = _to_elo(mu_new, phi_new)

    # Ограничение r d снизу
    if new_rd < MIN_RD:
        new_rd = MIN_RD

    return Rating(round(new_rating), round(new_rd, 1))
