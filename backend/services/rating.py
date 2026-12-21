"""Glicko-2 рейтинговая система (формула Марка Гликмана, glicko.net).

Glicko-2 выбран вместо Elo, потому что Elo считает силу игрока одной
точкой и не учитывает неопределённость оценки. На малых выборках
(десятки партий у новичка) Elo даёт шумные скачки: одну победу можно
«раскрутить» до нереалистичного рейтинга. Glicko-2 хранит рейтинг
вместе с rd (Rating Deviation): чем меньше rd, тем увереннее система
в рейтинге и тем медленнее он меняется. Это стабильно при малом
числе игр и честно отражает неопределённость новичков.

Реализация следует оригинальной статье Гликмана (шаги 1-8):
http://www.glicko.net/glicko/glicko2.pdf
"""

from __future__ import annotations

import math
from collections import namedtuple

# Константы Glicko-2 по спецификации Гликмана.
TAU = 0.5            # ограничивает рост неопределённости rd со временем
EPSILON = 0.000001   # точность итерационного решения (шаг 5.2/5.3 статьи)
SCALE = 173.7178     # перевод между шкалой Glicko-2 и привычной шкалой Elo

# Начальные значения для нового игрока.
INITIAL_RATING = 1500
INITIAL_RD = 350
MIN_RD = 50

Rating = namedtuple("Rating", ["rating", "rd"], defaults=[INITIAL_RATING, INITIAL_RD])


def g(phi: float) -> float:
    """g(phi): вес оппонента — чем выше его неопределённость, тем слабее влияние."""
    return 1.0 / math.sqrt(1.0 + 3.0 * phi * phi / (math.pi * math.pi))


def e(mu: float, mu_j: float, phi_j: float) -> float:
    """Ожидаемый счёт игрока mu против оппонента (mu_j, phi_j)."""
    return 1.0 / (1.0 + math.exp(-g(phi_j) * (mu - mu_j)))


def update(own: Rating, opponents: list[Rating], scores: list[float]) -> Rating:
    """Обновить рейтинг игрока по списку партий (шаги 1-8 статьи Glickman).

    Args:
        own: текущий рейтинг игрока (шкала Elo).
        opponents: рейтинги оппонентов, длина равна длине scores.
        scores: результаты: 1 победа, 0.5 ничья, 0 поражение.

    Returns:
        Новый Rating игрока (шкала Elo, rd не ниже MIN_RD).
    """
    if len(opponents) != len(scores):
        raise ValueError("opponents and scores must have the same length")

    # Шаг 2: перевод всех величин на внутреннюю шкалу Glicko-2.
    mu = (own.rating - 1500.0) / SCALE
    phi = own.rd / SCALE
    mus = [(op.rating - 1500.0) / SCALE for op in opponents]
    phis = [op.rd / SCALE for op in opponents]

    # Шаг 3: v — estimated variance of the player's rating based on game outcomes.
    v_inv = 0.0
    es: list[float] = []
    gs = [g(p) for p in phis]
    for j in range(len(mus)):
        e_j = e(mu, mus[j], phis[j])
        es.append(e_j)
        v_inv += gs[j] * gs[j] * e_j * (1.0 - e_j)
    v = 1.0 / v_inv

    # Шаг 4: delta — estimated improvement in rating.
    delta = v * sum(gs[j] * (scores[j] - es[j]) for j in range(len(mus)))

    # Шаг 5: новое phi' через решение уравнения f(x) = 0 (процедура Illinois).
    a = math.log(phi * phi)

    def f(x: float) -> float:
        ex = math.exp(x)
        d = phi * phi + v + ex
        return ex * (delta * delta - phi * phi - v - ex) / (2.0 * d * d) - (x - a) / (TAU * TAU)

    # 5.2: начальные границы A и B.
    if delta * delta > phi * phi + v:
        big_a = a
        big_b = math.log(delta * delta - phi * phi - v)
    else:
        big_a = a
        k = 1
        while f(a - k * TAU) < 0.0:
            k += 1
        big_b = a - k * TAU

    # 5.3: итерации до сходимости.
    fa = f(big_a)
    fb = f(big_b)
    while abs(big_b - big_a) > EPSILON:
        big_c = big_a + (big_a - big_b) * fa / (fb - fa)
        fc = f(big_c)
        if fc * fb < 0.0:
            big_a = big_b
            fa = fb
        else:
            fa = fa / 2.0
        big_b = big_c
        fb = fc
    phi_star = math.exp(big_a / 2.0)

    # Шаг 6: новое phi'.
    phi_new = 1.0 / math.sqrt(1.0 / (phi_star * phi_star) + 1.0 / v)

    # Шаг 7: новое mu'.
    mu_new = mu + phi_new * phi_new * sum(gs[j] * (scores[j] - es[j]) for j in range(len(mus)))

    # Шаг 8: обратный перевод на шкалу Elo.
    new_rating = mu_new * SCALE + 1500.0
    new_rd = phi_new * SCALE

    if new_rd < MIN_RD:
        new_rd = MIN_RD

    return Rating(round(new_rating), round(new_rd, 1))
