"""Шкала одинакова для этапов и тем. Источники измерений у них разные."""
MIN_ATTEMPTS = 5
MIN_PHASE_MOVES = 5
MIN_PHASE_GAMES = 2
WEAK = {"very_weak", "weak"}
STRONG = {"strong", "very_strong"}


def strength(percent, enough):
    if not enough or percent is None:
        return "insufficient"
    for upper, level in ((50, "very_weak"), (65, "weak"), (80, "average"), (90, "strong")):
        if percent < upper:
            return level
    return "very_strong"
