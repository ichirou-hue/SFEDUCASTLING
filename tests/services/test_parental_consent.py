"""Тесты сервиса родительского согласия (методика, раздел 8)."""

from types import SimpleNamespace

import pytest

from backend.services.parental_consent import (
    apply_onboarding,
    is_restricted,
    needs_consent,
)


class FakeDb:
    """Заглушка AsyncSession: фиксирует вызов commit."""

    def __init__(self):
        self.commits = 0

    async def commit(self):
        self.commits += 1


def make_user(q7=None, parental_consent=None, parental_contact=None):
    return SimpleNamespace(
        q7=q7,
        parental_consent=parental_consent,
        parental_contact=parental_contact,
        onboarding=None,
    )


# --- needs_consent / is_restricted -------------------------------------


def test_u10_without_consent_needs_consent_and_restricted():
    # u10 без согласия -> needs_consent True и is_restricted True
    user = make_user(q7="u10", parental_consent=None)
    assert needs_consent(user) is True
    assert is_restricted(user) is True


def test_u10_with_consent_not_restricted():
    # u10 с granted=True -> оба False
    user = make_user(q7="u10", parental_consent=True)
    assert needs_consent(user) is False
    assert is_restricted(user) is False


def test_age17plus_never_needs_consent():
    # age17plus -> всегда False
    user = make_user(q7="age17plus", parental_consent=None)
    assert needs_consent(user) is False
    assert is_restricted(user) is False

    user_granted = make_user(q7="age17plus", parental_consent=True)
    assert needs_consent(user_granted) is False
    assert is_restricted(user_granted) is False


def test_age10_16_without_consent_needs_consent():
    # age10_16 без согласия -> True
    user = make_user(q7="age10_16", parental_consent=None)
    assert needs_consent(user) is True


def test_age10_16_without_consent_is_restricted():
    user = make_user(q7="age10_16", parental_consent=None)
    assert is_restricted(user) is True


def test_age10_16_with_consent_ok():
    user = make_user(q7="age10_16", parental_consent=True)
    assert needs_consent(user) is False
    assert is_restricted(user) is False


def test_q7_unknown_not_restricted():
    # неизвестный/пустой возраст — не ограничиваем
    user = make_user(q7=None, parental_consent=None)
    assert needs_consent(user) is False


def test_q7_from_onboarding_answers():
    # реальный пользователь: q7 лежит в user.onboarding["answers"]["q7"]
    user = SimpleNamespace(
        q7=None,
        parental_consent=None,
        parental_contact=None,
        onboarding={"answers": {"q7": "u10"}},
    )
    assert needs_consent(user) is True
    assert is_restricted(user) is True


# --- apply_onboarding ----------------------------------------------------


@pytest.mark.asyncio
async def test_apply_onboarding_writes_columns():
    user = make_user(q7="u10")
    db = FakeDb()
    payload = {"parental_consent": {"granted": True, "contact": "parent@example.com"}}
    await apply_onboarding(user, payload, db)

    assert user.parental_consent is True
    # Контакт берём из parental_consent.contact
    # (отдельного ключа parental_contact в payload нет)
    assert user.parental_contact == "parent@example.com"
    assert db.commits == 1


@pytest.mark.asyncio
async def test_apply_onboarding_without_parental_consent_field():
    # payload без parental_consent — не падает, колонки NULL
    user = make_user(q7="age17plus", parental_consent=True, parental_contact="x@y.z")
    db = FakeDb()
    payload = {"q1": "never", "q7": "age17plus"}
    await apply_onboarding(user, payload, db)

    assert user.parental_consent is None
    assert user.parental_contact is None
    assert db.commits == 1
