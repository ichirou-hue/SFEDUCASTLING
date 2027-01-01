"""Тесты модуля state.py: ModelManager, загрузка моделей, fallback-поведение."""

import ast
import os
import json
from pathlib import Path
from unittest.mock import patch, MagicMock
import pytest

from backend.api_gateway import state

# Исходник UCI wrapper из сабмодуля: флаги запуска сверяем с его argparse.
MAIA3_UCI_SOURCE = (
    Path(__file__).resolve().parents[1] / "maia3" / "maia3" / "uci.py"
)


def _declared_uci_flags() -> set[str]:
    """Длинные флаги из ``add_argument`` в maia3/uci.py.

    Разбор исходника, а не импорт: ``maia3.uci`` импортирует torch, которого
    в CI нет (requirements-ci.txt ставится без ML-зависимостей).
    """
    tree = ast.parse(MAIA3_UCI_SOURCE.read_text(encoding="utf-8"))
    flags: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if not (isinstance(func, ast.Attribute) and func.attr == "add_argument"):
            continue
        for arg in node.args:
            if (
                isinstance(arg, ast.Constant)
                and isinstance(arg.value, str)
                and arg.value.startswith("--")
            ):
                flags.add(arg.value)
    return flags


@pytest.fixture(autouse=True)
def reset_manager():
    """Сбрасывает ModelManager перед каждым тестом."""
    state.manager._stockfish = None
    state.manager._stockfish_loaded = False


# --- ModelManager: Stockfish ---

class TestModelManagerStockfish:
    def test_get_stockfish_without_binary(self):
        with patch.object(state.manager, "_load_stockfish"):
            result = state.manager.get_stockfish()
        assert result is None

    def test_get_stockfish_twice(self):
        mock = MagicMock()
        # Новый state.py проверяет живость процесса через
        # engine._stockfish.poll(): None = процесс жив.
        mock._stockfish.poll.return_value = None
        state.manager._stockfish = mock

        first = state.manager.get_stockfish()
        second = state.manager.get_stockfish()

        assert first is mock
        assert second is mock

    def test_get_stockfish_load_called_once(self):
        def side_effect():
            engine = MagicMock()
            # Процесс «жив», чтобы не сработал авто-рестарт.
            engine._stockfish.poll.return_value = None
            state.manager._stockfish = engine

        with patch.object(state.manager, "_load_stockfish",
                          side_effect=side_effect) as mock_load:
            state.manager.get_stockfish()
            state.manager.get_stockfish()

        mock_load.assert_called_once()

    def test_ensure_stockfish_not_loaded(self):
        with patch("backend.api_gateway.state.manager._load_stockfish"):
            result = state.ensure_stockfish()
            assert result is None

    def test_ensure_stockfish_already_loaded(self):
        mock = MagicMock()
        # Процесс «жив» - ensure должен вернуть тот же экземпляр.
        mock._stockfish.poll.return_value = None
        state.manager._stockfish = mock

        result = state.ensure_stockfish()

        assert result is mock


class TestBackwardCompatLoadStockfish:
    def test_load_without_binary(self):
        with patch.object(state.manager, "_load_stockfish"):
            result = state.load_stockfish()
        assert result is False

    def test_load_twice(self):
        mock = MagicMock()
        mock._stockfish.poll.return_value = None
        state.manager._stockfish = mock

        result = state.load_stockfish()

        assert result is True


# --- Загрузка LLaVA ---

class TestLoadLlava:
    def test_load_without_transformers(self, tmp_path, monkeypatch):
        from backend.config.settings import settings
        monkeypatch.setattr(settings.models, "llava_model_path", tmp_path)
        monkeypatch.setattr(state, "llava_model", None)
        with patch("backend.services.llava_local.load", side_effect=ImportError):
            assert state.load_llava() is False
        assert state.llava_model is None

    def test_load_twice(self, tmp_path, monkeypatch):
        from backend.config.settings import settings
        monkeypatch.setattr(settings.models, "llava_model_path", tmp_path)
        monkeypatch.setattr(state, "llava_model", None)
        with patch("backend.services.llava_local.load") as loader:
            assert state.load_llava() is True
            assert state.load_llava() is True
            loader.assert_called_once_with(tmp_path)
            assert state.llava_model is loader.return_value


# --- Загрузка базы знаний ---

class TestLoadKnowledge:
    def test_load_without_file(self, tmp_path):
        original_path = state.KNOWLEDGE_PATH
        state.KNOWLEDGE_PATH = str(tmp_path / "missing.json")
        state.knowledge_base = None
        result = state.load_knowledge()
        assert result is False
        assert state.knowledge_base is None
        state.KNOWLEDGE_PATH = original_path

    def test_load_with_file(self, tmp_path):
        openings = {"openings": [{"name": "Italian Game", "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"}]}
        knowledge_dir = os.path.join(os.path.dirname(state.KNOWLEDGE_PATH), "..", "knowledge")
        os.makedirs(knowledge_dir, exist_ok=True)
        original_path = state.KNOWLEDGE_PATH
        test_path = tmp_path / "openings.json"
        with open(test_path, "w", encoding="utf-8") as f:
            json.dump(openings, f)

        state.KNOWLEDGE_PATH = str(test_path)
        result = state.load_knowledge()
        assert result is True
        assert state.knowledge_base is not None
        assert len(state.knowledge_base["openings"]) == 1
        state.knowledge_base = None
        state.KNOWLEDGE_PATH = original_path


# --- Maia3: запуск и перезапуск движка ---

class TestMaia3Checkpoint:
    """Maia3 при каждом старте ходит в HF Hub за чекпоинтом.

    Если файл уже скачан, сеть не нужна: движок запускается с
    --local-files-only, иначе на медленной сети старт растягивается на
    минуты, а ходы Maia3 всё это время стоят в очереди.
    """

    def test_cached_checkpoint_enables_offline_start(self):
        calls = []

        def resolve_path(spec, *, local_files_only=False):
            calls.append(local_files_only)
            return "C:/cache/maia3-5m.pt"

        cached = state._checkpoint_cached(
            "maia3-5m", lambda name: object(), resolve_path
        )

        assert cached is True
        assert calls == [True]

    def test_missing_checkpoint_allows_download(self):
        def resolve_path(spec, *, local_files_only=False):
            raise RuntimeError("not cached")

        assert (
            state._checkpoint_cached(
                "maia3-5m", lambda name: object(), resolve_path
            )
            is False
        )

    def test_unknown_model_does_not_break_startup(self):
        def resolve_spec(name):
            raise RuntimeError("unknown model")

        assert (
            state._checkpoint_cached(
                "nope", resolve_spec, lambda spec, **kwargs: "x"
            )
            is False
        )

    def test_maia3_speed_arguments_are_supported_by_uci_wrapper(self):
        """Флаги, с которыми мы запускаем Maia3, объявлены в UCI wrapper.

        Импортировать ``maia3.uci`` здесь нельзя: пакет тянет torch, а CI
        ставит только requirements-ci.txt (без torch и без ``pip install -e
        maia3``). Поэтому флаги wrapper читаем из исходника: проверяем ровно
        контракт «каждый наш флаг wrapper знает», а не поведение библиотеки.
        """
        if not MAIA3_UCI_SOURCE.is_file():
            pytest.skip("сабмодуль maia3 не инициализирован")

        declared = _declared_uci_flags()
        # --local-files-only добавляется в get_maia3 при закэшированном
        # чекпоинте, поэтому проверяем и его.
        used = [
            *state._maia3_base_args(),
            *state.MAIA3_SPEED_FLAGS,
            "--local-files-only",
        ]
        flags = [item for item in used if item.startswith("--")]
        assert flags, "список флагов запуска пуст"

        missing = [flag for flag in flags if flag not in declared]
        assert not missing, (
            f"UCI wrapper Maia3 не знает флаги запуска: {missing}. "
            "Незнакомый флаг завершает процесс с кодом 2, и движок не стартует."
        )


class TestResetMaia3:
    def test_reset_quits_and_closes_engine(self):
        engine = MagicMock()
        state._maia3_engine = engine

        state.reset_maia3()

        # close() закрывает транспорт сразу: зависший процесс получает
        # EOF на stdin, а не остаётся висеть после таймаута quit().
        engine.quit.assert_called_once()
        engine.close.assert_called_once()
        assert state._maia3_engine is None

    def test_reset_survives_broken_engine(self):
        engine = MagicMock()
        engine.quit.side_effect = RuntimeError("dead")
        engine.close.side_effect = RuntimeError("dead")
        state._maia3_engine = engine

        state.reset_maia3()

        assert state._maia3_engine is None


# --- extract_fen_from_image ---

class TestExtractFenFromImage:
    def test_without_llava(self):
        state.llava_model = None
        with patch("backend.api_gateway.state.load_llava", return_value=False):
            result = state.extract_fen_from_image("fake.jpg")
            assert result.startswith("ERROR:")

    def test_file_not_found(self):
        state.llava_model = MagicMock()
        with patch("backend.api_gateway.state.load_llava", return_value=True):
            result = state.extract_fen_from_image("nonexistent.png")
            assert "ERROR" in result.upper()

