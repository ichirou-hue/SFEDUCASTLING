import queue
import threading
import os
import sys
from typing import Optional, List

# Добавляем EnginePool после существующих функций, но до глобальных переменных
# Импортируем Stockfish для проверки наличия бинарника

class EnginePool:
    """Пул экземпляров Stockfish с N рабочими движками.

    N = min(4, os.cpu_count() or 1)
    Использует queue.Queue для ленивого создания и потокобезопасного доступа.
    Метод acquire() возвращает контекстный менеджер, который:
    - берёт движок из очереди (создаёт, если нужно)
    - гарантирует, что движок жив (перезапускает, если мёртв)
    - возвращает экземпляр в очередь после выхода из with
    При исключении в with движок всё равно возвращается в очередь.
    При отсутствии Stockfish в системе acquire() поднимает RuntimeError.
    """

    def __init__(self, max_workers: Optional[int] = None):
        self._queue = queue.Queue()
        self._max_workers = max_workers or min(4, os.cpu_count() or 1)
        self._lock = threading.RLock()
        self._initialized = False
        self._load_workers()

    def _load_workers(self):
        """Создаёт max_workers экземпляров Stockfish (lazy loading)."""
        with self._lock:
            if self._initialized:
                return
            for _ in range(self._max_workers):
                try:
                    # Попытка получить движок из queue, если пустой - создаём
                    if self._queue.empty():
                        engine = self._create_engine()
                        if engine:
                            self._queue.put(engine)
                except Exception as e:
                    # Если не удалось создать движок - пробрасываем ошибку при acquire()
                    raise RuntimeError(f"Не удалось создать Stockfish: {e}") from e
            self._initialized = True

    def _create_engine(self) -> Optional[object]:
        """Создаёт и возвращает новый экземпляр Stockfish или None."""
        try:
            from stockfish import Stockfish
            path = self._get_stockfish_path()
            if not path or not os.path.exists(path):
                return None
            return Stockfish(
                path=path,
                depth=18,
                parameters={
                    "UCI_LimitStrength": False,
                    "Skill Level": 20,
                    "Threads": 1,
                    "Hash": 128,
                    "MultiPV": 1,
                },
            )
        except Exception as e:
            print(f"[EnginePool] Ошибка при создании Stockfish: {e}")
            return None

    def _get_stockfish_path(self) -> str:
        """Возвращает путь к Stockfish (аналогично ModelManager._stockfish_path)."""
        from backend.config.settings import settings
        candidates = []

        configured = getattr(settings, 'models', None)
        if hasattr(configured, 'stockfish_path') and configured.stockfish_path:
            candidates.append(
                os.path.abspath(
                    os.path.expanduser(str(configured.stockfish_path))
                )
            )

        which_path = __import__('shutil').which("stockfish")
        if which_path:
            candidates.append(os.path.abspath(which_path))

        repo_root = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "..")
        )
        candidates.append(
            os.path.join(repo_root, "stockfish_engine", "stockfish")
        )
        candidates.append(
            os.path.join(repo_root, "stockfish_engine", "stockfish.exe")
        )

        for path in candidates:
            if path and os.path.exists(path):
                return path

        return candidates[-2] if len(candidates) >= 2 else ""

    def acquire(self) -> "EnginePoolContext":
        """Возвращает контекстный менеджер с движком из пула."""
        return EnginePoolContext(self)

    def _put_engine(self, engine: Optional[object]):
        """Помещает движок обратно в очередь (если не None)."""
        if engine is not None:
            self._queue.put(engine)

    def health_check(self) -> bool:
        """Проверяет, доступен ли Stockfish (для health endpoint)."""
        try:
            path = self._get_stockfish_path()
            if not path or not os.path.exists(path):
                return False
            from stockfish import Stockfish
            engine = Stockfish(path=path, depth=1)
            return self._process_alive(engine)
        except Exception:
            return False

    def _process_alive(self, engine) -> bool:
        """Проверяет, жив ли процесс Stockfish."""
        if engine is None:
            return False
        try:
            process = getattr(engine, "_stockfish", None)
            if process is None:
                return True  # Некоторые версии python-stockfish не предоставляют процесс
            poll = getattr(process, "poll", None)
            if callable(poll):
                return poll() is None
            return True
        except Exception:
            return False


class EnginePoolContext:
    """Контекстный менеджер для EnginePool.

    Используется с with pool.acquire() as engine: ...
    Гарантирует возврат движка в очередь после выхода из блока.
    """

    def __init__(self, pool: EnginePool):
        self.pool = pool
        self.engine: Optional[object] = None

    def __enter__(self):
        try:
            self.engine = self.pool._queue.get(timeout=5)
            # Проверяем, жив ли движок, если нет - пытаемся перезапустить
            if self.engine is not None and not self.pool._process_alive(self.engine):
                print("[EnginePool] Движок мёртв, пытаемся перезапустить...")
                self.pool._kill_engine(self.engine)
                self.engine = self.pool._create_engine()
                if self.engine is None:
                    raise RuntimeError("Не удалось перезапустить Stockfish")
        except queue.Empty:
            raise RuntimeError("Stockfish недоступен (пул пуст)")
        return self.engine

    def __exit__(self, exc_type, exc_val, exc_tb):
        # Всегда возвращаем движок в очередь, даже если было исключение
        self.pool._put_engine(self.engine)
        return False  # Не подавливаем исключения


# Глобальный пул, инициализируется при первом импорте
engine_pool = EnginePool()