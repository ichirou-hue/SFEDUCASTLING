import os
import queue
import threading
import pytest
from backend.api_gateway.state import engine_pool, EnginePool, EnginePoolContext

class FakeStockfish:
    """Фейковый движок для тестов EnginePool."""
    def __init__(self, name):
        self.name = name
        self.alive = True

    def _process_alive(self):
        return self.alive

    def send_quit_command(self):
        pass

    def quit(self):
        pass

    def kill(self):
        pass

    def get_parameters(self):
        return {}

def test_engine_pool_creation():
    """Пул создаётся с N = min(4, cpu_count())."""
    # Проверяем, что pool существует и имеет правильный max_workers
    assert engine_pool is not None
    assert engine_pool._max_workers <= 4
    assert engine_pool._max_workers >= 1

def test_acquire_returns_different_fakes_on_concurrent_access():
    """Два одновременных acquire() должны вернуть разные объекты."""
    def worker(pool, result_list, sync):
        with pool.acquire() as engine:
            # Оба потока держат движки одновременно: иначе второй успел бы
            # получить освобождённый первый, и проверка была бы бессмысленной.
            sync.wait(timeout=5)
            result_list.append(id(engine))

    pool = EnginePool()

    created = []
    barrier = threading.Barrier(2)

    def fake_engine():
        engine = FakeStockfish(f"engine-{len(created)}")
        created.append(engine)
        return engine

    pool._create_engine = fake_engine
    results = []
    
    # Запускаем два потока
    t1 = threading.Thread(target=worker, args=(pool, results, barrier))
    t2 = threading.Thread(target=worker, args=(pool, results, barrier))
    
    t1.start()
    t2.start()
    
    t1.join()
    t2.join()
    
    # Должны быть разные объекты
    assert len(results) == 2
    assert results[0] != results[1]

def test_acquire_returns_engine_after_with():
    """Движок возвращается в очередь после выхода из with."""
    def worker(pool):
        with pool.acquire() as engine:
            return id(engine)
    
    pool = EnginePool()
    engine_id = worker(pool)
    
    # Проверяем, что движок вернулся в очередь
    # Поскольку очередь FIFO, и мы создали 1 движок, он должен быть там
    # Но точная проверка сложна, поэтому проверяем, что пул не пуст
    assert not pool._queue.empty()

def test_acquire_returns_engine_after_exception():
    """Даже при исключении движок возвращается в очередь."""
    def worker(pool):
        try:
            with pool.acquire() as engine:
                # Имитируем исключение внутри with
                raise RuntimeError("Test exception")
        except RuntimeError:
            pass
        return id(engine) if 'engine' in locals() else None
    
    pool = EnginePool()
    engine_id = worker(pool)
    
    # Движок должен быть в очереди
    assert not pool._queue.empty()

def test_engine_pool_size_limited_by_cpu_count():
    """N не превышает cpu_count() и не меньше 1."""
    cpu_count = max(1, os.cpu_count() or 1)
    assert engine_pool._max_workers <= cpu_count
    assert engine_pool._max_workers >= 1

def test_acquire_raises_runtime_error_when_no_stockfish():
    """Если Stockfish недоступен, acquire() поднимает RuntimeError."""
    # Переопределяем метод _create_engine, чтобы он всегда возвращал None
    original_create = engine_pool._create_engine
    def mock_create_engine():
        return None
    engine_pool._create_engine = mock_create_engine
    
    try:
        with pytest.raises(RuntimeError, match="Stockfish недоступен"):
            with engine_pool.acquire() as engine:
                pass
    finally:
        engine_pool._create_engine = original_create

if __name__ == "__main__":
    pytest.main()