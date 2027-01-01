"""Запуск по расписанию вне ASGI, в том числе после простоя сервера."""
import asyncio

from backend.services.privacy import purge_due

if __name__ == "__main__":
    print("Удалено аккаунтов", asyncio.run(purge_due()))
