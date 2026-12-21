"""SQLAlchemy-модели SFEDUCASTLING.

Пакет собирает модели всех подсистем в одном месте для Alembic
и переиспользования в сервисах.
"""

from backend.models.admin_document import AdminDocument
from backend.models.ai_error import AiErrorEvent
from backend.models.audit_event import AuditEvent
from backend.models.chat_message import ChatMessage
from backend.models.dataset_move import DatasetMove
from backend.models.game import Game, GameMove
from backend.models.gigacoin_event import GigacoinEvent
from backend.models.level_test import LevelTest
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.training_attempt import TrainingAttempt
from backend.models.training_lesson import TrainingLesson
from backend.models.training_module import TrainingModule
from backend.models.training_review import TrainingReview
from backend.models.training_task import TrainingTask
from backend.models.user import RefreshToken, User
from backend.models.user_activity_day import UserActivityDay
from backend.models.user_cosmetic import UserCosmetic
from backend.models.user_chess_account import UserChessAccount
from backend.models.user_theme_difficulty import UserThemeDifficulty

__all__ = [
    "AdminDocument",
    "AiErrorEvent",
    "AuditEvent",
    "ChatMessage",
    "DatasetMove",
    "Game",
    "GameMove",
    "GigacoinEvent",
    "LevelTest",
    "PuzzleAttempt",
    "RefreshToken",
    "TrainingAttempt",
    "TrainingLesson",
    "TrainingModule",
    "TrainingReview",
    "TrainingTask",
    "User",
    "UserActivityDay",
    "UserCosmetic",
    "UserChessAccount",
    "UserThemeDifficulty",
]
