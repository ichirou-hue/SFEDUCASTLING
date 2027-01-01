"""SQLAlchemy-модели SFEDUCASTLING.

Пакет собирает модели всех подсистем в одном месте для Alembic
и переиспользования в сервисах.
"""

from backend.models.admin_document import AdminDocument
from backend.models.ai_error import AiErrorEvent
from backend.models.audit_event import AuditEvent
from backend.models.band_tournament import BandTournament
from backend.models.chat_message import ChatMessage
from backend.models.dataset_move import DatasetMove
from backend.models.game import Game, GameMove
from backend.models.game_hint import GameHint
from backend.models.game_mistake import GameMistake, GameMistakeAttempt
from backend.models.game_review import GameReview
from backend.models.gigacoin_event import GigacoinEvent
from backend.models.level_test import LevelTest
from backend.models.registration import PendingRegistration, RegistrationConsent
from backend.models.privacy import AvatarCleanup, PrivacyCode
from backend.models.puzzle_attempt import PuzzleAttempt
from backend.models.rating_history import RatingHistory
from backend.models.skill_metrics import UserPhaseHistory, UserPhaseMetric, UserTopicMetric
from backend.models.tournament_match import TournamentMatch
from backend.models.training_attempt import TrainingAttempt
from backend.models.training_lesson import TrainingLesson
from backend.models.training_module import TrainingModule
from backend.models.training_review import TrainingReview
from backend.models.training_task import TrainingTask
from backend.models.user import RefreshToken, User
from backend.models.user_achievement import UserAchievement
from backend.models.user_activity_day import UserActivityDay
from backend.models.user_chess_account import UserChessAccount
from backend.models.user_cosmetic import UserCosmetic
from backend.models.user_theme_difficulty import UserThemeDifficulty
from backend.models.vision_job import VisionJob

__all__ = [
    "AvatarCleanup",
    "PendingRegistration",
    "RegistrationConsent",
    "PrivacyCode",
    "AdminDocument",
    "AiErrorEvent",
    "AuditEvent",
    "BandTournament",
    "ChatMessage",
    "DatasetMove",
    "Game",
    "GameHint",
    "GameMove",
    "GameReview",
    "GameMistake",
    "GameMistakeAttempt",
    "GigacoinEvent",
    "LevelTest",
    "PuzzleAttempt",
    "RefreshToken",
    "RatingHistory",
    "TournamentMatch",
    "TrainingAttempt",
    "TrainingLesson",
    "TrainingModule",
    "TrainingReview",
    "TrainingTask",
    "User",
    "UserAchievement",
    "UserActivityDay",
    "UserCosmetic",
    "UserChessAccount",
    "UserPhaseHistory",
    "UserPhaseMetric",
    "UserTopicMetric",
    "UserThemeDifficulty",
    "VisionJob",
]
