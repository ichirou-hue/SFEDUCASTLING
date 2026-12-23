"""Endpoint'ы компьютерного зрения: распознавание доски через LLaVA."""

from backend.api_gateway.rate_limit import limiter
from fastapi import Request, Response, APIRouter, Depends, File, UploadFile

from backend.api_gateway import state
from backend.api_gateway.dependecies import get_current_admin
from backend.api_gateway.upload_security import (
    IMAGE_MAX_BYTES,
    stream_upload_to_temp,
    validate_image_file,
)
from backend.models.user import User
from backend.services.ai_error_log import record_ai_error

router = APIRouter(tags=["vision"])


from backend.api_gateway.usage import quota
from fastapi import Depends as UsageDepends

@router.post("/api/analyze-image", dependencies=[UsageDepends(quota("vision"))])
@limiter.limit("10/minute")
async def analyze_image(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    _actor: User = Depends(get_current_admin),
):
    """Распознаёт доску из проверенного PNG/JPEG/BMP/WebP (до 10 МиБ)."""
    path, _size, prefix = await stream_upload_to_temp(
        file, max_bytes=IMAGE_MAX_BYTES, suffix=".upload",
    )
    try:
        actual_ext = validate_image_file(path, filename=file.filename, prefix=prefix)
        # The model is initialized only after content validation.
        if state.llava_model is None and not state.load_llava():
            record_ai_error(
                component="vision",
                provider="llava",
                category="model_unavailable",
                message="LLaVA не загружена. Проверьте transformers, torch и pillow.",
                endpoint="/api/analyze-image",
                user_id=_actor.id,
            )
            return {"error": "LLaVA не загружена. Проверьте transformers, torch и pillow.",
                    "hint": "pip install transformers torch pillow"}
        # Some image readers require a filename suffix. The content was
        # already verified, so create a correctly suffixed private temp file.
        verified_path = path.with_suffix(actual_ext)
        try:
            path.replace(verified_path)
            path = verified_path
            fen = state.extract_fen_from_image(str(path))
        finally:
            if verified_path.exists():
                verified_path.unlink(missing_ok=True)
        if isinstance(fen, str) and fen.startswith("ERROR"):
            record_ai_error(
                component="vision",
                provider="llava",
                message=fen.replace("ERROR: ", "") or "LLaVA не распознала позицию",
                endpoint="/api/analyze-image",
                user_id=_actor.id,
            )
            return {"error": fen.replace("ERROR: ", ""), "fen": None}
        return {"fen": fen, "message": "Позиция распознана!"}
    finally:
        path.unlink(missing_ok=True)
