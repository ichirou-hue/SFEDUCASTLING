"""Явные поля взрослой регистрации для интеграционных тестов со штатным PDF."""
import hashlib
from pathlib import Path
from uuid import uuid4

PDF = Path(__file__).resolve().parents[1] / "frontend/public/documents/02_Soglasie_na_obrabotku_PD.pdf"
VERSION = hashlib.sha256(PDF.read_bytes()).hexdigest()


def adult(data):
    return {"age": 20, "email": f"{uuid4().hex}@example.org", "personal": True,
            "document_version": VERSION, **data}


def activate_adult(client, data):
    """Реальные маршруты регистрации и подтверждения, письма остаются в тесте."""
    import os
    from unittest.mock import patch
    from backend.services import privacy_mail

    fields = adult(data)
    with (patch.dict(os.environ, REGISTRATION_PUBLIC_URL="https://chess.example"),
          patch.object(privacy_mail, "configured", return_value=True),
          patch.object(privacy_mail, "send_message") as mailbox):
        pending = client.post("/api/auth/register", json=fields)
        assert pending.status_code == 202, pending.text
        assert "access_token" not in pending.json()
        assert mailbox.call_count == 1
        address, _, text = mailbox.call_args.args
        assert address == fields["email"]
        token = text.split("/confirm-registration#", 1)[1].split()[0]
        confirmed = client.post("/api/auth/confirm-registration", json={"token": token})
        assert confirmed.status_code == 200, confirmed.text
        assert confirmed.json()["status"] == "activated"
        return confirmed


def register_and_login(client, data):
    activate_adult(client, data)
    return client.post("/api/auth/login", json={"login": data["login"], "password": data["password"]})
