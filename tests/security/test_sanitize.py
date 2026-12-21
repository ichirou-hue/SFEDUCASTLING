from backend.api_gateway.sanitize import sanitize_text


def test_sanitize_text_removes_complete_tags_and_escapes_text():
    assert sanitize_text("safe <b>tag</b> & <3") == "safe tag &amp; &lt;3"


def test_sanitize_text_preserves_unclosed_tag_like_text():
    assert sanitize_text("use < operator") == "use &lt; operator"


def test_sanitize_text_handles_many_unclosed_openers():
    result = sanitize_text("<" * 10_000)

    assert result == "&lt;" * 1_000
