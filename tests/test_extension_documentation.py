from pathlib import Path


def test_context_documents_extension_vocabulary_and_steps():
    context = Path(__file__).resolve().parents[1] / "CONTEXT.md"

    assert context.exists()
    text = context.read_text(encoding="utf-8")

    for term in [
        "Endpoint",
        "Model Backend",
        "Model Config Block",
        "Attack Method",
        "Defense Module",
        "Judge Module",
    ]:
        assert f"**{term}**" in text

    for extension in [
        "Add an Attack Method",
        "Add a Defense Module",
        "Add a Judge Module",
        "Add an LLM Backend",
    ]:
        assert extension in text

    assert "LLMSTP-UI Compatibility Contract" in text
    assert "results.json" in text
    assert "LLMSTP_EVENT " in text
