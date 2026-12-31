from langchain.tools import tool

from src.prediction.diagnose import diagnose
from src.rag.search import recommend
from src.voice.report import listen, extract


@tool
def diagnostic(sensors: dict) -> dict:
    """Score a complete sensor snapshot."""
    return diagnose(sensors)


@tool
def technician(audio: bytes, note: str) -> dict:
    """Parse an audio recording or technician note."""
    return listen(audio) if audio else extract(note)


@tool
def maintenance(query: str, semantic: bool, generate: bool) -> dict:
    """Retrieve inspection guidance for reported equipment."""
    return recommend(query, semantic, generate)


def run(sensors=None, audio=b"", note="", guidance=True, semantic=False, generate=False):
    """One deterministic agent. The request consists of supplied inputs and guidance intent."""
    report = {"sensors": sensors, "note": note, "errors": []}

    def invoke(name, action, **inputs):
        try:
            report[name] = action.invoke(inputs)
        except Exception as exc:
            report["errors"].append(f"{name} unavailable ({type(exc).__name__}). "
                                    "Check inputs and local model installation.")

    if sensors:
        invoke("diagnosis", diagnostic, sensors=sensors)
    if audio or note.strip():
        invoke("technician", technician, audio=audio, note=note)
    if guidance:
        transcript = report.get("technician", {}).get("transcript", "") if audio else ""
        invoke("maintenance", maintenance, query=(note + " " + transcript).strip(),
               semantic=semantic, generate=generate)
    return report
