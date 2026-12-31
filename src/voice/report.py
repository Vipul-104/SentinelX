import re
from functools import lru_cache
from io import BytesIO

COMPONENTS = "motor bearing pump gearbox belt fan crane chain drum cable cord plug gear shaft".split()
SYMPTOMS = ("noise vibration vibrating overheating hot leaking leak grinding rattling "
            "worn wear cracked damaged loose twisted frayed smoke stalled").split()


@lru_cache(maxsize=1)
def language():
    import spacy
    nlp = spacy.blank("en")
    nlp.add_pipe("sentencizer")
    ruler = nlp.add_pipe("entity_ruler")
    for label, words in [("component", COMPONENTS), ("symptom", SYMPTOMS)]:
        ruler.add_patterns([{"label": label, "pattern": [{"LOWER": word}]}
                            for word in words])
    return nlp


def extract(text):
    doc = language()(text)
    match = re.search(r"\b(?:machine|unit|asset)\s*(?:id\s*)?[:# ]*([a-z]{0,5}[- ]?\d+[\w-]*)\b",
                      text, re.I)
    result = {"transcript": text, "machine_id": match[1].strip() if match else None}
    for label in ("component", "symptom"):
        result[label + "s"] = list(dict.fromkeys(
            e.text.lower() for e in doc.ents if e.label_ == label))
    result["issues"] = [s.text.strip() for s in doc.sents
                        if any(e.label_ == "symptom" for e in s.ents)]
    return result


@lru_cache(maxsize=1)
def recognizer():
    import whisper
    from src.utils.paths import ROOT
    return whisper.load_model("tiny.en", device="cpu", download_root=str(ROOT / "models"))


def listen(audio):
    import soundfile as sf
    from scipy.signal import resample_poly

    with sf.SoundFile(BytesIO(audio)) as stream:
        if not 0 < stream.frames <= stream.samplerate * 60 or stream.channels > 2:
            raise ValueError("Use up to 60 seconds of mono or stereo audio")
        samples = stream.read(dtype="float32", always_2d=True).mean(axis=1)
        waveform = resample_poly(samples, 16000, stream.samplerate)
    text = recognizer().transcribe(waveform, fp16=False, language="en")["text"]
    return extract(text.strip())
