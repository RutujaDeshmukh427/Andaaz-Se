"""Hinglish/Hindi audio transcript parsing, vague-cue spotting, and text encoding."""

import json
import re
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from andaaz_se.config import (
    INGREDIENT_KEYWORDS,
    RETROSPECTIVE_MARKERS,
    STATE_CUE_LEXICON,
    VAGUE_QUANTIFIER_LEXICON,
)


@dataclass
class WordToken:
    word: str
    start_s: float
    end_s: float


@dataclass
class Utterance:
    start_s: float
    end_s: float
    text: str
    words: List[WordToken] = field(default_factory=list)


@dataclass
class TranscriptCue:
    """A timestamped linguistic cue extracted from Dadi's running commentary."""

    utterance_idx: int
    trigger_phrase: str
    anchor_time_s: float
    utterance_start_s: float
    utterance_end_s: float
    full_text: str
    ingredient: str
    is_vague_quantifier: bool
    is_state_cue: bool
    is_retrospective: bool


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def detect_ingredient(text: str) -> str:
    """Identify the primary ingredient being added/acted upon in an utterance."""
    norm = _normalize_text(text)
    matches: List[Tuple[int, str]] = []
    for ingredient, aliases in INGREDIENT_KEYWORDS.items():
        for alias in aliases:
            pos = norm.rfind(alias)
            if pos >= 0:
                matches.append((pos, ingredient))
                break
    if not matches:
        return "unknown"
    if len(matches) == 1:
        return matches[0][1]

    # Prefer the ingredient closest to an addition verb (Hindi SOV: "<ingredient> daalo/daalenge")
    verb_match = re.search(r"\b(daal\w*|add|pour|milao|chhidko)\b", norm)
    if verb_match:
        v_pos = verb_match.start()
        before_verb = [m for m in matches if m[0] <= v_pos]
        if before_verb:
            return max(before_verb, key=lambda m: m[0])[1]
    return max(matches, key=lambda m: m[0])[1]


def _locate_phrase_time(utterance: Utterance, phrase: str) -> float:
    """Find word-level timestamp for a matched phrase, or fall back to proportional offset."""
    norm_phrase = _normalize_text(phrase)
    if utterance.words:
        phrase_tokens = norm_phrase.split()
        words_norm = [_normalize_text(re.sub(r"[^\w\u0900-\u097F]", "", w.word)) for w in utterance.words]
        for i in range(len(words_norm)):
            if words_norm[i : i + len(phrase_tokens)] == phrase_tokens:
                start_w = utterance.words[i].start_s
                end_w = utterance.words[min(i + len(phrase_tokens) - 1, len(utterance.words) - 1)].end_s
                return 0.5 * (start_w + end_w)
            if phrase_tokens[0] and phrase_tokens[0] in words_norm[i]:
                return 0.5 * (utterance.words[i].start_s + utterance.words[i].end_s)

    norm_full = _normalize_text(utterance.text)
    idx = norm_full.find(norm_phrase)
    if idx >= 0 and len(norm_full) > 0:
        frac = (idx + len(norm_phrase) * 0.5) / float(len(norm_full))
        return utterance.start_s + frac * max(0.2, utterance.end_s - utterance.start_s)
    return 0.5 * (utterance.start_s + utterance.end_s)


def extract_cues_from_transcript(utterances: List[Utterance]) -> List[TranscriptCue]:
    """Extract all vague-quantifier, state-transition, and chatter cues with anchor times."""
    cues: List[TranscriptCue] = []
    for idx, utt in enumerate(utterances):
        norm = _normalize_text(utt.text)
        retrospective = any(marker in norm for marker in RETROSPECTIVE_MARKERS)

        matched_vague = [p for p in VAGUE_QUANTIFIER_LEXICON if p in norm]
        matched_state = [p for p in STATE_CUE_LEXICON if p in norm]
        ingredient = detect_ingredient(norm)

        if matched_vague:
            # Prefer longest matching phrase (e.g., "thoda sa" over "thoda")
            best_phrase = max(matched_vague, key=len)
            anchor = _locate_phrase_time(utt, best_phrase)
            cues.append(
                TranscriptCue(
                    utterance_idx=idx,
                    trigger_phrase=best_phrase,
                    anchor_time_s=anchor,
                    utterance_start_s=utt.start_s,
                    utterance_end_s=utt.end_s,
                    full_text=utt.text,
                    ingredient=ingredient,
                    is_vague_quantifier=True,
                    is_state_cue=bool(matched_state),
                    is_retrospective=retrospective,
                )
            )
        elif matched_state or ingredient != "unknown":
            best_phrase = max(matched_state, key=len) if matched_state else ingredient
            anchor = _locate_phrase_time(utt, best_phrase)
            cues.append(
                TranscriptCue(
                    utterance_idx=idx,
                    trigger_phrase=best_phrase,
                    anchor_time_s=anchor,
                    utterance_start_s=utt.start_s,
                    utterance_end_s=utt.end_s,
                    full_text=utt.text,
                    ingredient=ingredient,
                    is_vague_quantifier=False,
                    is_state_cue=bool(matched_state),
                    is_retrospective=retrospective,
                )
            )
    return cues


def encode_text_bow_indices(text: str, vocab_size: int = 2048, max_tokens: int = 48) -> np.ndarray:
    """Hash word + char 3-4 gram tokens into fixed-length index array for PyTorch embedding."""
    norm = _normalize_text(text)
    words = re.findall(r"[\w\u0900-\u097F]+", norm)
    tokens: List[str] = list(words)
    for w in words:
        if len(w) >= 3:
            for k in range(len(w) - 2):
                tokens.append(f"c3:{w[k:k+3]}")
    # Reserve index 0 for padding
    hashed = [(zlib.crc32(tok.encode("utf-8")) % (vocab_size - 1)) + 1 for tok in tokens[:max_tokens]]
    arr = np.zeros(max_tokens, dtype=np.int64)
    if hashed:
        arr[: len(hashed)] = hashed
    return arr


def extract_lexical_prior(text: str) -> np.ndarray:
    """Return a 12-D domain prior vector encoding quantifier magnitude hints & ingredient type."""
    norm = _normalize_text(text)
    has_pinch = float(any(k in norm for k in ("chutki", "pinch", "zara sa", "halka")))
    has_small = float(any(k in norm for k in ("thoda", "thodi", "chammach", "some", "little")))
    has_handful = float(any(k in norm for k in ("mutthi", "handful")))
    has_bowl = float(any(k in norm for k in ("katori", "cup", "bhar ke")))
    has_state = float(any(k in norm for k in STATE_CUE_LEXICON))
    is_retro = float(any(k in norm for k in RETROSPECTIVE_MARKERS))

    ing = detect_ingredient(norm)
    is_ghee = float(ing == "ghee")
    is_carrots = float(ing == "carrots")
    is_milk = float(ing == "milk")
    is_sugar = float(ing == "sugar")
    is_spice = float(ing == "cardamom")
    is_nuts = float(ing == "nuts")

    return np.array(
        [
            has_pinch,
            has_small,
            has_handful,
            has_bowl,
            has_state,
            is_retro,
            is_ghee,
            is_carrots,
            is_milk,
            is_sugar,
            is_spice,
            is_nuts,
        ],
        dtype=np.float32,
    )


def load_transcript(transcript_path: str) -> List[Utterance]:
    """Load transcript from JSON ([{start_s, end_s, text, words?}]) or SRT format."""
    path = Path(transcript_path)
    if not path.exists():
        raise FileNotFoundError(f"Transcript not found: {transcript_path}")

    if path.suffix.lower() == ".json":
        try:
            text_content = path.read_text(encoding="utf-8")
            raw = json.loads(text_content)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"Invalid JSON transcript ({path.name}): please upload a UTF-8 .json or .srt transcript file."
            ) from exc
        if not isinstance(raw, list):
            raise ValueError("JSON transcript must be a list of {start_s, end_s, text} objects.")
        utterances: List[Utterance] = []
        for item in raw:
            if not isinstance(item, dict) or "text" not in item:
                continue
            words = [
                WordToken(word=w["word"], start_s=float(w["start_s"]), end_s=float(w["end_s"]))
                for w in item.get("words", [])
            ]
            utterances.append(
                Utterance(
                    start_s=float(item.get("start_s", item.get("start", 0.0))),
                    end_s=float(item.get("end_s", item.get("end", 0.0))),
                    text=str(item["text"]),
                    words=words,
                )
            )
        return utterances

    if path.suffix.lower() == ".srt":
        try:
            return _parse_srt(path.read_text(encoding="utf-8"))
        except UnicodeDecodeError as exc:
            raise ValueError(f"Invalid SRT transcript ({path.name}): file must be UTF-8 text.") from exc

    raise ValueError(f"Unsupported transcript format: {path.suffix}")


def _srt_ts_to_sec(ts: str) -> float:
    hms, ms = ts.strip().replace(",", ".").split(".")
    h, m, s = hms.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s) + float(f"0.{ms}")


def _parse_srt(content: str) -> List[Utterance]:
    blocks = re.split(r"\n\s*\n", content.strip())
    utterances: List[Utterance] = []
    for block in blocks:
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if len(lines) >= 3 and "-->" in lines[1]:
            start_str, end_str = lines[1].split("-->")
            text = " ".join(lines[2:])
            utterances.append(
                Utterance(start_s=_srt_ts_to_sec(start_str), end_s=_srt_ts_to_sec(end_str), text=text)
            )
    return utterances


def transcribe_with_whisper_if_available(video_path: str, model_size: str = "medium") -> List[Utterance]:
    """Optional ASR adapter using faster-whisper when installed and model weights are available."""
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. Provide a .json/.srt transcript or install andaaz-se[asr]."
        ) from exc

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segments, _ = model.transcribe(
        video_path,
        word_timestamps=True,
        initial_prompt="Gajar ka halwa, desi ghee, doodh, cheeni, elaichi, thoda sa, ek chutki, mutthi bhar, bhoon lo.",
    )
    utterances: List[Utterance] = []
    for seg in segments:
        words = [WordToken(word=w.word.strip(), start_s=float(w.start), end_s=float(w.end)) for w in (seg.words or [])]
        utterances.append(Utterance(start_s=float(seg.start), end_s=float(seg.end), text=seg.text.strip(), words=words))
    return utterances
