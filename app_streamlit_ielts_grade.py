
"""
Single-file IELTS Speaking Auto‑Grader (Streamlit)

Features:
- Upload audio (wav/mp3/m4a)
- Transcribe with faster-whisper
- VAD (webrtcvad if available; energy fallback)
- Fluency, Lexical, Grammar, Pronunciation features
- IELTS-style band mapping + explanations
- Downloadable JSON report

Run:
    pip install streamlit faster-whisper soundfile librosa numpy scipy webrtcvad \
                spacy language-tool-python wordfreq
    python -m spacy download en_core_web_sm
    streamlit run app_streamlit_ielts_grader.py

Tip: Set WHISPER_MODEL env var to tiny/base/small/medium/large-v3 (default: small)
"""

import io
import os
import re
import math
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import streamlit as st

# --- Optional imports with graceful fallbacks ---
try:
    import soundfile as sf
    HAVE_SF = True
except Exception:
    HAVE_SF = False

try:
    import librosa
    HAVE_LIBROSA = True
except Exception:
    HAVE_LIBROSA = False

try:
    from scipy.signal import resample_poly
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

try:
    import webrtcvad
    HAVE_VAD = True
except Exception:
    HAVE_VAD = False

try:
    from faster_whisper import WhisperModel
    HAVE_FW = True
except Exception:
    HAVE_FW = False

try:
    import spacy
    HAVE_SPACY = True
except Exception:
    HAVE_SPACY = False

try:
    import language_tool_python
    HAVE_LT = True
except Exception:
    HAVE_LT = False

try:
    from wordfreq import zipf_frequency
    HAVE_WORDFREQ = True
except Exception:
    HAVE_WORDFREQ = False


# ------------------------------
# Utilities
# ------------------------------

def load_audio_to_mono_16k(bytes_data: bytes) -> Tuple[np.ndarray, int]:
    """Load arbitrary audio bytes, return mono float32 at 16kHz."""
    y = None
    sr = None
    if HAVE_SF:
        try:
            y, sr = sf.read(io.BytesIO(bytes_data), dtype="float32", always_2d=False)
        except Exception:
            y, sr = None, None
    if y is None or sr is None:
        if not HAVE_LIBROSA:
            raise RuntimeError("Need either soundfile or librosa to read audio.")
        y, sr = librosa.load(io.BytesIO(bytes_data), sr=None, mono=True)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != 16000:
        if HAVE_LIBROSA:
            y = librosa.resample(y, orig_sr=sr, target_sr=16000)
        elif HAVE_SCIPY:
            # poly resample
            import math as _m
            g = math.gcd(sr, 16000)
            up, down = 16000 // g, sr // g
            y = resample_poly(y, up, down)
        else:
            # naive
            ratio = 16000 / sr
            new_len = int(round(len(y) * ratio))
            y = np.interp(np.linspace(0, len(y)-1, new_len), np.arange(len(y)), y)
        sr = 16000
    return y.astype(np.float32), 16000


VAD_FRAME_MS = 30

def _frame_iter(audio: np.ndarray, sr: int, frame_ms: int):
    step = int(sr * frame_ms / 1000)
    for i in range(0, len(audio), step):
        yield audio[i:i+step]


def vad_segments(audio: np.ndarray, sr: int, aggressiveness: int = 2) -> List[Tuple[float,float]]:
    """Return voiced segments using webrtcvad if available, else energy-based fallback."""
    segments = []
    if HAVE_VAD:
        vad = webrtcvad.Vad(aggressiveness)
        cur = None
        frame_len = int(sr * VAD_FRAME_MS / 1000)
        for i, frame in enumerate(_frame_iter(audio, sr, VAD_FRAME_MS)):
            is_full = len(frame) == frame_len
            if not is_full:
                break
            pcm16 = np.clip(frame * 32768, -32768, 32767).astype(np.int16).tobytes()
            is_speech = vad.is_speech(pcm16, sr)
            t = i * VAD_FRAME_MS / 1000
            if is_speech and cur is None:
                cur = [t, t + VAD_FRAME_MS/1000]
            elif is_speech and cur is not None:
                cur[1] = t + VAD_FRAME_MS/1000
            elif (not is_speech) and cur is not None:
                segments.append(tuple(cur))
                cur = None
        if cur is not None:
            segments.append(tuple(cur))
        return segments
    else:
        # Energy-based fallback
        energies = [float(np.mean(f**2)) for f in _frame_iter(audio, sr, VAD_FRAME_MS)]
        thr = np.median(energies) * 2.5
        cur = None
        for i, e in enumerate(energies):
            t = i * VAD_FRAME_MS / 1000
            is_speech = e > thr
            if is_speech and cur is None:
                cur = [t, t + VAD_FRAME_MS/1000]
            elif is_speech and cur is not None:
                cur[1] = t + VAD_FRAME_MS/1000
            elif (not is_speech) and cur is not None:
                segments.append(tuple(cur)); cur = None
        if cur is not None:
            segments.append(tuple(cur))
        return segments


def pause_stats(segments: List[Tuple[float,float]]):
    pauses = []
    for i in range(1, len(segments)):
        pauses.append(max(0.0, segments[i][0] - segments[i-1][1]))
    if not pauses:
        return {"mean_pause": 0.0, "median_pause": 0.0, "long_pause_share": 0.0, "pause_count": 0}
    arr = np.array(pauses)
    return {
        "mean_pause": float(arr.mean()),
        "median_pause": float(np.median(arr)),
        "long_pause_share": float((arr > 0.8).mean()),
        "pause_count": int(len(arr)),
    }


def prosody_stats(audio: np.ndarray, sr: int):
    if not HAVE_LIBROSA:
        return {"pitch_mean": 0.0, "pitch_std": 0.0}
    try:
        f0, vf, _ = librosa.pyin(audio, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'))
        f0 = f0[~np.isnan(f0)]
        if len(f0) == 0:
            return {"pitch_mean": 0.0, "pitch_std": 0.0}
        return {"pitch_mean": float(np.mean(f0)), "pitch_std": float(np.std(f0))}
    except Exception:
        return {"pitch_mean": 0.0, "pitch_std": 0.0}


# ------------------------------
# Text helpers
# ------------------------------

FILLERS = {"um","uh","erm","er","like","you know","i mean","sort of","kind of"}
_token_re = re.compile(r"[A-Za-z']+")

def words(text: str) -> List[str]:
    return _token_re.findall(text.lower())

def sentences(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    return re.split(r"(?<=[.!?])\s+", text)

def wpm(word_count: int, duration_sec: float) -> float:
    mins = max(1e-6, duration_sec/60.0)
    return word_count / mins

def type_token_ratio(ws: List[str]) -> float:
    return 0.0 if not ws else len(set(ws))/len(ws)

def mtld(ws: List[str], ttr_threshold=0.72) -> float:
    if not ws:
        return 0.0
    factors, types, token_count = 0, set(), 0
    for w in ws:
        token_count += 1
        types.add(w)
        if len(types)/token_count <= ttr_threshold:
            factors += 1
            types, token_count = set(), 0
    if token_count > 0:
        # fractional factor
        frac = (1 - (len(types)/max(1, token_count) - ttr_threshold)/(1 - ttr_threshold))
        factors += max(0.0, min(1.0, frac))
    return max(1.0, len(ws)/max(1, factors))

def rare_share(ws: List[str]) -> float:
    if not ws or not HAVE_WORDFREQ:
        return 0.0
    rare = sum(1 for w in ws if zipf_frequency(w, 'en') < 3.5)
    return rare/len(ws)

def avg_zipf(ws: List[str]) -> float:
    if not ws or not HAVE_WORDFREQ:
        return 0.0
    vals = [zipf_frequency(w, 'en') for w in ws]
    return float(np.mean(vals)) if vals else 0.0

def filler_rate(ws: List[str], duration_sec: float) -> float:
    if not ws:
        return 0.0
    cnt = sum(1 for w in ws if w in FILLERS)
    return cnt / max(1.0, duration_sec/60.0)

def repetition_rate(ws: List[str]) -> float:
    if len(ws) < 4:
        return 0.0
    bigrams = list(zip(ws, ws[1:]))
    from collections import Counter
    c = Counter(bigrams)
    rep = sum(v for v in c.values() if v > 1)
    return rep / max(1, len(bigrams))

def syllable_count_word(word: str) -> int:
    word = word.lower()
    vowels = "aeiouy"
    count = 0
    prev = False
    for ch in word:
        cur = ch in vowels
        if cur and not prev:
            count += 1
        prev = cur
    if word.endswith("e") and count > 1:
        count -= 1
    return max(1, count)

def syllables_per_sec(ws: List[str], duration_sec: float) -> float:
    if not ws:
        return 0.0
    syl = sum(syllable_count_word(w) for w in ws)
    return syl/max(1e-6, duration_sec)


# ------------------------------
# Transcription
# ------------------------------

@st.cache_resource(show_spinner=False)
def load_asr(model_name: str):
    if not HAVE_FW:
        raise RuntimeError("faster-whisper is required. Install: pip install faster-whisper")
    compute_type = "auto"  # uses GPU if available
    return WhisperModel(model_name, compute_type=compute_type)

def transcribe(audio_bytes: bytes, model_name: str):
    y, sr = load_audio_to_mono_16k(audio_bytes)
    duration = len(y)/sr
    model = load_asr(model_name)
    segments, info = model.transcribe(y, language="en", vad_filter=True)
    pieces = []
    sents = []
    for seg in segments:
        t = (seg.text or "").strip()
        if t:
            pieces.append(t)
            sents.append({"text": t, "start": float(seg.start), "end": float(seg.end)})
    transcript = " ".join(pieces).strip()
    return transcript, sents, duration, y, sr


# ------------------------------
# Grammar helpers (spaCy + LanguageTool)
# ------------------------------

@st.cache_resource(show_spinner=False)
def load_spacy():
    if not HAVE_SPACY:
        return None
    try:
        return spacy.load("en_core_web_sm")
    except Exception:
        return None

@st.cache_resource(show_spinner=False)
def load_langtool():
    if not HAVE_LT:
        return None
    try:
        return language_tool_python.LanguageTool('en-US')
    except Exception:
        return None


def grammar_and_lexical_stats(transcript: str) -> Tuple[Dict, Dict]:
    ws = words(transcript)
    lex = {
        "ttr": type_token_ratio(ws),
        "mtld": mtld(ws),
        "avg_zipf": avg_zipf(ws),
        "rare_share": rare_share(ws),
        "content_word_ratio": 0.0,
    }
    gram = {
        "errors_per_100w": 0.0,
        "mean_sent_len": 0.0,
        "sent_len_std": 0.0,
        "subordination_ratio": 0.0,
    }
    nlp = load_spacy()
    if nlp is not None:
        try:
            doc = nlp(transcript)
            sent_lens = [len([t for t in s if not t.is_punct]) for s in doc.sents]
            tokens = [t for t in doc if not t.is_punct]
            content = [t for t in tokens if t.pos_ in {"NOUN","VERB","ADJ","ADV"}]
            subord = sum(1 for t in doc if t.dep_ in {"mark","advcl","ccomp","xcomp","relcl"})
            lex["content_word_ratio"] = len(content)/max(1, len(tokens))
            if sent_lens:
                gram["mean_sent_len"] = float(np.mean(sent_lens))
                gram["sent_len_std"] = float(np.std(sent_lens))
            gram["subordination_ratio"] = subord/max(1, len(doc))
        except Exception:
            pass
    lt = load_langtool()
    if lt is not None:
        try:
            matches = lt.check(transcript)
            gram["errors_per_100w"] = (len(matches)/max(1, len(ws))) * 100.0
        except Exception:
            pass
    return gram, lex


# ------------------------------
# Feature extraction and scoring
# ------------------------------

def compute_features(transcript: str, sents: List[Dict], duration: float, y: np.ndarray, sr: int, prompt: Optional[str] = None):
    ws = words(transcript)
    segs = vad_segments(y, sr)
    p = pause_stats(segs)
    flu = {
        "wpm": wpm(len(ws), duration),
        "pause_rate_per_min": p["pause_count"]/max(1e-6, duration/60),
        "mean_pause": p["mean_pause"],
        "long_pause_share": p["long_pause_share"],
        "filler_rate": filler_rate(ws, duration),
        "repetition_rate": repetition_rate(ws),
    }
    gram, lex = grammar_and_lexical_stats(transcript)
    pros = prosody_stats(y, sr)
    pron = {
        "pitch_mean": pros["pitch_mean"],
        "pitch_std": pros["pitch_std"],
        "sps": syllables_per_sec(ws, duration),
        "low_conf_share": max(0.0, 0.15 + 0.4*(lex.get("rare_share", 0.0) - 0.15)),
    }
    return {"fluency": flu, "lexical": lex, "grammar": gram, "pronunciation": pron}


def _band(x, a, b, band_min, band_max):
    if x <= a: return band_min
    if x >= b: return band_max
    return band_min + (x-a)*(band_max-band_min)/(b-a)

def score_fluency(f):
    import numpy as _np
    w = f.get("wpm", 0.0)
    s_wpm = _band(w, 90, 170, 5.0, 8.5)
    s_fill = _band(8 - f.get("filler_rate", 0.0), 0, 8, 5.0, 7.5)
    s_pause = _band(0.5 - f.get("long_pause_share", 0.0), 0, 0.5, 5.0, 8.0)
    s_rep = _band(0.25 - f.get("repetition_rate", 0.0), 0, 0.25, 5.5, 7.5)
    score = float(_np.mean([s_wpm, s_fill, s_pause, s_rep]))
    expl = f"WPM={w:.0f}, fillers/min={f.get('filler_rate',0):.1f}, long-pause={f.get('long_pause_share',0):.2f}, repetition={f.get('repetition_rate',0):.2f}"
    return float(round(score*2)/2), expl

def score_lexical(f):
    import numpy as _np
    s_mtld = _band(f.get("mtld", 0.0), 40, 100, 5.5, 8.5)
    s_ttr  = _band(f.get("ttr", 0.0), 0.3, 0.6, 5.5, 7.5)
    s_rare = _band(0.25 - f.get("rare_share", 0.0), 0, 0.25, 5.0, 7.5)
    s_cont = _band(f.get("content_word_ratio", 0.0), 0.42, 0.62, 5.5, 7.5)
    score = float(_np.mean([s_mtld, s_ttr, s_rare, s_cont]))
    expl = f"MTLD={f.get('mtld',0):.1f}, TTR={f.get('ttr',0):.2f}, rare%={100*f.get('rare_share',0):.0f}, content%={100*f.get('content_word_ratio',0):.0f}"
    return float(round(score*2)/2), expl

def score_grammar(f):
    import numpy as _np
    s_err = _band(25 - f.get("errors_per_100w", 0.0), 0, 25, 5.0, 8.0)
    s_len = _band(f.get("mean_sent_len", 0.0), 10, 22, 5.0, 7.5)
    s_sub = _band(f.get("subordination_ratio", 0.0), 0.02, 0.08, 5.5, 7.5)
    score = float(_np.mean([s_err, s_len, s_sub]))
    expl = f"errors/100w={f.get('errors_per_100w',0):.1f}, mean sent len={f.get('mean_sent_len',0):.1f}, subordination={f.get('subordination_ratio',0):.2f}"
    return float(round(score*2)/2), expl

def score_pronunciation(f):
    import numpy as _np
    s_pitch = _band(f.get("pitch_std", 0.0), 30, 140, 5.0, 7.5)
    s_sps   = _band(f.get("sps", 0.0), 3.0, 5.0, 5.5, 7.5)
    s_conf  = _band(0.35 - f.get("low_conf_share", 0.0), 0.0, 0.35, 5.0, 7.5)
    score = float(_np.mean([s_pitch, s_sps, s_conf]))
    expl = f"pitch std={f.get('pitch_std',0):.0f}, syll/sec={f.get('sps',0):.2f}, low-conf share={f.get('low_conf_share',0):.2f}"
    return float(round(score*2)/2), expl

def aggregate_scores(features: Dict):
    fl_b, fl_e = score_fluency(features["fluency"])
    le_b, le_e = score_lexical(features["lexical"])
    gr_b, gr_e = score_grammar(features["grammar"])
    pr_b, pr_e = score_pronunciation(features["pronunciation"])
    subs = {
        "fluency_coherence": {"band": fl_b, "explanation": fl_e},
        "lexical_resource": {"band": le_b, "explanation": le_e},
        "grammar": {"band": gr_b, "explanation": gr_e},
        "pronunciation": {"band": pr_b, "explanation": pr_e},
    }
    overall = float(round(np.mean([fl_b, le_b, gr_b, pr_b])*2)/2)
    return subs, overall


# ------------------------------
# Streamlit App
# ------------------------------

st.set_page_config(page_title="IELTS Speaking Grader", layout="wide")
st.title("IELTS Speaking Auto‑Grader")

with st.sidebar:
    st.subheader("Settings")
    # st.write("Install deps:\n```\npip install streamlit faster-whisper soundfile librosa numpy scipy webrtcvad spacy language-tool-python wordfreq\npython -m spacy download en_core_web_sm\n```")
    model_name = st.selectbox("Whisper model", ["tiny","base","small","medium","large-v3"], index=2)
    st.caption("Tip: small ≈ good speed/quality balance. Set env WHISPER_MODEL to override.")
    if os.getenv("WHISPER_MODEL"):
        model_name = os.getenv("WHISPER_MODEL")

prompt = st.text_input("Prompt (optional)", placeholder="Describe a memorable journey you took…")
audio = st.file_uploader("Upload speaking audio (wav/mp3/m4a)", type=["wav","mp3","m4a"])

advanced = st.expander("Advanced", expanded=False)
with advanced:
    st.write("This is an educational tool; scores approximate IELTS public descriptors.")

run = st.button("Analyze", type="primary") or (audio is not None and st.session_state.get("autorun_once") is True)

if run:
    if audio is None:
        st.error("Please upload an audio file."); st.stop()
    data = audio.getvalue()
    with st.spinner("Transcribing and scoring…"):
        try:
            transcript, sents, duration, y, sr = transcribe(data, model_name=model_name)
        except Exception as e:
            st.exception(e)
            st.stop()
        feats = compute_features(transcript, sents, duration, y, sr, prompt)
        subs, overall = aggregate_scores(feats)
        report = {
            "transcript": transcript,
            "sentences": sents,
            "duration_sec": duration,
            "features": feats,
            "subscores": subs,
            "overall_band": overall,
        }

    st.subheader("Transcript")
    st.write(transcript or "(no speech detected)")

    st.subheader("Scores")
    cols = st.columns(5)
    i = 0
    for k, v in subs.items():
        with cols[i % 5]:
            st.metric(k.replace("_"," ").title(), v["band"])
            st.caption(v["explanation"])
        i += 1
    st.metric("Overall Band", overall)

    with st.expander("Raw features"):
        st.json(feats)

    st.download_button(
        "Download JSON report",
        data=json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"),
        file_name="ielts_speaking_report.json",
        mime="application/json",
    )

else:
    st.info("Upload an audio file and click **Analyze** to get band scores and feedback.")
