"""The speech models a user can choose instead of Whisper, and what each one needs.

Whisper stays the default and is not listed here. Each entry is pinned: one commit of the
model's repository, a checksum for every file (one of them is program code the model's
authors ship), and exact versions of the few libraries the server does not already have.
Nothing here is downloaded until somebody asks for that model.

Pure/stdlib so it can be imported and unit-tested without the monolith.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

from stt.model_files import FileExpectation

WHISPER = "whisper"
#: Left free on the disk after an install, so a download can never stop a recording.
RESERVE_BYTES = 3 * 1024**3


@dataclass(frozen=True)
class SpeechEngine:
    id: str
    label: str
    note: str
    repo: str
    revision: str
    languages: Tuple[str, ...]
    files: Mapping[str, FileExpectation]
    #: Installed without their dependencies: everything else comes from the server's own.
    packages: Tuple[str, ...]
    library_bytes: int
    gpu_memory_mb: int
    min_python: Tuple[int, int]

    @property
    def model_bytes(self) -> int:
        return sum(f.size or 0 for f in self.files.values())

    @property
    def download_bytes(self) -> int:
        return self.model_bytes + self.library_bytes


GIGAAM = SpeechEngine(
    id="gigaam-v4",
    label="GigaAM v4",
    note="Shows words about a second after they are spoken. Russian and English only.",
    repo="ai-sage/GigaAM-v4",
    revision="9fe3ebf50c9e0cce5eed60d546938632238b6a96",
    languages=("ru", "en"),
    files={
        "config.json": FileExpectation(2826, "05bc09964ee47e29c1e926ef01d70978e3d686d102f1ca0324067bead88682ca"),
        "e2e_tokenizer.model": FileExpectation(14686, "f547bcb38e071694ef1ddb25d9d40c86b4ab88cd0b16ab9fd52f27dd52c48e39"),
        "raw_tokenizer.model": FileExpectation(15374, "dcbe2598d1b374065091832970593a06065d498a43fbb1787de73e180d0556bc"),
        "modeling_gigaam.py": FileExpectation(177771, "dc0b2b56e98c55dddcce2ec6400ea8df3958883a700c153a869577bcf4f52db8"),
        "vad_config.json": FileExpectation(767, "a2668614c2e0f8385115b6676c10c4cc02eb105bec4b4982582c56838c4b1141"),
        "vad.safetensors": FileExpectation(5378188, "fd8dfeba717992416d7f76689977c4ae9e9cc99737c1853ed625355b9f2bf692"),
        "model.safetensors": FileExpectation(486276070, "2c38690c38edbd9dfc2190f1a2dacdcfbea2a692078457fc145a6034c031840a"),
    },
    packages=("sentencepiece==0.2.3", "omegaconf==2.4.0", "antlr4-python3-runtime==4.9.3"),
    library_bytes=32 * 1024**2,
    gpu_memory_mb=2000,
    min_python=(3, 10),
)

# Japanese and Chinese are left out: words are told apart by the spaces between them.
NEMOTRON = SpeechEngine(
    id="nemotron-3.5",
    label="Nemotron 3.5",
    note="Shows words about a second after they are spoken, in 26 languages. "
         "Less accurate than Whisper in our Russian test.",
    repo="nvidia/nemotron-3.5-asr-streaming-0.6b",
    revision="ea30d66debe3740a08b573244286791d423d6b3e",
    languages=("ar", "bg", "cs", "da", "de", "en", "es", "et", "fi", "fr", "hi", "hr", "hu", "it", "ko",
               "nl", "no", "pl", "pt", "ro", "ru", "sk", "sv", "tr", "uk", "vi"),
    files={
        "config.json": FileExpectation(1376, "62d186fd91f518e00e7867500f1f5819225e8ee95ea3e21b546514bf2048e845"),
        "generation_config.json": FileExpectation(193, "993e5d4cb74a6fe9d6e7084a76b3313c1446740679be4676570c23b664fdc07e"),
        "processor_config.json": FileExpectation(2519, "ec47870f1091ea4f25539208387b45b902c92d0e3f997a30061ef88f73437ab0"),
        "tokenizer.json": FileExpectation(752051, "3f3d481deb073b64c2082e8c7860d487a3a62774bf4e9e4faac83007e181f246"),
        "tokenizer_config.json": FileExpectation(881, "5c641c5b3f50702a60082690d27c1ce7fcb5a92c4a624793bcae0f21eda3d6e0"),
        "model.safetensors": FileExpectation(2552062944, "9eebdd6590289cb3030f310858f3df93256600a800a3e8200c5993d5f967e174"),
    },
    packages=("transformers==5.27.1", "huggingface-hub==2.8.0", "tokenizers==0.23.3", "safetensors==0.8.0",
              "httpx2==2.18.3", "httpcore2==2.18.3", "h11==0.16.0", "anyio==4.16.0", "idna==3.22",
              "truststore==0.10.5", "typing-extensions==4.16.0"),
    library_bytes=81 * 1024**2,
    gpu_memory_mb=4500,
    min_python=(3, 10),
)

ENGINES: Dict[str, SpeechEngine] = {e.id: e for e in (GIGAAM, NEMOTRON)}


def selected(config: Mapping[str, Any]) -> Optional[SpeechEngine]:
    """The chosen streaming model, or None for Whisper and for a name we do not know."""
    model = config.get("model")
    return ENGINES.get(str(model.get("engine") or "")) if isinstance(model, Mapping) else None


def language_problem(engine: SpeechEngine, language: str) -> str:
    """Why ``language`` cannot be used with ``engine``, or an empty string."""
    code = (language or "auto").lower().replace("_", "-").split("-")[0]
    if code == "auto" or code in engine.languages:
        return ""
    return f"{engine.label} does not understand this language ({language}). Choose Whisper, or another language."


def translation_problem(engine: SpeechEngine, config: Mapping[str, Any]) -> str:
    """Whisper can also translate; these models cannot, so that setting would show nothing."""
    live = config.get("live_translation")
    if not isinstance(live, Mapping) or not live.get("enabled"):
        return ""
    if live.get("translation_method") not in ("whisper_translate", "whisper_forced_lang"):
        return ""
    return f"{engine.label} cannot translate. Choose another translation method, or Whisper as the speech model."


def machine_problem(engine: SpeechEngine, *, python: Tuple[int, int], cuda: bool, gpu_memory_mb: int = 0) -> str:
    """Why this computer cannot run ``engine``, or an empty string."""
    if not cuda:
        return f"{engine.label} needs an NVIDIA graphics card that STT can use."
    if python < engine.min_python:
        return f"{engine.label} needs Python {engine.min_python[0]}.{engine.min_python[1]} or newer."
    if 0 < gpu_memory_mb < engine.gpu_memory_mb:
        return (f"{engine.label} needs {_gb(engine.gpu_memory_mb * 1024**2)} of graphics card memory. "
                f"This card has {_gb(gpu_memory_mb * 1024**2)}.")
    return ""


def _gb(count: int) -> str:
    return f"{count / 1024**3:.1f} GB"


def space_problem(engine: SpeechEngine, *, free_bytes: int, have_bytes: int = 0) -> str:
    """Why there is not enough room, or an empty string. ``have_bytes`` is already downloaded."""
    need = max(0, engine.download_bytes - have_bytes)
    if free_bytes >= need + RESERVE_BYTES:
        return ""
    return (f"Not enough disk space for {engine.label}. It needs {_gb(need)}, and {_gb(RESERVE_BYTES)} must stay "
            f"free for recordings. This computer has {_gb(free_bytes)} free.")
