"""Loading the heavy libraries the first time something needs them.

Moved out of speech_to_text.py unchanged. See stt/server/__init__.py for ``srv``.
"""
from typing import Any


srv: Any = None


def _lazy_import_ml_libraries():
    """Import heavy ML libraries only when needed"""

    if srv.torch is None:
        import torch as _torch

        srv.torch = _torch
        print("[INFO] PyTorch loaded")

    if srv.whisper is None:
        import whisper as _whisper

        srv.whisper = _whisper
        print("[INFO] Whisper loaded")

    if srv.AutoModelForSpeechSeq2Seq is None:
        from transformers import (
            AutoModelForSpeechSeq2Seq as _AutoModelForSpeechSeq2Seq,
            AutoProcessor as _AutoProcessor,
            AutoModelForCTC as _AutoModelForCTC,
            Wav2Vec2Processor as _Wav2Vec2Processor,
            pipeline as _pipeline,
        )
        from huggingface_hub import HfApi as _HfApi, model_info as _model_info

        srv.AutoModelForSpeechSeq2Seq = _AutoModelForSpeechSeq2Seq
        srv.AutoProcessor = _AutoProcessor
        srv.AutoModelForCTC = _AutoModelForCTC
        srv.Wav2Vec2Processor = _Wav2Vec2Processor
        srv.pipeline = _pipeline
        srv.HfApi = _HfApi
        srv.model_info = _model_info
        print("[INFO] Transformers and HuggingFace Hub loaded")


def _lazy_import_audio():
    """Import audio processing libraries only when needed"""
    if srv.AudioSegment is None:
        from pydub import AudioSegment as _AudioSegment

        srv.AudioSegment = _AudioSegment
        print("[INFO] AudioSegment loaded")
