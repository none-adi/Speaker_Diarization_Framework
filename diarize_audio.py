import os
from dotenv import load_dotenv
from typing import List
import torch
from pyannote.audio import Pipeline
import librosa
load_dotenv()

def diarize_audio_segments(audio_file: str,
                           hf_token_name: str = "HF_TOKEN",
                           device: str = "auto") -> List[List]:
    """
    Perform speaker diarization and return segments as
    [start_time, end_time, speaker_id].

    Args:
        audio_file (str): Path to the input wav file
        hf_token_name (str): HuggingFace token name in Colab secrets (default: 'HF_TOKEN')
        device (str): 'auto', 'cpu', or 'cuda'

    Returns:
        List[List]: [[start_time, end_time, speaker_id], ...]
    """
    from utils import merge_segments
    if not os.path.exists(audio_file):
        raise FileNotFoundError(f"Audio file not found: {audio_file}")

    # Retrieve HF token
    try:
        hf_token = os.environ["HF_TOKEN"]
    except Exception as e:
        raise RuntimeError(f"Could not retrieve HuggingFace token: {e}")

    # Pick device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load pipeline
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token
    )
    if device == "cuda":
        pipeline = pipeline.to(torch.device("cuda"))

    # Run diarization
    diarization = pipeline(audio_file)

    # Collect segments
    segments = []
    for segment, _, speaker in diarization.itertracks(yield_label=True):
        segments.append([
            round(segment.start, 2),
            round(segment.end, 2),
            speaker
        ])

    return merge_segments(segments)
