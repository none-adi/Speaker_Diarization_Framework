import os, tempfile, subprocess, shutil

def enhance_audio_inplace(
    path: str,
    preset: str = "speech_clean",   # "speech_clean", "loud", or "auto_level"
    target_sr: int | None = None,   # e.g., 16000 for ASR
    target_channels: int | None = None  # e.g., 1 for mono
) -> str:
    """
    Enhance speech audio in-place using ffmpeg:
      - speech_clean: HPF/LFP + denoise + EQ + compressor + loudness normalize
      - loud: loudness normalize only
      - auto_level: adaptive leveling + loudness normalize

    Replaces the original file atomically. Returns the same path.
    """
    filters = {
        "speech_clean": (
            "highpass=f=80,lowpass=f=12000,"
            "afftdn=nr=12,"
            "equalizer=f=350:t=q:w=1:g=-3,"
            "equalizer=f=4000:t=q:w=1:g=3,"
            "acompressor=threshold=-21dB:ratio=3:attack=8:release=200,"
            "loudnorm=I=-16:LRA=11:TP=-1.5"
        ),
        "loud": "loudnorm=I=-16:LRA=11:TP=-1.5",
        "auto_level": "dynaudnorm=f=150:g=15:m=5:s=10,loudnorm=I=-16:LRA=11:TP=-1.5",
    }
    if preset not in filters:
        raise ValueError(f"Unknown preset '{preset}'")

    dir_, base = os.path.split(path)
    suffix = os.path.splitext(base)[1] or ".wav"
    fd, tmp_path = tempfile.mkstemp(dir=dir_ or ".", suffix=suffix)
    os.close(fd)

    try:
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-i", path, "-af", filters[preset]
        ]
        if target_sr is not None:
            cmd += ["-ar", str(target_sr)]
        if target_channels is not None:
            cmd += ["-ac", str(target_channels)]
        cmd += [tmp_path]

        subprocess.run(cmd, check=True)
        os.replace(tmp_path, path)  # atomic swap
        return path
    except Exception as e:
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        raise e
