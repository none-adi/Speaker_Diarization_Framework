from generate_transcript import generate_segmented_transcript
import pandas as pd
import argparse
import warnings
import os
import glob
from pathlib import Path
import subprocess
import shutil

# Check if ffmpeg exists

if __name__ == "__main__":
    if shutil.which("ffmpeg") is None:
        print("ffmpeg not found. Installing...")
        subprocess.run(["sudo", "apt", "update", "-y"])
        subprocess.run(["sudo", "apt", "install", "-y", "ffmpeg"])
    else:
        print("ffmpeg is already installed.")
    parser = argparse.ArgumentParser(description="Generate a segmented transcript from an audio file.")
    parser.add_argument('-i', '--input', type=str, required=True, help='Path to the input audio file.')
    parser.add_argument('--nmin', type=int, default=None, help='Minimum number of speakers for diarization.')
    parser.add_argument('--nmax', type=int, default=None, help='Maximum number of speakers for diarization.')
    args = parser.parse_args()

    audio_file_path = args.input

    data = pd.DataFrame(columns=["start_time", "end_time", "speaker", "text"])
    # Assuming generate_segmented_transcript can accept min_speakers and max_speakers
    transcript = generate_segmented_transcript(
        audio_file_path, 
        nmin=args.nmin, 
        nmax=args.nmax
    )
    
    transcript_data = []

    for segment in transcript:
        start_time, end_time, speaker, text = segment
        print(f"[{start_time:.3f} - {end_time:.3f}] {speaker}: {text}")
        transcript_data.append({"start_time": start_time, "end_time": end_time, "speaker": speaker, "text": text})

    for i, (start, end, speaker, text) in enumerate(transcript):
        transcript[i] = (start, end, speaker.lower(), text)

    if transcript_data:
        data = pd.DataFrame(transcript_data)

    # Save the DataFrame to a CSV file
    data.to_csv("audio_file_name.csv", index=False)
    # delete all the wav files in the current directory
    input_filename = os.path.basename(audio_file_path)  # just the filename

    # the input file path you passed
    input_file = Path(audio_file_path)

    # directory where wav files are stored
    data_dir = input_file.parent  

    # only the filename (e.g., "segment_SPEAKER_01_17610ms_19420ms.wav")
    input_filename = input_file.name  

    # iterate over all wav files in the data folder
    for file_path in data_dir.glob("*.wav"):
        if file_path.name != input_filename:  # skip the input file
            try:
                file_path.unlink()
                print(f"Deleted file: {file_path}")
            except Exception as e:
                print(f"Error deleting {file_path}: {e}")
        else:
            print(f"Skipped file: {file_path}")
