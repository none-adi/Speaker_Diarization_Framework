
### INSTRUCTIONS TO RUN
    
    conda create -n myenv python=3.10 -y
    conda activate myenv
    sudo apt update
    sudo apt install -y build-essential
    pip install -r requirements.txt
    python generate_prediction.py -i ./data/example_file.wav --nmin 2 —nmax 5





This project contains several Python scripts in the `src` directory to perform speaker diarization, separate overlapping speech, and generate a segmented transcript from an audio file.

Here is a detailed summary of the functions in each file:

### [`src/generate_transcript.py`](src/generate_transcript.py)

This is the main script for processing the audio file. It orchestrates the entire workflow from source separation to final segmented output.

- #### `separate_audio_sources(audio_file_path, output_dir=None)`
  - **Purpose**: Separates a single audio file that may contain overlapping speech into two distinct audio sources.
  - **Process**:
    1.  Loads the `ConvTasNet_Libri2Mix_sepclean_8k` model from the `asteroid` library, which is pre-trained for speech separation.
    2.  Loads the input audio file, resamples it to 8kHz (as required by the model), and converts it to a mono channel.
    3.  The model processes the audio and outputs two separated audio streams.
    4.  Each stream is saved as a separate `.wav` file.
  - **Parameters**:
    - `audio_file_path` (str): Path to the input audio file.
    - `output_dir` (str, optional): Directory to save the separated audio files. Defaults to a temporary directory.
  - **Returns**: A tuple containing the file paths of the two new separated audio files.

- #### `generate_segmented_transcript(audio_file: str, output_dir: str = None, nmin: int = 2, nmax: int = 5)`
  - **Purpose**: The main function that manages the entire transcription and diarization process.
  - **Process**:
    1.  **Find Overlaps**: Calls `utils.find_overlaps` to identify time segments where multiple speakers are talking at once.
    2.  **Separate Overlaps**: For each overlapping segment, it extracts the audio and uses `separate_audio_sources` to split it into two sources.
    3.  **Diarize Non-Overlapping Parts**: It creates a temporary audio file containing only the non-overlapping (clean) parts of the original audio and runs speaker diarization on it using `diarize_audio.diarize_audio_segments`.
    4.  **Create Speaker References**: From the diarized clean segments, it creates a short reference audio clip for each unique speaker.
    5.  **Assign Speakers to Separated Sources**: It uses a speaker recognition model (`speechbrain/spkrec-ecapa-voxceleb`) to compare the separated sources from the overlapping parts against the speaker reference clips, assigning the correct speaker label to each.
    6.  **Generate Final Segments**: It combines the diarized segments from the clean parts and the newly speaker-assigned segments from the overlapping parts. It then saves each individual speech turn as a separate `.wav` file.
  - **Parameters**:
    - `audio_file` (str): Path to the input audio file.
    - `output_dir` (str, optional): Directory to save all output files. Defaults to a temporary directory.
    - `nmin` (int): Minimum number of speakers to detect.
    - `nmax` (int): Maximum number of speakers to detect.
  - **Returns**: A list of dictionaries, where each dictionary represents a segment and contains `start`, `end`, `speaker`, and `segment_file` (the path to the segment's audio file).

### [`src/utils.py`](src/utils.py)

This file contains various helper functions for audio manipulation and segment processing.

- #### `merge_segments(segments)`
  - **Purpose**: Merges consecutive diarization segments that belong to the same speaker.
  - **Parameters**:
    - `segments` (pyannote.core.Annotation): The raw diarization result from a `pyannote` pipeline.
  - **Returns**: A list of lists, where each inner list is `[start_time, end_time, speaker_id]`.

- #### `find_overlaps(audio_file: str, hf_token_name: str = 'HF_TOKEN', device: str = "auto")`
  - **Purpose**: Identifies time intervals in an audio file where more than one person is speaking simultaneously.
  - **Process**: It uses the `pyannote/speaker-diarization-3.1` pipeline to perform diarization and then extracts the periods of overlapping speech from the result.
  - **Parameters**:
    - `audio_file` (str): Path to the input audio file.
    - `hf_token_name` (str): The name of the environment variable holding the Hugging Face token.
    - `device` (str): The device to run the model on (`"cuda"`, `"cpu"`, or `"auto"`).
  - **Returns**: A list of tuples, where each tuple is `(start_time, end_time)` of an overlap.

- #### `_to_mono(waveform: torch.Tensor)`
  - **Purpose**: A private helper function to convert a stereo PyTorch tensor waveform to mono by averaging the channels.

- #### `_resample(waveform: torch.Tensor, sr_in: int, sr_out: int)`
  - **Purpose**: A private helper function to resample a waveform from an input sample rate to a target sample rate using `torchaudio`.

- #### `merge_audios(audio_path_1: str, audio_path_2: str, output_path: str, resample_to: int = None)`
  - **Purpose**: Concatenates two audio files into a single file.

- #### `merge_touching_segments(segments: List[List], output_dir: str, eps: float = 1e-3, resample_to: int = None)`
  - **Purpose**: Takes a list of audio segments and merges adjacent segments from the same speaker if the time gap between them is smaller than a threshold (`eps`). This helps to create longer, more coherent audio clips instead of many small ones.

### [`src/diarize_audio.py`](src/diarize_audio.py)

This script is dedicated to the speaker diarization task.

- #### `diarize_audio_segments(audio_file: str, hf_token_name: str = "HF_TOKEN", device: str = "auto")`
  - **Purpose**: Performs speaker diarization on an audio file to determine who spoke and when.
  - **Process**:
    1.  Loads the `pyannote/speaker-diarization-3.1` pipeline from Hugging Face. This requires an access token.
    2.  Runs the pipeline on the provided audio file.
    3.  Processes the pipeline's output to create a clean list of segments.
  - **Parameters**:
    - `audio_file` (str): Path to the input audio file.
    - `hf_token_name` (str): The name of the environment variable holding the Hugging Face token (e.g., 'HF_TOKEN').
    - `device` (str): The device to run the model on (`"cuda"`, `"cpu"`, or `"auto"`).
  - **Returns**: A list of lists, where each inner list represents a segment and contains