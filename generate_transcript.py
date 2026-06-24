import torchaudio
import os
import torch
import numpy as np
from asteroid.models import ConvTasNet
from utils import (
    find_overlaps,
    merge_touching_segments,
    _merge_same_speaker,
    remove_micro_segments,

)
from clean import enhance_audio_inplace
from embedding import Embedding
from diarize_audio import diarize_audio_segments
from load_whisper import Whisper



def separate_audio_sources(audio_file_path, output_dir=None):
    """
    Separate mixed audio into individual sources using ConvTasNet.

    Args:
        audio_file_path (str): Path to the mixed audio file
        output_dir (str, optional): Directory to save separated files

    Returns:
        tuple: Paths to separated audio files (source_1_path, source_2_path)
    """

    if output_dir is None:
        output_dir = os.path.dirname(audio_file_path) or '.'

    print("Loading ConvTasNet model...")
    # Load the pre-trained model
    model = ConvTasNet.from_pretrained("JorisCos/ConvTasNet_Libri2Mix_sepclean_16k")

    print(f"Loading audio file: {audio_file_path}")
    # Load the mixed audio file
    mixture_waveform, sample_rate = torchaudio.load(audio_file_path)

    print(f"Original sample rate: {sample_rate} Hz")
    print(f"Audio shape: {mixture_waveform.shape}")

    # Ensure 16kHz sample rate
    if sample_rate != 16000:
        print("Resampling to 16kHz...")
        resampler = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)
        mixture_waveform = resampler(mixture_waveform)
        sample_rate = 16000

    # Convert to mono if stereo
    if mixture_waveform.shape[0] > 1:
        print("Converting to mono...")
        mixture_waveform = torch.mean(mixture_waveform, dim=0, keepdim=True)

    # Ensure proper batch dimension
    if mixture_waveform.ndim == 1:
        mixture_waveform = mixture_waveform.unsqueeze(0)

    print("Separating audio sources...")
    # Separate the sources
    with torch.no_grad():  # Save memory during inference
        separated_waveforms = model.separate(mixture_waveform)

    print(f"Separation complete! Shape: {separated_waveforms.shape}")

    # Extract individual sources
    source_1 = separated_waveforms[0, 0, :]
    source_2 = separated_waveforms[0, 1, :]

    # Generate output filenames
    base_name = os.path.splitext(os.path.basename(audio_file_path))[0]
    source_1_path = os.path.join(output_dir, f"{base_name}_source_1.wav")
    source_2_path = os.path.join(output_dir, f"{base_name}_source_2.wav")

    # Save separated sources
    torchaudio.save(source_1_path, source_1.unsqueeze(0).cpu(), sample_rate)
    torchaudio.save(source_2_path, source_2.unsqueeze(0).cpu(), sample_rate)

    print(f"Saved separated sources:")
    print(f"  Source 1: {source_1_path}")
    print(f"  Source 2: {source_2_path}")

    return source_1_path, source_2_path


def generate_segmented_transcript(audio_file: str, output_dir: str = None, nmin: int = 2 ,nmax: int = 5  ):
    """
    Generate transcript with speaker diarization.
    Args:
        audio_file (str): Path to the wav file
        output_dir (str, optional): Directory to save temporary segments
    Returns:
        List[List]: [[start_time, end_time, speaker_id, text], ...]
    """
    full_waveform, full_sr = torchaudio.load(audio_file)

    if output_dir is None:
        output_dir = os.path.dirname(audio_file) or '.'

    overlaps = find_overlaps(audio_file)
    segments = diarize_audio_segments(audio_file)

    # Process overlaps using source separation
    overlap_results = []
    for overlap in overlaps:
        start_time, end_time, speaker1, speaker2 = overlap

        # Create temporary overlap audio file
        waveform, sample_rate = torchaudio.load(audio_file)
        start_sample = int(start_time * sample_rate)
        end_sample = int(end_time * sample_rate)
        overlap_waveform = waveform[:, start_sample:end_sample]

        overlap_file_path = os.path.join(output_dir, f"overlap_{start_time}_{end_time}.wav")
        torchaudio.save(overlap_file_path, overlap_waveform, sample_rate)

        source_1_path, source_2_path = separate_audio_sources(overlap_file_path, output_dir)

        # Add to overlap results (store paths for later speaker assignment)
        overlap_results.append([start_time, end_time, [speaker1, speaker2], source_1_path, source_2_path])

    # Get total audio duration
    waveform, sample_rate = torchaudio.load(audio_file)
    total_duration = waveform.shape[1] / sample_rate

    # Create list of all time intervals (0 to total_duration) minus overlap regions
    overlap_intervals = [(start_time, end_time) for start_time, end_time, _, _, _ in overlap_results]

    # Find non-overlapping regions
    non_overlap_regions = []
    current_time = 0.0

    # Sort overlaps by start time
    sorted_overlaps = sorted(overlap_intervals)

    for overlap_start, overlap_end in sorted_overlaps:
        if current_time < overlap_start:
            non_overlap_regions.append((current_time, overlap_start))
        current_time = max(current_time, overlap_end)

    # Add final region if needed
    if current_time < total_duration:
        non_overlap_regions.append((current_time, total_duration))

    # Process non-overlapping regions
    results = []
    for region_start, region_end in non_overlap_regions:
        # Find which speaker is active in this region from segments
        for seg_start, seg_end, speaker in segments:
            # Check if segment overlaps with this non-overlapping region
            if seg_start < region_end and seg_end > region_start:
                # Find the intersection
                actual_start = max(region_start, seg_start)
                actual_end = min(region_end, seg_end)

                if actual_start < actual_end:  # Valid intersection
                    # Transcribe this portion
                    text = " "
                    results.append([actual_start, actual_end, speaker, text])

    # Get list of speakers from non-overlapping regions
    non_overlap_speakers = list(set([result[2] for result in results]))

    # Create reference audio files for each non-overlapping speaker
    speaker_reference_files = {}
    for speaker_id in non_overlap_speakers:
        # Find the longest segment for this speaker
        speaker_segments = [result for result in results if result[2] == speaker_id]
        if speaker_segments:
            # Get the longest segment for better speaker representation
            longest_segment = max(speaker_segments, key=lambda x: x[1] - x[0])
            start_time, end_time = longest_segment[0], longest_segment[1]

            # Create reference audio file for this speaker
            waveform, sample_rate = torchaudio.load(audio_file)
            start_sample = int(start_time * sample_rate)
            end_sample = int(end_time * sample_rate)
            speaker_waveform = waveform[:, start_sample:end_sample]

            reference_file_path = os.path.join(output_dir, f"reference_{speaker_id}_{start_time}_{end_time}.wav")
            torchaudio.save(reference_file_path, speaker_waveform, sample_rate)

            speaker_reference_files[speaker_id] = reference_file_path

    # Collect all audio segments with speaker assignments
    all_audio_segments = []
    embed_model = Embedding()
    # Add non-overlapping segments to the collection
    for start_time, end_time, speaker, text in results:
      # times (s) -> samples (int), with clamping
      start_sample = max(0, int(round(start_time * full_sr)))
      end_sample = min(full_waveform.shape[1], int(round(end_time * full_sr)))

      segment_waveform = full_waveform[:, start_sample:end_sample]
      if segment_waveform.numel() == 0:
          # skip empty slices (can happen due to rounding/clamping)
          continue

      # use millisecond timestamps to keep filenames readable & unique
      start_ms = int(round(start_time * 1000))
      end_ms   = int(round(end_time * 1000))
      seg_name = f"segment_{speaker}_{start_ms}ms_{end_ms}ms.wav"
      seg_path = os.path.join(output_dir, seg_name)

      torchaudio.save(seg_path, segment_waveform, full_sr)

      all_audio_segments.append([start_time, end_time, speaker, seg_path])

    # Assign speakers to overlap results and add to collection
    for start_time, end_time, original_speakers, source_1_path, source_2_path in overlap_results:
        speaker1, speaker2 = original_speakers

        # Check if both speakers exist in reference files
        available_speakers = []
        # speaker_embeddings = {}

        if speaker1 in speaker_reference_files:
            available_speakers.append(speaker1)

        if speaker2 in speaker_reference_files:
            available_speakers.append(speaker2)

        # Assign speakers based on similarity
        if len(available_speakers) == 2:

            s1 = embed_model.score_similarity(source_1_path, speaker_reference_files[speaker1])
            s2 = embed_model.score_similarity(source_2_path, speaker_reference_files[speaker2])
            s3 = embed_model.score_similarity(source_1_path, speaker_reference_files[speaker2])
            s4 = embed_model.score_similarity(source_2_path, speaker_reference_files[speaker1])

            if(s1 + s2 > s3 + s4):
                source_1_speaker = speaker1
                source_2_speaker = speaker2
            else:
                source_1_speaker = speaker2
                source_2_speaker = speaker1

        elif len(available_speakers) == 1:
            # Only one speaker has reference, assign based on similarity
            available_speaker = available_speakers[0]
            unavailable_speaker = speaker1 if speaker1 != available_speaker else speaker2

            s1 = embed_model.score_similarity(source_1_path, speaker_reference_files[available_speaker])
            s2 = embed_model.score_similarity(source_2_path, speaker_reference_files[available_speaker])

            if s1 > s2:
                source_1_speaker = available_speaker
                source_2_speaker = unavailable_speaker
                speaker_reference_files[unavailable_speaker] = source_2_path
            else:
                source_1_speaker = unavailable_speaker
                source_2_speaker = available_speaker
                speaker_reference_files[unavailable_speaker] = source_1_path

        else:
            # Neither speaker has reference, create new speaker IDs and add references
            existing_speaker_count = len(set(speaker_reference_files))

            source_1_speaker = speaker1
            source_2_speaker = speaker2

            # Add both as reference files
            speaker_reference_files[source_1_speaker] = source_1_path
            speaker_reference_files[source_2_speaker] = source_2_path

        # Add both sources to audio segments collection (with their individual file paths)
        all_audio_segments.append([start_time, end_time, source_1_speaker, source_1_path])
        all_audio_segments.append([start_time, end_time, source_2_speaker, source_2_path])

    # Sort by ascending for both start and end time
    from operator import itemgetter
    all_audio_segments.sort(key=itemgetter(2, 0))

    merged_segments = merge_touching_segments(
      all_audio_segments,
      output_dir="./data",   # where to save merged audio files
      eps=1e-3,                         # tolerance for "touching" in seconds
      resample_to=16000                 # optional: unify sample rate of merged files
    )

    merged_segments_mid = _merge_same_speaker(merged_segments)
    merged_segments_end = remove_micro_segments(merged_segments_mid)

    for _, _, _, aud in merged_segments_end:
        enhance_audio_inplace(aud, "loud")

    final_results = []
    transcriber = Whisper()
    for start_time, end_time, speaker, merged_audio_path in merged_segments_end:
        text = transcriber.transcribe_audio(merged_audio_path)
        final_results.append([start_time, end_time, speaker, text])

    # Sort results by start_time
    final_results.sort(key=itemgetter(0, 1, 2, 3))
    return final_results