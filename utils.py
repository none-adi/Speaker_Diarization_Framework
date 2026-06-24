from typing import List, Tuple
import os
import math
import uuid
import torchaudio
import torch
import librosa

def merge_segments(segments):

    if not segments:
        return []

    merged_segments = []
    current_segment = list(segments[0])  # Create a copy of the first segment

    for i in range(1, len(segments)):
        if segments[i][2] == current_segment[2]:  # Same speaker
            current_segment[1] = segments[i][1]
        else:
            # Different speaker, add the completed segment and start a new one
            merged_segments.append(current_segment)
            current_segment = list(segments[i])  # Create a copy of the new segment

    # Add the last segment
    merged_segments.append(current_segment)

    return merged_segments

def find_overlaps(audio_file: str,
                  hf_token_name: str = 'HF_TOKEN',
                  device: str = "auto") -> List[List]:

    """
    Find overlapping intervals from a wav file where multiple speakers
    are talking at the same time.

    Args:
        audio_file (str): Path to the input wav file
        hf_token_name (str): HuggingFace token name (default: 'HF_TOKEN')
        device (str): 'auto', 'cpu', or 'cuda'

    Returns:
        List[List]: Overlap intervals as
                    [start_time, end_time, speaker1, speaker2]
    """
    from diarize_audio import diarize_audio_segments
    # Run diarization
    # Directly call the updated diarize_audio_segments function
    segments = diarize_audio_segments(audio_file,
                                    device=device)

    # Sort by start time (using the start time, index 0)
    segments_sorted = sorted(segments, key=lambda x: x[0])
    overlaps = []
    active = [] # Keep track of currently active segments

    for seg in segments_sorted:
        start, end, speaker = seg # Unpack segment
        # Remove finished segments from active list
        active = [a for a in active if a[1] > start] # Compare with end time (index 1) of active segments

        # Check overlaps with currently active segments
        for a in active:
            active_start, active_end, active_speaker = a # Unpack active segment
            overlap_start = max(start, active_start)
            overlap_end = min(end, active_end)
            if overlap_start < overlap_end:  # valid overlap
                overlaps.append([
                    round(overlap_start, 2),
                    round(overlap_end, 2),
                    active_speaker,   # speaker from active
                    speaker # current speaker
                ])

        # Add current segment to active list
        active.append(seg)

    # Sort overlaps by start time for consistent output
    overlaps.sort(key=lambda x: x[0])

    return overlaps


def _to_mono(waveform: torch.Tensor) -> torch.Tensor:
    """[C, T] -> [1, T] by averaging channels if needed."""
    if waveform.dim() != 2:
        raise ValueError("Expected waveform shape [channels, time].")
    if waveform.shape[0] == 1:
        return waveform
    return waveform.mean(dim=0, keepdim=True)

def _resample(waveform: torch.Tensor, sr_in: int, sr_out: int) -> torch.Tensor:
    """Resample waveform [C, T] from sr_in to sr_out if needed."""
    if sr_in == sr_out:
        return waveform
    res = torchaudio.transforms.Resample(orig_freq=sr_in, new_freq=sr_out)
    return res(waveform)

def merge_audios(audio_path_1: str, audio_path_2: str, output_path: str, resample_to: int = None) -> str:
    """
    Concatenate two audio files end-to-end and write to output_path.
    - If sample rates differ, resample the second to the first (or to `resample_to` if provided).
    - Converts to mono to avoid channel-mismatch issues.
    Returns the output_path.
    """
    w1, sr1 = torchaudio.load(audio_path_1)
    w2, sr2 = torchaudio.load(audio_path_2)

    # Decide target SR
    target_sr = resample_to if resample_to is not None else sr1

    # Convert to mono
    w1 = _to_mono(w1)
    w2 = _to_mono(w2)

    # Resample both to target SR (to be safe & consistent)
    w1 = _resample(w1, sr1, target_sr)
    w2 = _resample(w2, sr2, target_sr)

    # Concatenate on time axis
    merged = torch.cat([w1, w2], dim=1)

    # Ensure output dir exists
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    torchaudio.save(output_path, merged, target_sr)
    return output_path

def merge_touching_segments(
    segments: List[List],
    output_dir: str,
    eps: float = 1e-3,
    resample_to: int = None
) -> List[List]:
    """
    Merge consecutive segments for each speaker when end_time of one equals start_time of the next
    (within tolerance `eps`), and write merged audio files.

    Input/Output item format: [start_time, end_time, speaker_id, audio_path]

    Args:
        segments: list of [start_time, end_time, speaker_id, audio_path]
        output_dir: directory to write merged audio files
        eps: time equality tolerance (seconds)
        resample_to: optional target sample rate for merged files

    Returns:
        A new list of segments with touching ones merged per speaker.
    """
    if not segments:
        return []

    os.makedirs(output_dir, exist_ok=True)

    # Sort by (speaker_id asc, start_time asc)
    segs = sorted(segments, key=lambda x: (x[2], x[0], x[1]))

    merged_output: List[List] = []

    # Walk through segments grouped by speaker
    i = 0
    n = len(segs)
    while i < n:
        start_i, end_i, spk_i, path_i = segs[i]
        group_start = float(start_i)
        group_end = float(end_i)
        group_paths = [path_i]
        speaker = spk_i

        j = i + 1
        while j < n:
            start_j, end_j, spk_j, path_j = segs[j]
            # Same speaker and touching boundary?
            if spk_j == speaker and math.isclose(group_end, start_j, rel_tol=0.0, abs_tol=eps):
                # extend group
                group_end = float(end_j)
                group_paths.append(path_j)
                j += 1
            else:
                break

        # Now we have a group for this speaker from group_start -> group_end
        if len(group_paths) == 1:
            # No merge needed; keep original
            merged_output.append([group_start, group_end, speaker, group_paths[0]])
        else:
            # Merge audio files pairwise using merge_audios
            # Build final output filename
            start_ms = int(round(group_start * 1000))
            end_ms = int(round(group_end * 1000))
            final_name = f"merged_{speaker}_{start_ms}ms_{end_ms}ms.wav"
            final_path = os.path.join(output_dir, final_name)

            # Iterative pairwise merge to a temp, then move to final
            tmp_path = os.path.join(output_dir, f"__tmp_{uuid.uuid4().hex}.wav")
            # First merge: 0 + 1 -> tmp
            merge_audios(group_paths[0], group_paths[1], tmp_path, resample_to=resample_to)
            # Continue merging the rest into tmp
            for k in range(2, len(group_paths)):
                next_tmp = os.path.join(output_dir, f"__tmp_{uuid.uuid4().hex}.wav")
                merge_audios(tmp_path, group_paths[k], next_tmp, resample_to=resample_to)
                try:
                    os.remove(tmp_path)
                except Exception:
                    pass
                tmp_path = next_tmp

            # Move last tmp to final_path (or overwrite)
            if os.path.exists(final_path):
                try:
                    os.remove(final_path)
                except Exception:
                    pass
            os.replace(tmp_path, final_path)

            merged_output.append([group_start, group_end, speaker, final_path])

        # advance
        i = j

    return merged_output



Seg = Tuple[float, float, str]  # (start, end, speaker_id)

def _dur(s: Seg) -> float:
    return max(0.0, s[1] - s[0])

def _merge_same_speaker(segs: List[List]) -> List[List]:
    """
    Merge consecutive segments for each speaker when end_time of one equals start_time of the next
    (within tolerance `eps`), preserving the 4th element (e.g., audio path).

    Input/Output item format: [start_time, end_time, speaker_id, ...]
    """
    if not segs: return []
    # Sort by (speaker_id asc, start_time asc)
    segs = sorted(segs, key=lambda x: (x[2], x[0]))
    out = [list(segs[0])] # Make a mutable copy
    for seg in segs[1:]:
        st, en, spk = seg[0:3] # Only unpack the first 3 elements for logic
        pst, pen, pspk = out[-1][0:3] # Only unpack the first 3 elements for logic
        if spk == pspk and st <= pen + 1e-3:  # adjacent or touching (with a small tolerance)
            out[-1][1] = max(pen, en)
            # Keep the 4th element from the *last* segment merged into this one
            # (assuming the 4th element is the path to the audio representing this span)
            if len(seg) > 3:
                out[-1][3] = seg[3]
        else:
            out.append(list(seg)) # Add the new segment as is

    # Return as list of lists
    return out

def squash_micro_alternations(
    segs: List[Seg],
    thresh: float = 0.2
) -> List[Seg]:
    """
    Collapse consecutive alternating-speaker micro-turns:
      - Find maximal runs where EVERY segment has duration < thresh AND
        adjacent segments have DIFFERENT speakers.
      - Replace the whole run with ONE segment labeled by context:
          * If left & right neighbors exist and share same speaker -> use that.
          * Else choose the neighbor (left/right) with longer duration.
          * If no neighbors, pick the dominant speaker inside the run (by summed dur).
    Returns a new list of (start, end, speaker_id).
    """
    if not segs: return []

    segs = sorted(segs, key=lambda x: (x[0], x[1]))
    n = len(segs)
    out: List[Seg] = []
    i = 0

    while i < n:
        st_i, en_i, spk_i = segs[i]
        # Start a block if this seg is "micro"
        if _dur(segs[i]) < thresh:
            j = i + 1
            # grow while: every seg < thresh AND alternating speakers
            while j < n and _dur(segs[j]) < thresh and segs[j][2] != segs[j-1][2]:
                j += 1
            # if we have at least two micro segments alternating, squash
            if j - i >= 2:
                block = segs[i:j]
                block_start, block_end = block[0][0], block[-1][1]
                # context neighbors
                left = out[-1] if out else None
                right = segs[j] if j < n else None

                # choose target speaker
                target_spk = None
                if left and right and left[2] == right[2]:
                    target_spk = left[2]
                elif left and right:
                    target_spk = left[2] if _dur(left) >= _dur(right) else right[2]
                elif left:
                    target_spk = left[2]
                elif right:
                    target_spk = right[2]
                else:
                    # no neighbors: pick dominant speaker inside the block
                    agg = {}
                    for a, b, s in block:
                        agg[s] = agg.get(s, 0.0) + (b - a)
                    target_spk = max(agg.items(), key=lambda kv: kv[1])[0]

                out.append((block_start, block_end, target_spk))
                i = j
                continue
        # default: keep segment as-is
        out.append(segs[i])
        i += 1

    # final tidy merge of adjacent same-speaker segments
    # Note: This needs to be adjusted if preserving the 4th element is crucial here too.
    # For now, it returns 3-element tuples.
    return _merge_same_speaker_3elem(out)

def _merge_same_speaker_3elem(segs: List[Seg]) -> List[Seg]:
    """
    Merge consecutive segments for each speaker when end_time of one equals start_time of the next
    (within tolerance `eps`). Input/Output item format: [start_time, end_time, speaker_id]
    """
    if not segs: return []
    segs = sorted(segs, key=lambda x: (x[0], x[1]))
    out = [list(segs[0])]
    for st, en, spk in segs[1:]:
        pst, pen, pspk = out[-1]
        if spk == pspk and st <= pen:  # adjacent or touching
            out[-1][1] = max(pen, en)
        else:
            out.append([st, en, spk])
    return [(a, b, c) for a, b, c in out]


def remove_micro_segments(segments: List[List], min_dur: float = 0.08) -> List[List]:
    """
    Remove any segment with (end_time - start_time) < min_dur (default 0.08s).

    Input:  segments -> list of [start, end, speaker_id, ...]
    Output: segments -> same list type, with short segments removed
    """
    out: List[List] = []
    for seg in segments:
        start, end = seg[0], seg[1]
        if (end - start) >= min_dur:
            out.append(seg)
    return out