import math, torch, torchaudio
import torch.nn.functional as F
from speechbrain.inference.speaker import EncoderClassifier

class Embedding:
    def __init__(self, model_source="speechbrain/spkrec-ecapa-voxceleb"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.classifier = EncoderClassifier.from_hparams(
            source=model_source,
            run_opts={"device": self.device},
        )

    def _load_mono_16k(self, path, target_sr=16000):
        wav, sr = torchaudio.load(path)
        if wav.size(0) > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != target_sr:
            wav = torchaudio.transforms.Resample(sr, target_sr)(wav)
        return wav.squeeze(0).float(), target_sr

    def _ensure_min_len(self, wav, min_samples):
        T = wav.numel()
        if T >= min_samples:
            return wav, T, T
        reps = math.ceil(min_samples / max(1, T))
        w2 = wav.repeat(reps)[:min_samples]
        return w2, T, min_samples

    def _embed_file(self, path, min_sec=1.0, sr=16000):
        wav, _ = self._load_mono_16k(path, sr)
        wav, orig_len, pad_len = self._ensure_min_len(wav, int(min_sec * sr))
        batch = wav.unsqueeze(0).to(self.device)
        wav_lens = torch.tensor([orig_len / pad_len], device=self.device)
        with torch.no_grad():
            emb = self.classifier.encode_batch(batch, wav_lens=wav_lens)
        return emb.squeeze().cpu()

    def score_similarity(self, path1: str, path2: str, threshold: float = 0.65):
        e1 = self._embed_file(path1)
        e2 = self._embed_file(path2)
        sim = F.cosine_similarity(e1.unsqueeze(0), e2.unsqueeze(0), dim=-1).item()
        return sim > threshold, sim
