import random
from pathlib import Path
import torch
import torch.nn.functional as F
import torchaudio
from torch.utils.data import Dataset


def find_dataset_dir(root: Path, patterns):
    for pattern in patterns:
        candidate = root / pattern
        if candidate.exists() and candidate.is_dir():
            return candidate
    return None


class VoiceBankDemandDataset(Dataset):
    def __init__(self, root, subset="train", sample_rate=16000, segment_seconds=4.0):
        self.root = Path(root)
        self.sample_rate = sample_rate
        self.segment_length = int(segment_seconds * sample_rate)

        clean_dirs = {
            "train": ["clean_trainset_28spk_wav", "clean_trainset_wav"],
            "test": ["clean_testset_wav"],
        }
        noisy_dirs = {
            "train": ["noisy_trainset_28spk_wav", "noisy_trainset_wav"],
            "test": ["noisy_testset_wav"],
        }

        self.clean_dir = find_dataset_dir(self.root, clean_dirs[subset])
        self.noisy_dir = find_dataset_dir(self.root, noisy_dirs[subset])

        if self.clean_dir is None or self.noisy_dir is None:
            raise FileNotFoundError(
                f"VoiceBank-DEMAND dataset structure not found under {root}. "
                f"Expected directories: {clean_dirs[subset]} and {noisy_dirs[subset]}"
            )

        clean_files = sorted(self.clean_dir.glob("*.wav"))
        noisy_files = sorted(self.noisy_dir.glob("*.wav"))
        self.pairs = self._match_pairs(clean_files, noisy_files)

        if len(self.pairs) == 0:
            raise RuntimeError("No matching clean/noisy pairs found in dataset directories.")

    @staticmethod
    def _match_pairs(clean_files, noisy_files):
        noisy_map = {p.name: p for p in noisy_files}
        return [(clean, noisy_map[clean.name]) for clean in clean_files if clean.name in noisy_map]

    def __len__(self):
        return len(self.pairs)

    def _load_audio(self, path: Path):
        waveform, sr = torchaudio.load(path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=False)
        else:
            waveform = waveform.squeeze(0)
        if sr != self.sample_rate:
            waveform = torchaudio.transforms.Resample(sr, self.sample_rate)(waveform)
        return waveform

    def _pad_or_truncate(self, tensor: torch.Tensor):
        length = tensor.shape[-1]
        if length == self.segment_length:
            return tensor
        if length > self.segment_length:
            return tensor[..., : self.segment_length]
        pad_size = self.segment_length - length
        return F.pad(tensor, (0, pad_size), "constant", 0.0)

    def __getitem__(self, idx):
        clean_path, noisy_path = self.pairs[idx]
        clean = self._load_audio(clean_path)
        noisy = self._load_audio(noisy_path)
        
        min_len = min(clean.shape[-1], noisy.shape[-1])
        clean = clean[..., :min_len]
        noisy = noisy[..., :min_len]
        
        if min_len < self.segment_length:
            pad_len = self.segment_length - min_len
            clean = torch.nn.functional.pad(clean, (0, pad_len), 'constant', 0.0)
            noisy = torch.nn.functional.pad(noisy, (0, pad_len), 'constant', 0.0)
        elif min_len > self.segment_length:
            start = random.randint(0, min_len - self.segment_length)
            clean = clean[..., start:start + self.segment_length]
            noisy = noisy[..., start:start + self.segment_length]
        
        return noisy, clean
