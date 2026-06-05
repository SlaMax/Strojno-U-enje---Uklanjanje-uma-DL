import argparse
from pathlib import Path
import random
import soundfile as sf
import numpy as np
import torch
import torchaudio


def parse_args():
    parser = argparse.ArgumentParser(description="Create synthetic noisy speech dataset")
    parser.add_argument("--clean-dir", required=True, help="Directory with clean speech WAV files")
    parser.add_argument("--noise-dir", required=True, help="Directory with noise WAV files")
    parser.add_argument("--output-root", required=True, help="Output root for synthetic VoiceBank-style dataset")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Target sample rate")
    parser.add_argument("--segment-seconds", type=float, default=4.0, help="Segment length for training examples")
    parser.add_argument("--split", type=float, default=0.9, help="Train/test split fraction for clean files")
    parser.add_argument("--snr-min", type=float, default=-5.0, help="Minimum SNR for noisy mixture")
    parser.add_argument("--snr-max", type=float, default=15.0, help="Maximum SNR for noisy mixture")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    return parser.parse_args()


def load_mono_audio(path: Path, sample_rate: int):
    waveform, sr = torchaudio.load(path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != sample_rate:
        waveform = torchaudio.transforms.Resample(sr, sample_rate)(waveform)
    return waveform.squeeze(0)


def adjust_noise_for_snr(clean, noise, snr_db):
    clean_energy = torch.sum(clean ** 2)
    noise_energy = torch.sum(noise ** 2)
    if noise_energy == 0.0:
        return noise
    target_noise_energy = clean_energy / (10 ** (snr_db / 10.0))
    scale = torch.sqrt(target_noise_energy / noise_energy)
    return noise * scale


def mix_with_noise(clean, noise, sample_rate, snr_db, segment_length):
    if noise.shape[0] < segment_length:
        reps = int(np.ceil(segment_length / noise.shape[0]))
        noise = noise.repeat(reps)[:segment_length]
    start = random.randint(0, noise.shape[0] - segment_length)
    noise_segment = noise[start : start + segment_length]
    noise_scaled = adjust_noise_for_snr(clean, noise_segment, snr_db)
    return clean + noise_scaled


def ensure_folder(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_audio(path: Path, waveform, sample_rate):
    sf.write(str(path), waveform.numpy(), sample_rate)


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    clean_dir = Path(args.clean_dir)
    noise_dir = Path(args.noise_dir)
    assert clean_dir.exists(), f"Clean directory not found: {clean_dir}"
    assert noise_dir.exists(), f"Noise directory not found: {noise_dir}"

    output_root = Path(args.output_root)
    clean_train_dir = ensure_folder(output_root / "clean_trainset_28spk_wav")
    noisy_train_dir = ensure_folder(output_root / "noisy_trainset_28spk_wav")
    clean_test_dir = ensure_folder(output_root / "clean_testset_wav")
    noisy_test_dir = ensure_folder(output_root / "noisy_testset_wav")

    clean_files = sorted([p for p in clean_dir.rglob("*.wav")])
    noise_files = sorted([p for p in noise_dir.rglob("*.wav")])
    assert clean_files, "No clean WAV files found."
    assert noise_files, "No noise WAV files found."

    split_index = int(len(clean_files) * args.split)
    train_clean_files = clean_files[:split_index]
    test_clean_files = clean_files[split_index:]
    if not test_clean_files:
        test_clean_files = train_clean_files[-max(1, len(train_clean_files)//10):]
        train_clean_files = train_clean_files[:-len(test_clean_files)]

    segment_length = int(args.segment_seconds * args.sample_rate)

    def process_files(file_list, clean_out_dir, noisy_out_dir, prefix=""):
        for idx, clean_path in enumerate(file_list, start=1):
            clean_wave = load_mono_audio(clean_path, args.sample_rate)
            if clean_wave.shape[0] < segment_length:
                pad_length = segment_length - clean_wave.shape[0]
                clean_wave = torch.nn.functional.pad(clean_wave, (0, pad_length))
            elif clean_wave.shape[0] > segment_length:
                clean_wave = clean_wave[:segment_length]

            noise_path = random.choice(noise_files)
            noise_wave = load_mono_audio(noise_path, args.sample_rate)
            snr_db = random.uniform(args.snr_min, args.snr_max)
            noisy_wave = mix_with_noise(clean_wave, noise_wave, args.sample_rate, snr_db, segment_length)

            clean_name = f"{prefix}{clean_path.stem}.wav"
            noisy_name = f"{prefix}{clean_path.stem}_snr{int(snr_db)}.wav"
            write_audio(clean_out_dir / clean_name, clean_wave, args.sample_rate)
            write_audio(noisy_out_dir / noisy_name, noisy_wave, args.sample_rate)

    print(f"Writing {len(train_clean_files)} training examples and {len(test_clean_files)} test examples...")
    process_files(train_clean_files, clean_train_dir, noisy_train_dir, prefix="train_")
    process_files(test_clean_files, clean_test_dir, noisy_test_dir, prefix="test_")
    print("Synthetic dataset creation finished.")


if __name__ == "__main__":
    main()
