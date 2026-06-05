import argparse
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

from data import VoiceBankDemandDataset
from evaluate import load_checkpoint, build_model
from utils import compute_snr, compute_si_sdr, waveform_to_spectrogram


def save_wav(path: Path, tensor: torch.Tensor, sample_rate: int = 16000):
    arr = tensor.detach().cpu().numpy().flatten()
    sf.write(str(path), arr, sample_rate)


def save_spectrogram(path: Path, waveform: torch.Tensor, n_fft=512, hop_length=128, win_length=512):
    spec = waveform_to_spectrogram(waveform.unsqueeze(0), n_fft=n_fft, hop_length=hop_length, win_length=win_length)
    mag = spec.abs().squeeze(0).numpy()
    plt.figure(figsize=(6, 4))
    plt.imshow(20 * np.log10(mag + 1e-8), origin="lower", aspect="auto", cmap="magma")
    plt.colorbar(format='%+2.0f dB')
    plt.title(path.name)
    plt.tight_layout()
    plt.savefig(str(path))
    plt.close()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model", default="residual", choices=["residual", "unet"]) 
    p.add_argument("--out-dir", default="eval_examples")
    p.add_argument("--num-examples", type=int, default=5)
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {"n_fft": 512, "hop_length": 128, "win_length": 512}

    model = build_model(args.model, device)
    load_checkpoint(Path(args.checkpoint), model)
    model.eval()

    dataset = VoiceBankDemandDataset(args.data_root, subset="test")

    results = []
    for i in range(min(args.num_examples, len(dataset))):
        noisy, clean = dataset[i]
        noisy_b = noisy.unsqueeze(0)
        with torch.no_grad():
            # reuse the same denoising pipeline as evaluate.py
            noisy = noisy_b.to(device)
            from evaluate import denoise_batch
            est = denoise_batch(model, noisy, config, device)
        est = est.squeeze(0)

        snr = compute_snr(clean.unsqueeze(0), est.unsqueeze(0)).item()
        si_sdr = compute_si_sdr(clean.unsqueeze(0), est.unsqueeze(0)).item()

        base = out_dir / f"sample_{i:02d}"
        save_wav(base.with_name(base.name + "_clean.wav"), clean)
        save_wav(base.with_name(base.name + "_noisy.wav"), noisy_b.squeeze(0))
        save_wav(base.with_name(base.name + "_est.wav"), est)

        save_spectrogram(base.with_name(base.name + "_clean_spec.png"), clean)
        save_spectrogram(base.with_name(base.name + "_noisy_spec.png"), noisy_b.squeeze(0))
        save_spectrogram(base.with_name(base.name + "_est_spec.png"), est)

        results.append({"idx": i, "snr": snr, "si_sdr": si_sdr, "base": base})
        print(f"Saved sample {i:02d}: SNR={snr:.3f} dB, SI-SDR={si_sdr:.3f} dB")

    # find best/worst by SNR
    results_sorted = sorted(results, key=lambda x: x["snr"]) 
    worst = results_sorted[0]
    best = results_sorted[-1]

    print("\nBest example:")
    print(f"  idx={best['idx']}, SNR={best['snr']:.3f}, SI-SDR={best['si_sdr']:.3f}")
    print(f"  files: {best['base'].name}_clean.wav, {best['base'].name}_noisy.wav, {best['base'].name}_est.wav")

    print("\nWorst example:")
    print(f"  idx={worst['idx']}, SNR={worst['snr']:.3f}, SI-SDR={worst['si_sdr']:.3f}")
    print(f"  files: {worst['base'].name}_clean.wav, {worst['base'].name}_noisy.wav, {worst['base'].name}_est.wav")


if __name__ == "__main__":
    main()
