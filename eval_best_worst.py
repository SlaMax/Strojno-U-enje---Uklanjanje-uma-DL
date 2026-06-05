from pathlib import Path
import torch
from torch.utils.data import DataLoader

from data import VoiceBankDemandDataset
from evaluate import build_model, load_checkpoint, denoise_batch
from utils import compute_snr, compute_si_sdr, waveform_to_spectrogram

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf


def save_wav(path: Path, tensor: torch.Tensor, sample_rate: int = 16000):
    arr = tensor.detach().cpu().numpy().flatten()
    sf.write(str(path), arr, sample_rate)


def save_spectrogram(path: Path, waveform: torch.Tensor, n_fft=512, hop_length=128, win_length=512):
    spec = waveform_to_spectrogram(waveform.unsqueeze(0), n_fft=n_fft, hop_length=hop_length, win_length=win_length)
    mag = spec.abs().squeeze(0).numpy()
    plt.figure(figsize=(8, 4))
    plt.imshow(20 * np.log10(mag + 1e-8), origin="lower", aspect="auto", cmap="magma")
    plt.colorbar(format='%+2.0f dB')
    plt.title(path.name)
    plt.tight_layout()
    plt.savefig(str(path))
    plt.close()


def save_combined_spectrogram(path: Path, noisy: torch.Tensor, est: torch.Tensor, clean: torch.Tensor, n_fft=512, hop_length=128, win_length=512):
    items = [(noisy, "Noisy"), (est, "Estimated"), (clean, "Clean")]
    plt.figure(figsize=(10, 9))
    for i, (waveform, title) in enumerate(items, start=1):
        spec = waveform_to_spectrogram(waveform.unsqueeze(0), n_fft=n_fft, hop_length=hop_length, win_length=win_length)
        mag = spec.abs().squeeze(0).numpy()
        ax = plt.subplot(3, 1, i)
        im = ax.imshow(20 * np.log10(mag + 1e-8), origin="lower", aspect="auto", cmap="magma")
        ax.set_title(title)
        if i < 3:
            ax.set_xticks([])
        else:
            ax.set_xlabel("Time frames")
        ax.set_ylabel("Freq bins")
        plt.colorbar(im, ax=ax, orientation="vertical", fraction=0.05, pad=0.04, format='%+2.0f dB')
    plt.tight_layout()
    plt.savefig(str(path))
    plt.close()


def main(data_root: str, checkpoint: str, model_name: str = "residual"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {"n_fft": 512, "hop_length": 128, "win_length": 512}

    model = build_model(model_name, device)
    load_checkpoint(Path(checkpoint), model)
    model.eval()

    dataset = VoiceBankDemandDataset(data_root, subset="test")

    best = {"snr": -1e9, "si_sdr": -1e9, "idx": None}
    worst = {"snr": 1e9, "si_sdr": 1e9, "idx": None}

    for i in range(len(dataset)):
        noisy, clean = dataset[i]
        noisy_b = noisy.unsqueeze(0)
        with torch.no_grad():
            est = denoise_batch(model, noisy_b, config, device).squeeze(0)

        snr = compute_snr(clean.unsqueeze(0), est.unsqueeze(0)).item()
        si_sdr = compute_si_sdr(clean.unsqueeze(0), est.unsqueeze(0)).item()

        if snr > best["snr"]:
            best.update({"snr": snr, "si_sdr": si_sdr, "idx": i})
        if snr < worst["snr"]:
            worst.update({"snr": snr, "si_sdr": si_sdr, "idx": i})

    # print results with file paths
    clean_path_best, noisy_path_best = dataset.pairs[best["idx"]]
    clean_path_worst, noisy_path_worst = dataset.pairs[worst["idx"]]

    print("Best sample:")
    print(f" idx={best['idx']}, SNR={best['snr']:.3f}, SI-SDR={best['si_sdr']:.3f}")
    print(f" clean: {clean_path_best}")
    print(f" noisy: {noisy_path_best}")

    print("\nWorst sample:")
    print(f" idx={worst['idx']}, SNR={worst['snr']:.3f}, SI-SDR={worst['si_sdr']:.3f}")
    print(f" clean: {clean_path_worst}")
    print(f" noisy: {noisy_path_worst}")

    # save audio + spectrograms for best and worst
    out_dir = Path("eval_examples")
    out_dir.mkdir(parents=True, exist_ok=True)

    for label, idx in [("best", best["idx"]), ("worst", worst["idx"])]:
        noisy, clean = dataset[idx]
        noisy_b = noisy.unsqueeze(0)
        with torch.no_grad():
            est = denoise_batch(model, noisy_b, config, device).squeeze(0)

        base = out_dir / f"{label}_{idx}"
        save_wav(base.with_name(base.name + "_clean.wav"), clean)
        save_wav(base.with_name(base.name + "_noisy.wav"), noisy)
        save_wav(base.with_name(base.name + "_est.wav"), est)

        save_combined_spectrogram(base.with_name(base.name + "_combined_spec.png"), noisy, est, clean)
        save_spectrogram(base.with_name(base.name + "_clean_spec.png"), clean)
        save_spectrogram(base.with_name(base.name + "_noisy_spec.png"), noisy)
        save_spectrogram(base.with_name(base.name + "_est_spec.png"), est)

        print(f"Saved {label} audio+spectrograms to {out_dir}")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--model", default="residual")
    args = p.parse_args()
    main(args.data_root, args.checkpoint, args.model)
