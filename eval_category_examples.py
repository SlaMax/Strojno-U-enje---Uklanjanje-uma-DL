import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch

from data import VoiceBankDemandDataset
from evaluate import build_model, denoise_batch, load_checkpoint
from utils import compute_snr, compute_si_sdr, waveform_to_spectrogram


def save_wav(path: Path, tensor: torch.Tensor, sample_rate: int = 16000):
    arr = tensor.detach().cpu().numpy().flatten()
    sf.write(str(path), arr, sample_rate)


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
        plt.colorbar(im, ax=ax, orientation="vertical", fraction=0.045, pad=0.03, format='%+2.0f dB')
    plt.tight_layout()
    plt.savefig(str(path), dpi=150)
    plt.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Export category examples with audio and combined spectrograms.")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--model", default="residual", choices=["residual", "unet"])
    parser.add_argument("--output-root", default="primjeri")
    parser.add_argument("--num-worst", type=int, default=6)
    parser.add_argument("--num-middle", type=int, default=7)
    parser.add_argument("--num-best", type=int, default=7)
    return parser.parse_args()


def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = {"n_fft": 512, "hop_length": 128, "win_length": 512}

    model = build_model(args.model, device)
    load_checkpoint(Path(args.checkpoint), model)
    model.eval()

    dataset = VoiceBankDemandDataset(args.data_root, subset="test")
    stats = []

    for idx in range(len(dataset)):
        noisy, clean = dataset[idx]
        noisy_b = noisy.unsqueeze(0).to(device)
        with torch.no_grad():
            est = denoise_batch(model, noisy_b, config, device).squeeze(0)
        snr = compute_snr(clean.unsqueeze(0), est.unsqueeze(0)).item()
        si_sdr = compute_si_sdr(clean.unsqueeze(0), est.unsqueeze(0)).item()
        stats.append({"idx": idx, "snr": snr, "si_sdr": si_sdr})

    stats = sorted(stats, key=lambda x: x["snr"])
    n = len(stats)

    best_idxs = [item["idx"] for item in stats[-args.num_best:]]
    worst_idxs = [item["idx"] for item in stats[:args.num_worst]]
    mid_start = max(0, n // 2 - args.num_middle // 2)
    middle_idxs = [item["idx"] for item in stats[mid_start:mid_start + args.num_middle]]

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    def save_example(idx: int, category: str, rank: int, snr: float, si_sdr: float):
        noisy, clean = dataset[idx]
        noisy_b = noisy.unsqueeze(0).to(device)
        with torch.no_grad():
            est = denoise_batch(model, noisy_b, config, device).squeeze(0)

        folder = output_root / f"{idx}"
        folder.mkdir(parents=True, exist_ok=True)
        save_wav(folder / "clean.wav", clean)
        save_wav(folder / "noisy.wav", noisy)
        save_wav(folder / "est.wav", est)
        save_combined_spectrogram(folder / "combined_spec.png", noisy, est, clean)

        metadata = {
            "category": category,
            "rank": rank,
            "snr": snr,
            "si_sdr": si_sdr,
            "clean_path": str(dataset.pairs[idx][0]),
            "noisy_path": str(dataset.pairs[idx][1]),
        }
        with open(folder / "metadata.txt", "w", encoding="utf-8") as f:
            for k, v in metadata.items():
                f.write(f"{k}: {v}\n")

    for rank, idx in enumerate(worst_idxs, start=1):
        entry = stats[rank - 1]
        save_example(idx, "worst", rank, entry["snr"], entry["si_sdr"])

    for rank_offset, idx in enumerate(middle_idxs, start=1):
        entry = next(item for item in stats if item["idx"] == idx)
        save_example(idx, "middle", rank_offset, entry["snr"], entry["si_sdr"])

    for rank_offset, idx in enumerate(best_idxs, start=1):
        entry = next(item for item in stats if item["idx"] == idx)
        save_example(idx, "best", rank_offset, entry["snr"], entry["si_sdr"])

    print(f"Saved {len(worst_idxs) + len(middle_idxs) + len(best_idxs)} examples into {output_root}")


if __name__ == "__main__":
    args = parse_args()
    main(args)
