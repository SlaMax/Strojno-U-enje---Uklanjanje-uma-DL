import math
import torch
import torch.nn.functional as F


def waveform_to_spectrogram(waveform, n_fft=512, hop_length=128, win_length=512, window=None):
    if window is None:
        window = torch.hann_window(win_length, device=waveform.device)
    spec = torch.stft(
        waveform,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        return_complex=True,
        normalized=False,
        onesided=True,
        center=True,
    )
    return spec


def spectrogram_to_waveform(spectrogram, n_fft=512, hop_length=128, win_length=512, window=None, length=None):
    if window is None:
        window = torch.hann_window(win_length, device=spectrogram.device)
    return torch.istft(
        spectrogram,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=win_length,
        window=window,
        length=length,
        center=True,
    )


def compute_snr(reference, estimate, eps=1e-8):
    reference = reference.view(reference.shape[0], -1)
    estimate = estimate.view(estimate.shape[0], -1)
    noise = reference - estimate
    signal_power = torch.sum(reference ** 2, dim=-1)
    noise_power = torch.sum(noise ** 2, dim=-1).clamp_min(eps)
    return 10.0 * torch.log10(signal_power / noise_power + eps)


def compute_si_sdr(reference, estimate, eps=1e-8):
    reference = reference - reference.mean(dim=-1, keepdim=True)
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    reference_energy = torch.sum(reference ** 2, dim=-1, keepdim=True)
    projection = torch.sum(reference * estimate, dim=-1, keepdim=True) * reference / (reference_energy + eps)
    noise = estimate - projection
    ratio = torch.sum(projection ** 2, dim=-1) / (torch.sum(noise ** 2, dim=-1) + eps)
    return 10.0 * torch.log10(ratio + eps)
