# Uklanjanje šuma iz zvučnih zapisa uz duboko učenje

Ovaj projekt implementira dva modela za uklanjanje šuma iz govornog signala koristeći spektrogramske reprezentacije:

- `ResidualAttentionDenoiser`: CNN s residualnim blokovima i mehanizmom pažnje
- `UNetDenoiser`: baseline U-Net arhitektura za usporedbu

## Struktura projekta

- `data.py` — učitavanje i priprema VoiceBank-DEMAND skupa podataka
- `models.py` — arhitekture modela za denoising spektrograma
- `train.py` — skripta za treniranje modela
- `evaluate.py` — evaluacija na testnom skupu
- `demo.py` — demonstracijski alat za obradu i spremanje output audiozapisa
- `utils.py` — STFT, rekonstrukcija i metrika

## Instalacija

1. Kreirajte virtualno okruženje (preporučeno):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

2. Instalirajte zahtjeve:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Priprema podataka

Preporučeni skup podataka: **VoiceBank-DEMAND**.

Očekivana struktura direktorija:

```
voicebank_demand/
  clean_testset_wav/
  clean_trainset_28spk_wav/
  noisy_testset_wav/
  noisy_trainset_28spk_wav/
```

Ako su datoteke pohranjene u drugom direktoriju, navedite `--data-root` parametar.

## Treniranje

Treniranje osnovnog U-Net modela:

```powershell
python train.py --data-root c:\path\to\voicebank_demand --model unet --epochs 40 --batch-size 8 --checkpoint unet_best.pth
```

Treniranje modela s residualnim blokovima i pažnjom:

```powershell
python train.py --data-root c:\path\to\voicebank_demand --model residual --epochs 40 --batch-size 8 --checkpoint residual_best.pth
```

## Evaluacija

```powershell
python evaluate.py --data-root c:\path\to\voicebank_demand --checkpoint residual_best.pth --model residual
```

## Demonstracija

```powershell
python demo.py --checkpoint residual_best.pth --input noisy_example.wav --output denoised_example.wav
```

Ako imate čisti signal za usporedbu:

```powershell
python demo.py --checkpoint residual_best.pth --input noisy_example.wav --output denoised_example.wav --clean clean_example.wav
```

## Priprema vlastitog skupa podataka

Ako želite stvoriti sintetički skup za treniranje iz čistog govora i zvučnih pozadinskih šumova, upotrijebite `prepare_data.py`:

```powershell
python prepare_data.py --clean-dir C:\put\do\clean_speech --noise-dir C:\put\do\noise_files --output-root C:\put\do\voicebank_demand --split 0.9
```

Ovo će generirati:

- `clean_trainset_28spk_wav`
- `noisy_trainset_28spk_wav`
- `clean_testset_wav`
- `noisy_testset_wav`

Takav izlaz odgovara standardnoj strukturi VoiceBank-DEMAND skupa.
