import os
import warnings
import numpy as np
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b2
import gradio as gr
import time
import threading
from gradio_client import Client, handle_file
from dotenv import load_dotenv

load_dotenv()

warnings.filterwarnings("ignore")

SR = 22050
N_MELS = 128
N_FFT = 2048
HOP_LENGTH = 512
GENRES = ["blues", "classical", "country", "disco", "hiphop", "jazz", "metal", "pop", "reggae", "rock"]
ID2LABEL = {i: g for i, g in enumerate(GENRES)}
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MODEL_PATH = os.getenv('MODEL_3_PATH')
print(MODEL_PATH)


def keepalive() -> None:
    time.sleep(20)

    while True:
        try:
            client = Client("devojyotimisra/24f1002239-t1-2026-dlgenai-project", verbose=False)
            result = client.predict(
                audio_file=handle_file("https://github.com/gradio-app/gradio/raw/main/test/test_files/audio_sample.wav"),
                api_name="/predict",
            )
            label = result.get("label", "unknown") if isinstance(result, dict) else result
            print(f"[Keepalive] Success — top genre: {label}")

        except Exception as e:
            print(f"[Keepalive] Error: {e}")

        time.sleep(500)


def start_keepalive_thread() -> threading.Thread:
    t = threading.Thread(target=keepalive, name="keepalive-cron", daemon=True)
    t.start()
    return t

class SEBlock(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        mid_channels = max(1, in_channels // reduction)
        self.squeeze = nn.AdaptiveAvgPool2d((1,1))
        self.excitation = nn.Sequential(
            nn.Linear(in_channels, mid_channels, bias=False),
            nn.ReLU(),
            nn.Linear(mid_channels, in_channels, bias=False),
            nn.Sigmoid()
        )
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.squeeze(x).view(b, c)
        y = self.excitation(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class GeM1D(nn.Module):
    def __init__(self, p=3, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps
    def gem(self, x, p=3, eps=1e-6):
        return F.avg_pool1d(x.clamp(min=eps).pow(p), x.size(-1)).pow(1/p)
    def forward(self, x):
        return self.gem(x, p=self.p, eps=self.eps)

class Model(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.front_se = SEBlock(in_channels=3, reduction=3)
        self.base = efficientnet_b2(weights=None)        
        self.back_conv1d = nn.Sequential(
            nn.Conv1d(in_channels=1408, out_channels=512, kernel_size=3, padding=1),
            nn.BatchNorm1d(512),
            nn.SiLU(),
            nn.Conv1d(in_channels=512, out_channels=512, kernel_size=3, padding=1),
            nn.BatchNorm1d(512),
            nn.SiLU()
        )
        self.lstm = nn.LSTM(input_size=512, hidden_size=256, num_layers=1, batch_first=True, bidirectional=True)
        self.pool = GeM1D()
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512, num_classes) 
        )
    def forward(self, x):
        x = x.expand(-1, 3, -1, -1)
        x = self.front_se(x)
        x = self.base.features(x)
        x = torch.mean(x, dim=2) 
        x = self.back_conv1d(x)
        x = x.permute(0, 2, 1)
        self.lstm.flatten_parameters()
        x, _ = self.lstm(x)
        x = x.permute(0, 2, 1)    
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

def load_model():
    model = Model(num_classes=10)
    state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state_dict) 
    model.to(DEVICE)
    model.eval()
    return model

model = load_model()

def process_audio(audio_path):
    y, _ = librosa.load(audio_path, sr=SR)
    melspec = librosa.feature.melspectrogram(y=y, sr=SR, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH)
    melspec = librosa.power_to_db(melspec, ref=np.max)
    melspec = (melspec - melspec.mean()) / (melspec.std() + 1e-6)
    melspec = torch.tensor(melspec, dtype=torch.float32).unsqueeze(0)
    return melspec.unsqueeze(1)

def predict(audio_file):
    if not audio_file:
        return {"Error - No audio provided": 0.0}
    X = process_audio(audio_file)
    X = X.to(DEVICE)
    with torch.no_grad():
        outputs = model(X)
        probs = torch.softmax(outputs, dim=1).squeeze()
    genre_probs = {ID2LABEL[i]: probs[i].item() for i in range(10)}
    return genre_probs
    
demo = gr.Interface(
    fn=predict,
    inputs=gr.Audio(type="filepath", label="Upload Music Track"),
    outputs=gr.Label(num_top_classes=3, label="Predicted Genre Analysis"),
    title="Model inference: Messy Mashup Genre Classifier",
    description=(
        "**Instructions:** Upload a track for genre prediction!\n\n"
    )
)

if __name__ == "__main__":
    start_keepalive_thread()
    demo.launch()
