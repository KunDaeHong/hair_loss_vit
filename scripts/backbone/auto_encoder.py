import torch
import torch.nn as nn


epoch = 10
batch_size = 200
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print("Train Device on use: ", device)

class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder_ff = nn.Sequential(
            nn.Linear(28*28, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 12),
            nn.ReLU(),
            nn.Linear(12, 3), # 마지막을 3차원으로 압축하고 이 출력값이 잠재 변수가 됨.
        )
        self.decoder_ff = nn.Sequential(
            nn.Linear(3, 12),
            nn.ReLU(),
            nn.Linear(12, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 28*28),
        )

    def forward(self, x):
        encoded = self.encoder_ff(x)
        decoded = self.decoder_ff(encoded)

        return encoded, decoded
