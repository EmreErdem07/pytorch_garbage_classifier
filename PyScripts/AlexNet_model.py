import torch
from torch import dropout, nn
import torchvision


class model_0(nn.Module):
    def __init__(self, input_channels: int=3, output_classes: int=3, img_size : int=128):
        super().__init__()  # <-- fix 1

        self.c1 = nn.Sequential(
            nn.Conv2d(in_channels=input_channels, out_channels=96, kernel_size=11, stride=4, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2)
        )

        self.c2 = nn.Sequential(
            nn.Conv2d(96, 256, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2)
        )

        self.c3 = nn.Sequential(
            nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),

            nn.Conv2d(384, 384, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),

            nn.Conv2d(384, 256, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),

            nn.MaxPool2d(kernel_size=3, stride=2)  # <-- fix 5
        )

        # 🔹 figure out flatten size dynamically
        with torch.inference_mode():
            dummy = torch.zeros(1, input_channels, img_size, img_size)
            x = self.c1(dummy)
            x = self.c2(x)
            x = self.c3(x)
            flatten_size = x.view(1, -1).shape[1]  # <-- fix 6

        self.classifier = nn.Sequential(
            nn.Flatten(),  # <-- fix 4
            nn.Linear(flatten_size, 4096),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Dropout(0.5),

            nn.Linear(4096, output_classes)
        )


    def forward(self, x: torch.tensor):
        return self.classifier(self.c3(self.c2(self.c1(x))))
