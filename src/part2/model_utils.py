from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import ResNet18_Weights, resnet18


LABELS = [
    'T-shirt/top',
    'Trouser',
    'Pullover',
    'Dress',
    'Coat',
    'Sandal',
    'Shirt',
    'Sneaker',
    'Bag',
    'Ankle boot',
]

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def build_model(num_classes: int = 10):
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
    pretrained_weights = ResNet18_Weights.DEFAULT.get_state_dict(progress=False)
    model.conv1.weight.data.copy_(pretrained_weights['conv1.weight'].mean(dim=1, keepdim=True).repeat(1, 3, 1, 1))
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def preprocess_image(image_path: str | Path, resize_size: int = 224):
    image = Image.open(image_path).convert('RGB')
    image = image.resize((resize_size, resize_size))
    arr = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.tensor(arr).permute(2, 0, 1)
    tensor = (tensor - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)
    return tensor.unsqueeze(0)


def load_model(model_path: str | Path = 'models/product_classifier.pt', device: str = 'cpu'):
    model = build_model()
    state = torch.load(model_path, map_location=device)
    if isinstance(state, dict) and 'model_state_dict' in state:
        model.load_state_dict(state['model_state_dict'])
    else:
        model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
