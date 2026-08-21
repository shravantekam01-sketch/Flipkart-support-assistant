from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from model_utils import build_model
from load_data import make_loaders


MODEL_PATH = Path('models/product_classifier.pt')
MODEL_META_PATH = Path('models/product_classifier_meta.json')


def extract_features(model, loader, device='cpu'):
    model.eval()
    features, labels = [], []
    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            x = model.conv1(images)
            x = model.bn1(x)
            x = model.relu(x)
            x = model.maxpool(x)
            x = model.layer1(x)
            x = model.layer2(x)
            x = model.layer3(x)
            x = model.layer4(x)
            x = model.avgpool(x)
            x = torch.flatten(x, 1)
            features.append(x.cpu())
            labels.append(targets.cpu())
    return torch.cat(features), torch.cat(labels)


def train_head(model, train_loader, val_loader, device='cpu', epochs=12, learning_rate=1e-3):
    feature_dim = model.fc.in_features
    head = nn.Linear(feature_dim, 10).to(device)
    optimizer = Adam(head.parameters(), lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    best_state = None
    best_val_acc = 0.0

    train_features, train_labels = extract_features(model, train_loader, device)
    val_features, val_labels = extract_features(model, val_loader, device)

    train_ds = TensorDataset(train_features, train_labels)
    val_ds = TensorDataset(val_features, val_labels)
    train_feats_loader = DataLoader(train_ds, batch_size=256, shuffle=True)
    val_feats_loader = DataLoader(val_ds, batch_size=256, shuffle=False)

    for epoch in range(epochs):
        head.train()
        for xb, yb in train_feats_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = head(xb)
            loss = loss_fn(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        head.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for xb, yb in val_feats_loader:
                logits = head(xb.to(device))
                preds = logits.argmax(dim=1)
                correct += (preds == yb.to(device)).sum().item()
                total += yb.size(0)
        val_acc = correct / total
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    if best_state is not None:
        head.load_state_dict(best_state)

    return head, best_val_acc


def main():
    train_loader, val_loader, test_loader = make_loaders()
    model = build_model()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = model.to(device)

    head, val_acc = train_head(model, train_loader, val_loader, device=device, epochs=12, learning_rate=1e-3)
    model.fc = head
    model.to(device)
    model.eval()

    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1)
            correct += (preds == labels.to(device)).sum().item()
            total += labels.size(0)
    test_acc = correct / total

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state_dict': model.state_dict()}, MODEL_PATH)
    MODEL_META_PATH.write_text(json.dumps({'validation_accuracy': float(val_acc), 'test_accuracy': float(test_acc), 'batch_size': 128, 'learning_rate': 1e-3, 'epochs': 12}), encoding='utf-8')

    print(f'Validation accuracy (feature extraction head): {val_acc:.4f}')
    print(f'Test accuracy: {test_acc:.4f}')
    print(f'Saved model to {MODEL_PATH}')


if __name__ == '__main__':
    main()
