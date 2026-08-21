from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from load_data import make_loaders
from model_utils import LABELS, load_model


def main():
    _, _, test_loader = make_loaders()
    model = load_model('models/product_classifier.pt')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    model.eval()

    preds, truths = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            logits = model(images)
            pred = logits.argmax(dim=1).cpu().numpy()
            preds.extend(pred.tolist())
            truths.extend(labels.numpy().tolist())

    cm = confusion_matrix(truths, preds, labels=list(range(len(LABELS))))
    precision, recall, f1, _ = precision_recall_fscore_support(truths, preds, labels=list(range(len(LABELS))), zero_division=0)

    print('Test accuracy:', (np.array(preds) == np.array(truths)).mean())
    print('Confusion matrix rows=true, cols=pred:')
    print(cm)
    print('Per-class precision/recall:')
    for idx, label in enumerate(LABELS):
        print(f'{idx:>2} {label:<12} precision={precision[idx]:.4f} recall={recall[idx]:.4f} f1={f1[idx]:.4f}')


if __name__ == '__main__':
    main()
