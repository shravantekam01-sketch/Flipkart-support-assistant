from __future__ import annotations

from pathlib import Path

from PIL import Image
from torchvision import datasets


DATASET_ROOT = 'data'
OUTPUT_DIR = Path('data/sample_images')


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    test_dataset = datasets.FashionMNIST(root=DATASET_ROOT, train=False, download=True)
    chosen = [15, 18, 47, 61, 90, 102]
    for idx in chosen:
        image, label = test_dataset[idx]
        label_name = test_dataset.classes[label]
        file_name = f'{label:02d}_{label_name.lower().replace(" ", "_")}.png'
        image = image.convert('RGB')
        image.save(OUTPUT_DIR / file_name)
        print(f'Exported {OUTPUT_DIR / file_name}')


if __name__ == '__main__':
    main()
