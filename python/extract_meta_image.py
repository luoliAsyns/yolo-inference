"""Extract a single image from CIFAR-10, resize to 224x224, save as JPEG."""
import pickle
import numpy as np
from PIL import Image
import os

CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

data_dir = os.path.join(os.path.dirname(__file__), '..', 'data', 'cifar-10-batches-py')
output_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'meta_image.jpg')

with open(os.path.join(data_dir, 'data_batch_1'), 'rb') as f:
    batch = pickle.load(f, encoding='bytes')

img_flat = batch[b'data'][0]
label = batch[b'labels'][0]
img_rgb = img_flat.reshape(3, 32, 32).transpose(1, 2, 0)
img = Image.fromarray(img_rgb)
img = img.resize((224, 224), Image.LANCZOS)
os.makedirs(os.path.dirname(output_path), exist_ok=True)
img.save(output_path, 'JPEG', quality=95)

print(f"Meta image saved: {output_path}")
print(f"Class: {CIFAR10_CLASSES[label]} (index={label})")
print(f"Size: 224x224 RGB JPEG")
