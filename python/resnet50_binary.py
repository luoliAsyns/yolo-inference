"""
ResNet50 10-Class Classification on CIFAR-10.
Modes: train | predict | test | export
"""
import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import CIFAR10
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.transforms import Compose, Resize, ToTensor, Normalize, RandomHorizontalFlip
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

CIFAR10_CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_device(device_arg: str) -> torch.device:
    if device_arg == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device_arg)


def get_transforms(train: bool):
    t = [Resize((224, 224)), ToTensor(), Normalize(IMAGENET_MEAN, IMAGENET_STD)]
    if train:
        t.insert(0, RandomHorizontalFlip())
    return Compose(t)


def build_model(num_classes: int = 10) -> nn.Module:
    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        total_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return total_loss / total, correct / total, np.array(all_preds), np.array(all_labels)


def train_mode(args):
    device = get_device(args.device)
    print(f"Training on {device}")

    train_ds = CIFAR10(root=args.data_dir, train=True, download=True, transform=get_transforms(True))
    test_ds = CIFAR10(root=args.data_dir, train=False, download=True, transform=get_transforms(False))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    model = build_model(10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = validate(model, test_loader, criterion, device)
        scheduler.step()
        print(f"Epoch {epoch:2d}/{args.epochs} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save({'epoch': epoch, 'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(), 'val_acc': val_acc}, args.output)
            print(f"  -> Best model saved (acc={val_acc:.4f})")

    print(f"Training complete. Best val acc: {best_acc:.4f}")
    # Load best model
    ckpt = torch.load(args.output, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
    return model, device


def predict_mode(args):
    device = get_device(args.device)
    model = build_model(10).to(device)
    ckpt = torch.load(args.model, map_location=device)
    model.load_state_dict(ckpt.get('model_state_dict', ckpt))
    model.eval()

    from PIL import Image
    img = Image.open(args.image).convert('RGB')
    transform = get_transforms(False)
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_idx = torch.argmax(probs, dim=1).item()
        pred_prob = probs[0, pred_idx].item()

    print(f"Predicted: {CIFAR10_CLASSES[pred_idx]} (index={pred_idx}, prob={pred_prob:.4f})")
    for i, (cls_name, p) in enumerate(zip(CIFAR10_CLASSES, probs[0].cpu().numpy())):
        print(f"  {cls_name:12s}: {p:.4f}")


def test_mode(args):
    device = get_device(args.device)
    model = build_model(10).to(device)
    ckpt = torch.load(args.model, map_location=device)
    model.load_state_dict(ckpt.get('model_state_dict', ckpt))
    model.eval()

    test_ds = CIFAR10(root=args.data_dir, train=False, download=True, transform=get_transforms(False))
    loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    criterion = nn.CrossEntropyLoss()

    _, avg_loss, all_preds, all_labels = validate(model, loader, criterion, device)

    print(f"Test Loss: {avg_loss:.4f}")
    print(f"Accuracy:  {accuracy_score(all_labels, all_preds):.4f}")
    print(f"Precision: {precision_score(all_labels, all_preds, average='macro'):.4f}")
    print(f"Recall:    {recall_score(all_labels, all_preds, average='macro'):.4f}")
    print(f"F1 Score:  {f1_score(all_labels, all_preds, average='macro'):.4f}")


def export_mode(args):
    device = torch.device('cpu')
    model = build_model(10).to(device)
    ckpt = torch.load(args.model, map_location=device)
    model.load_state_dict(ckpt.get('model_state_dict', ckpt))
    model.eval()

    dummy = torch.randn(1, 3, 224, 224, device=device)
    torch.onnx.export(
        model, dummy, args.output,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}},
        opset_version=args.opset,
    )
    print(f"ONNX model saved to {args.output}")

    # Quick validation
    import onnx
    onnx.checker.check_model(args.output)
    print("ONNX model check passed.")


def main():
    parser = argparse.ArgumentParser(description='ResNet50 CIFAR-10 Classifier')
    sub = parser.add_subparsers(dest='mode', required=True)

    # train
    p = sub.add_parser('train')
    p.add_argument('--data-dir', default='./data')
    p.add_argument('--epochs', type=int, default=20)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=0.001)
    p.add_argument('--output', required=True)
    p.add_argument('--device', default='auto')

    # predict
    p = sub.add_parser('predict')
    p.add_argument('--model', required=True)
    p.add_argument('--image', required=True)
    p.add_argument('--device', default='auto')

    # test
    p = sub.add_parser('test')
    p.add_argument('--model', required=True)
    p.add_argument('--data-dir', default='./data')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--device', default='auto')

    # export
    p = sub.add_parser('export')
    p.add_argument('--model', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--opset', type=int, default=17)

    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.output) if hasattr(args, 'output') and os.path.dirname(args.output) else '.', exist_ok=True)

    if args.mode == 'train':
        train_mode(args)
    elif args.mode == 'predict':
        predict_mode(args)
    elif args.mode == 'test':
        test_mode(args)
    elif args.mode == 'export':
        export_mode(args)


if __name__ == '__main__':
    main()
