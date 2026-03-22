import os
import torch
from model import get_alexnet, get_alexnet_pretrained
from dataset import get_dataloaders
from train import train
from evaluate import load_best_model, evaluate_model, plot_loss_accuracy, print_metrics

if __name__ == "__main__":
    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    config = {
        "lr": 0.01,
        "optimizer": "sgd",
        "momentum": 0.9,
        "epochs": 15,
        "step_size": 7,
        "gamma": 0.1,
        "checkpoint_path": os.path.join(ROOT, "outputs/checkpoints/best_model.pth"),
    }

    device = torch.device("mps")
    print(f"Device : {device}")

    train_loader, val_loader, label_encoder, num_classes = get_dataloaders(
        train_csv=os.path.join(ROOT, "data/kaggle/train.csv"),
        train_img_dir=os.path.join(ROOT, "data/kaggle/train"),
        batch_size=32,
    )

    model = get_alexnet_pretrained(num_classes=num_classes).to(device)

    os.makedirs(os.path.join(ROOT, "outputs/checkpoints"), exist_ok=True)
    loss_list, accuracy_list = train(model, train_loader, val_loader, config, device)

# Courbes loss / accuracy
os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
plot_loss_accuracy(loss_list, accuracy_list, os.path.join(ROOT, "outputs"))

# Chargement du meilleur modèle
model = load_best_model(model, config["checkpoint_path"], device)

# Évaluation sur val set
labels, preds = evaluate_model(model, val_loader, device, label_encoder)

# Métriques
print_metrics(labels, preds, label_encoder)

