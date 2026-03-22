import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns


def load_best_model(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def evaluate_model(model, loader, device, label_encoder):
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return np.array(all_labels), np.array(all_preds)


def plot_loss_accuracy(loss_list, accuracy_list, output_dir):
    epochs = range(len(loss_list))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Courbe de loss
    ax1.plot(epochs, loss_list, "b-o", markersize=4)
    ax1.set_title("Train Loss par epoch")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True)

    # Courbe d'accuracy
    ax2.plot(epochs, accuracy_list, "g-o", markersize=4)
    ax2.set_title("Val Accuracy par epoch")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.grid(True)

    plt.tight_layout()
    path = os.path.join(output_dir, "loss_accuracy.png")
    plt.savefig(path)
    plt.close()
    print(f"Courbes sauvegardées : {path}")

def print_metrics(labels, preds, label_encoder):
    class_names = label_encoder.classes_
    accuracy = (labels == preds).mean()

    print(f"\n{'='*50}")
    print(f"  Val Accuracy globale : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"{'='*50}")

    # Top-5 et flop-5 classes
    cm = confusion_matrix(labels, preds)
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    top5_idx = np.argsort(per_class_acc)[-5:][::-1]
    flop5_idx = np.argsort(per_class_acc)[:5]

    print("\n Top 5 classes les mieux reconnues :")
    for i in top5_idx:
        print(f"  {class_names[i].split(',')[0]:<30} {per_class_acc[i]*100:.1f}%")

    print("\n Top 5 classes les moins bien reconnues :")
    for i in flop5_idx:
        print(f"  {class_names[i].split(',')[0]:<30} {per_class_acc[i]*100:.1f}%")
