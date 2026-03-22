import torch
import torch.nn as nn
from tqdm import tqdm


def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    running_loss = 0.0
    nb_batches = 0

    for images, labels in tqdm(loader, desc="Train"):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        nb_batches += 1

    return running_loss / nb_batches


def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    nb_batches = 0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Val"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            nb_batches += 1

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    return running_loss / nb_batches, correct / total


def train(model, train_loader, val_loader, config, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=config["lr"],
        momentum=config["momentum"]
    )
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=config["step_size"], gamma=config["gamma"]
    )

    loss_list = []
    accuracy_list = []
    best_val_acc = 0.0

    for epoch in range(config["epochs"]):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        scheduler.step()

        loss_list.append(train_loss)
        accuracy_list.append(val_acc)

        print(f"Epoch {epoch} ; train loss = {train_loss:.4f} ; val accuracy = {val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "loss_list": loss_list,
                "accuracy_list": accuracy_list,
            }, config["checkpoint_path"])
            print(f"  ✓ Meilleur modèle sauvegardé (val_acc={val_acc:.4f})")

    return loss_list, accuracy_list
