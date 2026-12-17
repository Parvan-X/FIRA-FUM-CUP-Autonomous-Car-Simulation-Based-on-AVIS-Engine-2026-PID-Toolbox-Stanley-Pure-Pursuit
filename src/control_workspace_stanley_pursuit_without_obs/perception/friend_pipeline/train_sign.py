"""Train the traffic sign CNN (PyTorch). Run once, before the driving script.
Needs traffic-signs-data/train.p, valid.p, test.p (same files as the notebook).
Output: traffic_sign_cnn.pt"""
import pickle
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sign_model import TrafficSignCNN, preprocess

DATA_DIR = sys.argv[1] if len(sys.argv) > 1 else "traffic-signs-data"
EPOCHS = 60
BATCH = 32
LR = 1e-3


def load(name):
    with open(f"{DATA_DIR}/{name}", "rb") as f:
        d = pickle.load(f)
    return d["features"], d["labels"]


def make_loader(x, y, shuffle):
    ds = TensorDataset(preprocess(x), torch.from_numpy(np.asarray(y)).long())
    return DataLoader(ds, batch_size=BATCH, shuffle=shuffle)


def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            correct += (model(xb).argmax(1) == yb).sum().item()
            total += len(yb)
    return correct / total


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x_tr, y_tr = load("train.p")
    x_va, y_va = load("valid.p")
    x_te, y_te = load("test.p")
    train_dl = make_loader(x_tr, y_tr, True)
    val_dl = make_loader(x_va, y_va, False)
    test_dl = make_loader(x_te, y_te, False)

    model = TrafficSignCNN(43).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.999), eps=1e-7)
    loss_fn = nn.CrossEntropyLoss()

    best = 0.0
    for epoch in range(1, EPOCHS + 1):
        model.train()
        run = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            run += loss.item() * len(yb)
        val_acc = evaluate(model, val_dl, device)
        print(f"epoch {epoch:02d}/{EPOCHS}  loss {run / len(train_dl.dataset):.4f}  val_acc {val_acc:.4f}")
        if val_acc > best:
            best = val_acc
            torch.save(model.state_dict(), "traffic_sign_cnn.pt")

    model.load_state_dict(torch.load("traffic_sign_cnn.pt", map_location=device))
    print(f"best val acc {best:.4f}  |  test acc {evaluate(model, test_dl, device):.4f}")


if __name__ == "__main__":
    main()
