import torch
import torch.nn as nn
import torch.optim as optim
from load_demo import load_demo
from model import Policy
from torch.utils.data import TensorDataset, DataLoader

def train_im(model, X=None, y=None, epochs=100, batch_size=256):
    if X is None or y is None:
        X, y = load_demo("../../../demonstrations.csv")

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    y = y.view(-1, 1)

    dataset = TensorDataset(X, y)
    dataloader = DataLoader(dataset, batch_size, shuffle=True)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(epochs):
        for X_batch, y_batch in dataloader:
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        print(f"Epoch {epoch+1}/{epochs}, Loss: {loss.item()}")
    torch.save(model.state_dict(), "../../trained_models/policy_im.pt")

    return model

if __name__ == "__main__":
    model = Policy(15, 1)
    train_im(model, epochs=100, batch_size=256)
    print("Model trained and saved.")