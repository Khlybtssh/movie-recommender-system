import torch

def train_model(model, train_loader, optimizer, criterion, epochs):
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0

        for (user, movie), rating in train_loader:
            optimizer.zero_grad()
            prediction = model(user, movie)
            loss = criterion(prediction, rating)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {avg_loss:.4f}")
