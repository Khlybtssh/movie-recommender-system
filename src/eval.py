import torch


def evaluate(model, test_loader):
    model.eval()
    total_se = 0.0
    total_samples = 0

    with torch.no_grad():
        for (user, movie), rating in test_loader:
            prediction = model(user, movie)
            total_se += torch.sum((prediction - rating) ** 2)
            total_samples += len(rating)

    mse = total_se / total_samples
    rmse = torch.sqrt(mse)
    return rmse.item()
