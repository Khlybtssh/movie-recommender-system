# data.py
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


class MovieDataset(Dataset):
    def __init__(self, x_data, y_data):
        self.x_data = x_data.reset_index(drop=True)
        self.y_data = y_data.reset_index(drop=True)

    def __len__(self):
        return len(self.x_data)

    def __getitem__(self, idx):
        user = torch.tensor(self.x_data.loc[idx, 'user_idx'], dtype=torch.long)
        movie = torch.tensor(self.x_data.loc[idx, 'movie_idx'], dtype=torch.long)
        rating = torch.tensor(self.y_data.loc[idx], dtype=torch.float)
        return (user, movie), rating


def load_data(path, batch_size=64, test_size=0.2, random_state=104):
    df = pd.read_csv(
        path,
        sep='\t',
        names=['user_id', 'movie_id', 'rating', 'timestamp']
    )

    user2idx = {u: i for i, u in enumerate(df['user_id'].unique())}
    movie2idx = {m: i for i, m in enumerate(df['movie_id'].unique())}

    df['user_idx'] = df['user_id'].map(user2idx)
    df['movie_idx'] = df['movie_id'].map(movie2idx)

    num_users = df['user_idx'].nunique()
    num_movies = df['movie_idx'].nunique()

    x_train, x_test, y_train, y_test = train_test_split(
        df[['user_idx', 'movie_idx']],
        df['rating'],
        test_size=test_size,
        random_state=random_state
    )

    train_dataset = MovieDataset(x_train, y_train)
    test_dataset = MovieDataset(x_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, num_users, num_movies
