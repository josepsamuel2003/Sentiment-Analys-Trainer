from sklearn.model_selection import train_test_split

def train_model(X, y, model, test_size):
    return train_test_split(X, y, test_size=test_size, random_state=42)