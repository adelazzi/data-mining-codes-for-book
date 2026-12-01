# mlp_scratch.py - A small neural network with NumPy only, trained on XOR (Labs 9.1, 9.4)
# input (2) -> hidden layer (4 neurons, tanh) -> output (1 neuron, sigmoid)
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


class MLP:
    def __init__(self, n_hidden=4, learning_rate=0.5, epochs=5000, seed=1):
        self.n_hidden, self.lr, self.epochs, self.seed = n_hidden, learning_rate, epochs, seed

    def forward(self, X):
        hidden = np.tanh(X @ self.W1 + self.b1)              # weighted sum + activation
        output = sigmoid(hidden @ self.W2 + self.b2)         # probability of class 1
        return hidden, output

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        self.W1, self.b1 = rng.normal(0, 1, (X.shape[1], self.n_hidden)), np.zeros(self.n_hidden)
        self.W2, self.b2 = rng.normal(0, 1, (self.n_hidden, 1)), np.zeros(1)
        y = y.reshape(-1, 1)
        for _ in range(self.epochs):
            hidden, output = self.forward(X)                 # 1. forward propagation
            d_out = (output - y) / len(X)                    # 2. backpropagation (chain rule)
            d_hidden = (d_out @ self.W2.T) * (1 - hidden ** 2)   # derivative of tanh
            self.W2 -= self.lr * hidden.T @ d_out            # 3. gradient descent
            self.b2 -= self.lr * d_out.sum(axis=0)
            self.W1 -= self.lr * X.T @ d_hidden
            self.b1 -= self.lr * d_hidden.sum(axis=0)
        return self

    def predict(self, X):
        return (self.forward(X)[1].ravel() > 0.5).astype(int)


if __name__ == "__main__":
    X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = np.array([0, 1, 1, 0])                               # XOR

    print("XOR answers:        ", y)
    print("our network:        ", MLP().fit(X, y).predict(X))
    print("seed=0 (stuck):     ", MLP(seed=0).fit(X, y).predict(X), "<- bad start = local minimum")
    print("sklearn MLP:        ", MLPClassifier((4,), activation="tanh", solver="lbfgs",
                                                random_state=0).fit(X, y).predict(X))
    print("logistic regression:", LogisticRegression().fit(X, y).predict(X))
    # logistic regression draws ONE straight line, and no straight line separates XOR
