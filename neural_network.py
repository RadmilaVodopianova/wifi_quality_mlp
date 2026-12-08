import math
import random

import pandas as pd


class NeuralNetwork:
    """A small one-hidden-layer MLP implemented with pandas operations."""

    def __init__(
        self,
        input_size=3,
        hidden_size=4,
        output_size=1,
        learning_rate=0.1,
    ):
        random.seed(42)
        self.learning_rate = learning_rate

        input_names = ["Download", "Upload", "PacketLoss"]
        hidden_names = [f"H{i + 1}" for i in range(hidden_size)]
        output_names = [f"O{i + 1}" for i in range(output_size)]

        self.W1 = pd.DataFrame(
            [
                [random.gauss(0, 0.1) for _ in range(hidden_size)]
                for _ in range(input_size)
            ],
            index=input_names,
            columns=hidden_names,
        )
        self.b1 = pd.Series(0.0, index=hidden_names)

        self.W2 = pd.DataFrame(
            [
                [random.gauss(0, 0.1) for _ in range(output_size)]
                for _ in range(hidden_size)
            ],
            index=hidden_names,
            columns=output_names,
        )
        self.b2 = pd.Series(0.0, index=output_names)

    @staticmethod
    def sigmoid(values):
        # Clipping prevents overflow in exp for very large values.
        return values.map(lambda value: 1 / (1 + math.exp(-max(-500, min(500, value)))))

    @staticmethod
    def sigmoid_derivative(values):
        return values * (1 - values)

    def forward(self, X):
        self.z1 = X.dot(self.W1) + self.b1
        self.a1 = self.sigmoid(self.z1)
        self.z2 = self.a1.dot(self.W2) + self.b2
        self.a2 = self.sigmoid(self.z2)
        return self.a2

    def train(self, X, y, epochs=10_000):
        for epoch in range(epochs):
            output = self.forward(X)
            error = y - output

            dz2 = error * self.sigmoid_derivative(output)
            dW2 = self.a1.T.dot(dz2)
            db2 = dz2.sum(axis=0)

            dz1_values = dz2.to_numpy() @ self.W2.to_numpy().T
            dz1 = pd.DataFrame(
                dz1_values,
                index=dz2.index,
                columns=self.W2.index,
            ) * self.sigmoid_derivative(self.a1)
            dW1 = X.T.dot(dz1)
            db1 = dz1.sum(axis=0)

            self.W2 += self.learning_rate * dW2 / len(X)
            self.b2 += self.learning_rate * db2 / len(X)
            self.W1 += self.learning_rate * dW1 / len(X)
            self.b1 += self.learning_rate * db1 / len(X)

            if (epoch + 1) % 500 == 0:
                loss = (error ** 2).mean().mean()
                print(f"Эпоха {epoch + 1:5}: ошибка = {loss:.6f}")

    def predict_proba(self, X):
        return self.forward(X)

    def predict(self, X):
        probabilities = self.predict_proba(X)["O1"]
        return probabilities.map(lambda value: int(value >= 0.5))
