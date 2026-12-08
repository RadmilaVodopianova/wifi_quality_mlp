from pathlib import Path

import pandas as pd

from neural_network import NeuralNetwork


BASE_DIR = Path(__file__).resolve().parent
FEATURES = ["Download", "Upload", "PacketLoss"]


def calculate_expected(data):
    """Apply the quality rule visible in wifi_training.csv.

    The positive examples start at 45 Mbps download when upload is at least
    6 Mbps and packet loss is no more than 2.7%. The training examples support
    all three limits (including the nearby negative row 45, 5, 3.0).
    """
    return (
        (data["Download"] >= 45)
        & (data["Upload"] >= 6)
        & (data["PacketLoss"] <= 2.7)
    ).astype(int)


def make_result_table(data, expected, probabilities, predictions):
    result = data[FEATURES].copy()
    result["Expected"] = expected.astype(int).to_numpy()
    result["Probability"] = probabilities["O1"].to_numpy().round(4)
    result["Prediction"] = predictions.to_numpy()
    result["Correct"] = result["Expected"] == result["Prediction"]
    return result


def main():
    training_data = pd.read_csv(BASE_DIR / "wifi_training.csv")

    # Prepare X and y as pandas DataFrames, as required in the assignment.
    X = training_data[FEATURES]
    y = training_data[["Expected"]].rename(columns={"Expected": "O1"})

    # Min-Max normalization. Keep the training minima and maxima to normalize
    # new measurements using the same scale.
    X_min = X.min()
    X_max = X.max()
    X_norm = (X - X_min) / (X_max - X_min)
    print("Первые строки нормализованных данных:")
    print(X_norm.head().round(3).to_string(index=False))

    network = NeuralNetwork(input_size=3, hidden_size=4, output_size=1,
                            learning_rate=0.1)
    network.train(X_norm, y, epochs=10_000)

    train_probability = network.predict_proba(X_norm)
    train_prediction = network.predict(X_norm)
    training_results = make_result_table(
        training_data, y["O1"], train_probability, train_prediction
    )
    print("\nРезультат на обучающих данных:")
    print(training_results.to_string(index=False))
    print(
        f"Точность на обучающих данных: "
        f"{training_results['Correct'].mean() * 100:.2f}%"
    )

    analysis_data = pd.read_csv(BASE_DIR / "wifi_analysis.csv")
    analysis_expected = calculate_expected(analysis_data)
    analysis_norm = (analysis_data[FEATURES] - X_min) / (X_max - X_min)
    analysis_probability = network.predict_proba(analysis_norm)
    analysis_prediction = network.predict(analysis_norm)
    analysis_results = make_result_table(
        analysis_data,
        analysis_expected,
        analysis_probability,
        analysis_prediction,
    )
    print("\nРезультат на новых данных:")
    print(analysis_results.to_string(index=False))
    print(
        f"Точность на новых данных: "
        f"{analysis_results['Correct'].mean() * 100:.2f}%"
    )

    training_results.to_csv(BASE_DIR / "wifi_training_results.csv", index=False)
    analysis_results.to_csv(BASE_DIR / "wifi_analysis_results.csv", index=False)
    print("\nТаблицы сохранены в wifi_training_results.csv и wifi_analysis_results.csv")


if __name__ == "__main__":
    main()
