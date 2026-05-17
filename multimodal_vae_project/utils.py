import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error
import numpy as np

def compute_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    return mse, mae

def plot_predictions(x_true, x_pred, title='Восстановление x', n_points=300):
    plt.figure(figsize=(12, 5))
    plt.plot(x_true[:n_points], 'g-', label='Истинное x', alpha=0.7)
    plt.plot(x_pred[:n_points], 'r--', label='Предсказанное x', alpha=0.7)
    plt.title(title)
    plt.xlabel('Временной шаг')
    plt.ylabel('x')
    plt.legend()
    plt.grid(True)
    plt.show()