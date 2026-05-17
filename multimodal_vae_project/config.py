import numpy as np

# Параметры генерации данных
SIGMA_XI = 0.4 * 5
SIGMA_WE = 0.5
SIGMA_V = [0.6, 0.7, 0.8, 0.9]
ALPHA = 0.8
BETA = [1.5 * 3, 1.2 * 3, 1.4 * 3, 1.3 * 3]

# наблюдения
def h1(x):
    return x

def h2(x):
    return x**3 / 30.0

def h3(x):
    return 10 * np.exp(x / 10.0)

def h4(x):
    return 10 * np.sin(np.pi * x / 40.0)

# Параметры обучения VAE
VAE_CONFIGS = [
    {'type': 'standard', 'latent_dim': 30},   # датчик 1
    {'type': 'robust',   'latent_dim': 20},   # датчик 2
    {'type': 'standard', 'latent_dim': 30},   # датчик 3
    {'type': 'standard', 'latent_dim': 30}    # датчик 4
]

# Гиперпараметры обучения
VAE_EPOCHS = 80
VAE_BATCH_SIZE = 128
VAE_BETA = 0.01                
VAE_ROBUST_ALPHA = 10.0
VAE_ROBUST_BETA = 0.1

AGGREGATOR_HIDDEN_DIM = 50
AGGREGATOR_EPOCHS = 50
AGGREGATOR_BATCH_SIZE = 128
FT_EPOCHS = 20
FT_LEARNING_RATE = 1e-4