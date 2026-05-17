import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.preprocessing import RobustScaler

# Импорт модулей
from config import VAE_CONFIGS, VAE_EPOCHS, VAE_BATCH_SIZE, VAE_BETA, VAE_ROBUST_ALPHA, VAE_ROBUST_BETA
from config import AGGREGATOR_HIDDEN_DIM, AGGREGATOR_EPOCHS, AGGREGATOR_BATCH_SIZE, FT_EPOCHS, FT_LEARNING_RATE
from data_generation import generate_data, generate_test_data
from models.vae import build_encoder, build_decoder, StandardVAE, RobustVAE
from models.aggregator import AttentionAggregator
from utils import compute_metrics, plot_predictions


#  Генерация данных

print("Генерация данных...")
Z, X = generate_data(num_traj=100, T=1000, clip_x=50.0)
print(f"Z range: min={Z.min(axis=0)}, max={Z.max(axis=0)}")
print(f"X range: min={X.min()}, max={X.max()}")
print(f"Всего примеров: {Z.shape[0]}")


split_idx = int(0.8 * len(Z))
Z_train_full, Z_test_full = Z[:split_idx], Z[split_idx:]
X_train_full, X_test_full = X[:split_idx], X[split_idx:]


#  Обучение отдельных VAE

encoders = []
decoders = []
scalers_Z = []
scalers_X = []
metrics_summary = {}
latent_dims_used = [cfg['latent_dim'] for cfg in VAE_CONFIGS]

for j, config in enumerate(VAE_CONFIGS):
    print(f"\n{'='*50}")
    print(f"Обучение VAE для датчика {j+1} ({config['type']}, latent_dim={config['latent_dim']})")
    print('='*50)

    Z_j_train = Z_train_full[:, j:j+1]
    Z_j_test  = Z_test_full[:, j:j+1]


    scaler_Z = RobustScaler(quantile_range=(5.0, 95.0))
    scaler_X = RobustScaler(quantile_range=(5.0, 95.0))
    Z_train_scaled = scaler_Z.fit_transform(Z_j_train)
    X_train_scaled = scaler_X.fit_transform(X_train_full)
    Z_test_scaled  = scaler_Z.transform(Z_j_test)
    X_test_scaled  = scaler_X.transform(X_test_full)

    scalers_Z.append(scaler_Z)
    scalers_X.append(scaler_X)


    enc_inputs, z_mean, z_log_var, z = build_encoder(input_dim=1, latent_dim=config['latent_dim'])
    encoder = keras.Model(enc_inputs, [z_mean, z_log_var, z])
    dec_inputs, dec_outputs = build_decoder(latent_dim=config['latent_dim'])
    decoder = keras.Model(dec_inputs, dec_outputs)

    # Создание VAE
    if config['type'] == 'robust':
        vae = RobustVAE(encoder, decoder, alpha=VAE_ROBUST_ALPHA, beta=VAE_ROBUST_BETA)
        lr = 5e-4
    else:
        vae = StandardVAE(encoder, decoder, beta=VAE_BETA,
                          loss_type='weighted_mse', loss_params={'amplitude_weight': 0.3})
        lr = 5e-4

    vae.compile(optimizer=keras.optimizers.Adam(learning_rate=lr))
    early_stop = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    history = vae.fit(
        Z_train_scaled, X_train_scaled,
        epochs=VAE_EPOCHS,
        batch_size=VAE_BATCH_SIZE,
        validation_split=0.1,
        callbacks=[early_stop],
        verbose=1
    )

    # Оценка на тесте
    z_mean, _, _ = encoder.predict(Z_test_scaled, verbose=0)
    X_pred_scaled = decoder.predict(z_mean, verbose=0)
    X_pred = scaler_X.inverse_transform(X_pred_scaled)
    X_true = scaler_X.inverse_transform(X_test_scaled)

    mse, mae = compute_metrics(X_true, X_pred)
    metrics_summary[j] = {'MSE': mse, 'MAE': mae}
    print(f"Датчик {j+1}: MSE = {mse:.4f}, MAE = {mae:.4f}")

    encoders.append(encoder)
    decoders.append(decoder)

# Обучение агрегатора

print("\nОбучение агрегатора...")

for enc in encoders:
    enc.trainable = False

aggregator = AttentionAggregator(
    encoders, latent_dims_used,
    hidden_dim=AGGREGATOR_HIDDEN_DIM,
    loss_type='weighted_mse', loss_params={'amplitude_weight': 0.3}
)

# Подготовка данных для агрегатора
Z_norm_list = [scalers_Z[j].transform(Z_train_full[:, j:j+1]) for j in range(4)]
X_norm = scalers_X[0].transform(X_train_full)  # все scalers_X одинаковы

split_agg = int(0.8 * len(X_norm))
Z_train_agg = [z[:split_agg] for z in Z_norm_list]
Z_val_agg   = [z[split_agg:] for z in Z_norm_list]
X_train_agg = X_norm[:split_agg]
X_val_agg   = X_norm[split_agg:]

aggregator.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-3))
early_stop_agg = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

history_agg = aggregator.fit(
    Z_train_agg, X_train_agg,
    validation_data=(Z_val_agg, X_val_agg),
    epochs=AGGREGATOR_EPOCHS,
    batch_size=AGGREGATOR_BATCH_SIZE,
    callbacks=[early_stop_agg],
    verbose=1
)

# Оценка агрегатора на тесте
Z_test_norm = [scalers_Z[j].transform(Z_test_full[:, j:j+1]) for j in range(4)]
X_test_norm = scalers_X[0].transform(X_test_full)
X_pred_agg_norm = aggregator.predict(Z_test_norm, verbose=0)
X_pred_agg = scalers_X[0].inverse_transform(X_pred_agg_norm)
X_pred_agg = np.clip(X_pred_agg, -50, 50)
mse_agg, mae_agg = compute_metrics(X_test_full, X_pred_agg)
print(f"Объединённая модель (с вниманием): MSE = {mse_agg:.4f}, MAE = {mae_agg:.4f}")


# дообучение

print("\nСовместное дообучение")
for enc in encoders:
    enc.trainable = True

aggregator.compile(optimizer=keras.optimizers.Adam(learning_rate=FT_LEARNING_RATE))

history_ft = aggregator.fit(
    Z_train_agg, X_train_agg,
    validation_data=(Z_val_agg, X_val_agg),
    epochs=FT_EPOCHS,
    batch_size=AGGREGATOR_BATCH_SIZE,
    callbacks=[early_stop_agg],
    verbose=1
)

X_pred_ft_norm = aggregator.predict(Z_test_norm, verbose=0)
X_pred_ft = scalers_X[0].inverse_transform(X_pred_ft_norm)
X_pred_ft = np.clip(X_pred_ft, -50, 50)
mse_ft, mae_ft = compute_metrics(X_test_full, X_pred_ft)
print(f"После fine-tuning: MSE = {mse_ft:.4f}, MAE = {mae_ft:.4f}")


# Оценка на независимом наборе

print("\nГенерация нового тестового набора (5 траекторий)...")
Z_new, X_new = generate_test_data(num_traj=5, T=1000, clip_x=50.0)
Z_new_norm = [scalers_Z[j].transform(Z_new[:, j:j+1]) for j in range(4)]

X_pred_new_norm = aggregator.predict(Z_new_norm, verbose=0)
X_pred_new = scalers_X[0].inverse_transform(X_pred_new_norm)
X_pred_new = np.clip(X_pred_new, -50, 50)
mse_new, mae_new = compute_metrics(X_new, X_pred_new)
print(f"Объединённая модель на новом наборе: MSE = {mse_new:.4f}, MAE = {mae_new:.4f}")

print("\nСравнение на новом наборе:")
for j in range(4):
    Z_j_norm = Z_new_norm[j]
    _, _, z = encoders[j](Z_j_norm, training=False)
    X_pred_single_norm = decoders[j].predict(z, verbose=0)
    X_pred_single = scalers_X[j].inverse_transform(X_pred_single_norm)
    X_pred_single = np.clip(X_pred_single, -50, 50)
    mse_s, mae_s = compute_metrics(X_new, X_pred_single)
    print(f"Датчик {j+1}: MSE = {mse_s:.4f}, MAE = {mae_s:.4f}")


plot_predictions(X_new, X_pred_new, title='Восстановление x на новом тестовом наборе')