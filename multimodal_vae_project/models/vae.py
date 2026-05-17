import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np

#Возвращает входной тензор, z_mean, z_log_var и лямбда-слой для репараметризации
def build_encoder(input_dim=1, latent_dim=8):
    encoder_inputs = keras.Input(shape=(input_dim,))
    x = layers.Dense(128, activation='relu', kernel_regularizer='l2')(encoder_inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(64, activation='relu', kernel_regularizer='l2')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.2)(x)
    x = layers.Dense(32, activation='relu', kernel_regularizer='l2')(x)
    z_mean = layers.Dense(latent_dim)(x)
    z_log_var = layers.Dense(latent_dim)(x)

    def sampling(args):
        z_mean, z_log_var = args
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon

    z = layers.Lambda(sampling)([z_mean, z_log_var])
    return encoder_inputs, z_mean, z_log_var, z

#Возвращает входной тензор декодера и выходной слой
def build_decoder(latent_dim=8):
    decoder_inputs = keras.Input(shape=(latent_dim,))
    x = layers.Dense(32, activation='relu')(decoder_inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(128, activation='relu')(x)
    decoder_outputs = layers.Dense(1)(x)
    return decoder_inputs, decoder_outputs

class StandardVAE(keras.Model):
    def __init__(self, encoder, decoder, beta=0.1, loss_type='mse', loss_params=None, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.beta = beta
        self.loss_type = loss_type
        self.loss_params = loss_params or {}
        self.total_loss_tracker = keras.metrics.Mean(name='loss')
        self.recon_loss_tracker = keras.metrics.Mean(name='reconstruction_loss')
        self.kl_loss_tracker = keras.metrics.Mean(name='kl_loss')

    def call(self, inputs):
        z_mean, z_log_var, z = self.encoder(inputs)
        reconstructed = self.decoder(z)
        return reconstructed

    def _compute_reconstruction_loss(self, x_true, x_pred):
        if self.loss_type == 'mse':
            return tf.reduce_mean(tf.square(x_true - x_pred))
        elif self.loss_type == 'mae':
            return tf.reduce_mean(tf.abs(x_true - x_pred))
        elif self.loss_type == 'huber':
            delta = self.loss_params.get('delta', 1.0)
            error = x_true - x_pred
            abs_error = tf.abs(error)
            quadratic = tf.minimum(abs_error, delta)
            linear = abs_error - quadratic
            loss = 0.5 * tf.square(quadratic) + delta * linear
            return tf.reduce_mean(loss)
        elif self.loss_type == 'weighted_mse':
            amplitude_weight = self.loss_params.get('amplitude_weight', 0.2)
            sq_err = tf.square(x_true - x_pred)
            weights = 1.0 + amplitude_weight * tf.abs(x_true)
            return tf.reduce_mean(weights * sq_err)
        else:
            raise ValueError(f"Unknown loss_type: {self.loss_type}")

    def train_step(self, data):
        z_noisy, x_true = data
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(z_noisy)
            x_pred = self.decoder(z)
            recon_loss = self._compute_reconstruction_loss(x_true, x_pred)
            kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            total_loss = recon_loss + self.beta * kl_loss
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        z_noisy, x_true = data
        z_mean, z_log_var, z = self.encoder(z_noisy)
        x_pred = self.decoder(z)
        recon_loss = self._compute_reconstruction_loss(x_true, x_pred)
        kl_loss = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
        total_loss = recon_loss + self.beta * kl_loss
        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {m.name: m.result() for m in self.metrics}

    @property
    def metrics(self):
        return [self.total_loss_tracker, self.recon_loss_tracker, self.kl_loss_tracker]

class RobustVAE(keras.Model):
    def __init__(self, encoder, decoder, alpha=10.0, beta=0.1, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.alpha = alpha
        self.beta = beta
        self.epsilon = tf.Variable(1e-5, trainable=False, dtype=tf.float32)
        self.log_var = tf.Variable(0.0, trainable=True, dtype=tf.float32)
        self.log_var_optimizer = keras.optimizers.Adam(learning_rate=0.001)
        self.total_loss_tracker = keras.metrics.Mean(name='loss')
        self.recon_loss_tracker = keras.metrics.Mean(name='reconstruction_loss')
        self.kl_loss_tracker = keras.metrics.Mean(name='kl_loss')
        self.eps_tracker = keras.metrics.Mean(name='epsilon')
        self.log_var_tracker = keras.metrics.Mean(name='log_var')

    def call(self, inputs):
        z_mean, z_log_var, z = self.encoder(inputs)
        reconstructed = self.decoder(z)
        return reconstructed

    def train_step(self, data):
        z_noisy, x_true = data
        with tf.GradientTape(persistent=True) as tape:
            z_mean, z_log_var, z = self.encoder(z_noisy)
            x_pred = self.decoder(z)
            D = tf.cast(tf.shape(x_true)[1], tf.float32)
            inv_var = tf.exp(-self.log_var)
            sq_err = tf.square(x_true - x_pred)
            weighted_sq_err = tf.reduce_sum(sq_err * inv_var, axis=1)
            recon_likelihood = -0.5 * (weighted_sq_err + self.log_var * D + D * tf.math.log(2 * np.pi))
            kl_loss = -0.5 * tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
            r = recon_likelihood - self.beta * kl_loss
            log_eps = tf.math.log(self.epsilon)
            robust_elbo = tf.math.log(1.0 + tf.exp(r - log_eps)) + log_eps
            total_loss = -tf.reduce_mean(robust_elbo)
            kl_loss_mean = tf.reduce_mean(kl_loss)
            recon_loss_mean = tf.reduce_mean(sq_err)
        grads = tape.gradient(total_loss, self.trainable_weights)
        grads, _ = tf.clip_by_global_norm(grads, 5.0)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        grads_log_var = tape.gradient(total_loss, [self.log_var])
        if grads_log_var[0] is not None:
            self.log_var_optimizer.apply_gradients([(grads_log_var[0], self.log_var)])
        del tape
        self.log_var.assign(tf.clip_by_value(self.log_var, -5.0, 2.0))
        avg_elbo = tf.reduce_mean(r)
        new_log_eps = 0.99 * tf.math.log(self.epsilon) + 0.01 * tf.math.log(self.alpha * tf.exp(avg_elbo))
        self.epsilon.assign(tf.exp(new_log_eps))
        self.epsilon.assign(tf.maximum(self.epsilon, 1e-6))
        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss_mean)
        self.kl_loss_tracker.update_state(kl_loss_mean)
        self.eps_tracker.update_state(self.epsilon)
        self.log_var_tracker.update_state(self.log_var)
        return {m.name: m.result() for m in self.metrics}

    def test_step(self, data):
        z_noisy, x_true = data
        z_mean, z_log_var, z = self.encoder(z_noisy)
        x_pred = self.decoder(z)
        D = tf.cast(tf.shape(x_true)[1], tf.float32)
        inv_var = tf.exp(-self.log_var)
        sq_err = tf.square(x_true - x_pred)
        weighted_sq_err = tf.reduce_sum(sq_err * inv_var, axis=1)
        recon_likelihood = -0.5 * (weighted_sq_err + self.log_var * D + D * tf.math.log(2 * np.pi))
        kl_loss = -0.5 * tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
        r = recon_likelihood - self.beta * kl_loss
        log_eps = tf.math.log(self.epsilon)
        robust_elbo = tf.math.log(1.0 + tf.exp(r - log_eps)) + log_eps
        total_loss = -tf.reduce_mean(robust_elbo)
        kl_loss_mean = tf.reduce_mean(kl_loss)
        recon_loss_mean = tf.reduce_mean(sq_err)
        self.total_loss_tracker.update_state(total_loss)
        self.recon_loss_tracker.update_state(recon_loss_mean)
        self.kl_loss_tracker.update_state(kl_loss_mean)
        return {'loss': self.total_loss_tracker.result(),
                'reconstruction_loss': self.recon_loss_tracker.result(),
                'kl_loss': self.kl_loss_tracker.result()}

    @property
    def metrics(self):
        return [self.total_loss_tracker, self.recon_loss_tracker, self.kl_loss_tracker,
                self.eps_tracker, self.log_var_tracker]