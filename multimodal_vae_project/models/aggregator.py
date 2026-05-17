import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

class AttentionAggregator(keras.Model):
    def __init__(self, encoders, latent_dims, hidden_dim=16,
                 loss_type='mse', loss_params=None, **kwargs):
        super().__init__(**kwargs)
        self.encoders = encoders
        self.latent_dims = latent_dims
        self.num_sensors = len(encoders)
        self.hidden_dim = hidden_dim
        self.loss_type = loss_type
        self.loss_params = loss_params or {}

        # Проекционные слои для каждого датчика
        self.proj_layers = []
        for i, dim in enumerate(latent_dims):
            proj = layers.Dense(hidden_dim, activation='tanh', name=f'proj_sensor_{i}')
            self.proj_layers.append(proj)

        # Слои внимания
        self.key_dense = layers.Dense(32, activation='tanh')
        self.query_dense = layers.Dense(32, activation='tanh')

        # Регрессор
        self.regressor = keras.Sequential([
            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            layers.Dense(32, activation='relu'),
            layers.BatchNormalization(),
            layers.Dense(1)
        ])

    
        self.total_loss_tracker = keras.metrics.Mean(name='loss')
        self.mae_metric = keras.metrics.MeanAbsoluteError(name='mae')

    def build(self, input_shape):
        batch_size = input_shape[0][0]
        for i, proj in enumerate(self.proj_layers):
            proj.build((batch_size, 2 * self.latent_dims[i]))
        self.key_dense.build((batch_size, self.num_sensors, self.hidden_dim))
        self.query_dense.build((batch_size, self.num_sensors, self.hidden_dim))
        self.regressor.build((batch_size, self.hidden_dim))
        super().build(input_shape)

    def call(self, inputs_list, training=False):
        latent_means = []
        latent_logvars = []
        for i, inp in enumerate(inputs_list):
            z_mean, z_log_var, _ = self.encoders[i](inp, training=False)
            latent_means.append(z_mean)
            latent_logvars.append(z_log_var)

        features = []
        for i in range(self.num_sensors):
            var = tf.exp(latent_logvars[i])
            concat = tf.concat([latent_means[i], var], axis=-1)
            proj_feat = self.proj_layers[i](concat)
            features.append(proj_feat)

        features_stacked = tf.stack(features, axis=1)  

        keys = self.key_dense(features_stacked)
        queries = self.query_dense(features_stacked)
        energy = tf.matmul(queries, keys, transpose_b=True)
        attention_weights = tf.nn.softmax(energy, axis=-1)
        weighted_features = tf.matmul(attention_weights, features_stacked)
        context = tf.reduce_mean(weighted_features, axis=1)

        output = self.regressor(context, training=training)
        output = tf.clip_by_value(output, -10.0, 10.0)
        return output

    def _compute_loss(self, x_true, x_pred):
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
        inputs_list, x_true = data
        with tf.GradientTape() as tape:
            x_pred = self(inputs_list, training=True)
            loss = self._compute_loss(x_true, x_pred)
        grads = tape.gradient(loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(loss)
        self.mae_metric.update_state(x_true, x_pred)
        return {'loss': self.total_loss_tracker.result(), 'mae': self.mae_metric.result()}

    def test_step(self, data):
        inputs_list, x_true = data
        x_pred = self(inputs_list, training=False)
        loss = self._compute_loss(x_true, x_pred)
        self.total_loss_tracker.update_state(loss)
        self.mae_metric.update_state(x_true, x_pred)
        return {'loss': self.total_loss_tracker.result(), 'mae': self.mae_metric.result()}

    @property
    def metrics(self):
        return [self.total_loss_tracker, self.mae_metric]