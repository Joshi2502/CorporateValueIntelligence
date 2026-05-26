import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

from .scoring_model import SIGNAL_COLS, _synthetic_features


def _build_autoencoder(input_dim: int = 7):
    inp = tf.keras.Input(shape=(input_dim,))
    encoded = tf.keras.layers.Dense(4, activation="relu")(inp)
    decoded = tf.keras.layers.Dense(input_dim, activation="sigmoid")(encoded)
    model = tf.keras.Model(inp, decoded)
    model.compile(optimizer="adam", loss="mse")
    return model


def detect_anomalies(df) -> tuple:
    X_synth = _synthetic_features(n=300)
    scaler = MinMaxScaler()
    X_synth_norm = scaler.fit_transform(X_synth).astype(np.float32)

    ae = _build_autoencoder()
    ae.fit(X_synth_norm, X_synth_norm, epochs=100, batch_size=32, verbose=0)

    # threshold from synthetic reconstruction errors (95th percentile)
    synth_recon = ae.predict(X_synth_norm, verbose=0)
    synth_errors = np.mean((X_synth_norm - synth_recon) ** 2, axis=1)
    threshold = float(np.percentile(synth_errors, 95))

    X_real = df[SIGNAL_COLS].values.astype(np.float32)
    X_real_norm = scaler.transform(X_real).astype(np.float32)
    recon = ae.predict(X_real_norm, verbose=0)
    errors = np.mean((X_real_norm - recon) ** 2, axis=1)
    flags = errors > threshold

    return errors, flags
