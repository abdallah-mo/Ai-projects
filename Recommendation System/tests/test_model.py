import os
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.model import build_model


def test_model_creation():
    model = build_model(num_users=100, num_items=50, embedding_size=16)

    assert model is not None
    assert len(model.layers) > 0
    assert model.output_shape == (None, 1)

    layer_names = [layer.name for layer in model.layers]
    assert "user_input" in layer_names
    assert "item_input" in layer_names


def test_model_prediction_shape():
    tf.keras.utils.set_random_seed(42)
    model = build_model(num_users=100, num_items=50, embedding_size=16)
    user_input = np.array([[0], [1], [2]], dtype=np.int32)
    item_input = np.array([[10], [20], [30]], dtype=np.int32)

    preds = model.predict([user_input, item_input], verbose=0)
    assert preds.shape == (3, 1)
    assert all(0 <= p <= 1 for p in preds.flatten())


def test_model_training_step():
    tf.keras.utils.set_random_seed(42)
    model = build_model(num_users=50, num_items=30, embedding_size=16)
    user_input = np.array([[0], [1], [2], [3]], dtype=np.int32)
    item_input = np.array([[5], [10], [15], [20]], dtype=np.int32)
    labels = np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32)

    history = model.fit(
        [user_input, item_input],
        labels,
        batch_size=2,
        epochs=2,
        verbose=0,
    )

    assert "loss" in history.history
    assert len(history.history["loss"]) == 2


def test_model_embedding_layer():
    model = build_model(num_users=100, num_items=50, embedding_size=32)
    emb_layer = model.get_layer("item_embedding_gmf")
    weights = emb_layer.get_weights()
    assert len(weights) > 0
    assert weights[0].shape == (50, 32)
