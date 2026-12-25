import os
import sys

import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from data.download import download_movielens_1m
from src.evaluate import evaluate_recommendations, print_metrics
from src.model import build_model
from src.preprocessing import prepare_data

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")


def train(epochs=20, batch_size=512, learning_rate=0.001, embedding_size=64):
    tf.keras.utils.set_random_seed(42)
    data_dir = download_movielens_1m()
    ratings_path = os.path.join(data_dir, "ratings.dat")
    movies_path = os.path.join(data_dir, "movies.dat")

    data = prepare_data(ratings_path, movies_path)

    train_df = data["train"]
    test_df = data["test"]
    num_users = data["num_users"]
    num_items = data["num_items"]

    model = build_model(
        num_users=num_users,
        num_items=num_items,
        embedding_size=embedding_size,
        learning_rate=learning_rate,
    )

    model.summary()

    train_user_input = train_df["user_idx"].values.astype(np.int32).reshape(-1, 1)
    train_item_input = train_df["item_idx"].values.astype(np.int32).reshape(-1, 1)
    train_labels = train_df["rating"].values.astype(np.float32)

    validation = data["validation"]
    val_user = validation["user_idx"].to_numpy(dtype=np.int32).reshape(-1, 1)
    val_item = validation["item_idx"].to_numpy(dtype=np.int32).reshape(-1, 1)
    val_labels = validation["rating"].to_numpy(dtype=np.float32)

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(MODELS_DIR, "ncf_best.keras"),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-5,
            verbose=1,
        ),
    ]

    history = model.fit(
        x=[train_user_input, train_item_input],
        y=train_labels,
        batch_size=batch_size,
        epochs=epochs,
        validation_data=([val_user, val_item], val_labels),
        callbacks=callbacks,
        verbose=1,
    )

    model.save(os.path.join(MODELS_DIR, "ncf_final.keras"))
    print("Model saved to models/ncf_final.keras")

    print("\nEvaluating on test set...")
    metrics = evaluate_recommendations(
        model=model,
        user_indices=test_df["user_idx"].values,
        item_indices=test_df["item_idx"].values,
        ratings=test_df["rating"].values,
        num_items=num_items,
        seen=data["seen"],
        k=10,
        batch_size=batch_size,
    )
    print_metrics(metrics)

    return model, data, history


if __name__ == "__main__":
    model, data, history = train()
