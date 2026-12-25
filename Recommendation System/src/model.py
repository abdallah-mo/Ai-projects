import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


def build_model(
    num_users,
    num_items,
    embedding_size=64,
    mlp_layers=None,
    dropout_rate=0.2,
    learning_rate=0.001,
):
    if mlp_layers is None:
        mlp_layers = [128, 64, 32]

    user_input = keras.Input(shape=(1,), dtype=tf.int32, name="user_input")
    item_input = keras.Input(shape=(1,), dtype=tf.int32, name="item_input")

    user_embedding_gmf = layers.Embedding(
        num_users, embedding_size, name="user_embedding_gmf"
    )
    item_embedding_gmf = layers.Embedding(
        num_items, embedding_size, name="item_embedding_gmf"
    )
    user_embedding_mlp = layers.Embedding(
        num_users, embedding_size, name="user_embedding_mlp"
    )
    item_embedding_mlp = layers.Embedding(
        num_items, embedding_size, name="item_embedding_mlp"
    )

    user_emb_gmf = user_embedding_gmf(user_input)
    item_emb_gmf = item_embedding_gmf(item_input)
    gmf_vector = layers.Multiply(name="gmf_mul")([user_emb_gmf, item_emb_gmf])

    user_emb_mlp = user_embedding_mlp(user_input)
    item_emb_mlp = item_embedding_mlp(item_input)
    mlp_vector = layers.Concatenate(name="mlp_concat")([user_emb_mlp, item_emb_mlp])

    for i, units in enumerate(mlp_layers):
        mlp_vector = layers.Dense(units, activation="relu", name=f"mlp_dense_{i}")(
            mlp_vector
        )
        mlp_vector = layers.Dropout(dropout_rate, name=f"mlp_dropout_{i}")(mlp_vector)
        mlp_vector = layers.BatchNormalization(name=f"mlp_bn_{i}")(mlp_vector)

    gmf_output = layers.Dense(embedding_size, activation="relu", name="gmf_dense")(
        gmf_vector
    )

    combined = layers.Concatenate(name="concat_gmf_mlp")([gmf_output, mlp_vector])
    output = layers.Dense(1, activation="sigmoid", name="final_output")(combined)

    output = layers.Flatten(name="flatten_output")(output)

    model = keras.Model(inputs=[user_input, item_input], outputs=output, name="NCF")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy", keras.metrics.AUC(name="auc")],
    )

    return model
