import tensorflow as tf
from keras.utils import plot_model
from tensorflow.keras import layers, models, Input
from tensorflow.keras.utils import to_categorical
from sklearn.metrics import classification_report
import numpy as np
import os
from Sub_Functions.Evaluate import main_est_parameters
from keras.optimizers import Adam

from tensorflow.keras import layers, models


class StructuralAttention(layers.Layer):
    def __init__(self, num_heads, embed_dim, mlp_dim):
        super(StructuralAttention, self).__init__()
        self.num_heads = num_heads
        self.embed_dim = embed_dim
        self.mlp_dim = mlp_dim

        # Layer Normalization
        self.layer_norm = layers.LayerNormalization(epsilon=1e-6)

        # Multi-Head Self Attention
        self.multi_head_attention = layers.MultiHeadAttention(num_heads=self.num_heads, key_dim=self.embed_dim)

        # MLP (Feed-Forward Network)
        self.dense_1 = layers.Dense(self.mlp_dim, activation='relu')
        self.dense_2 = layers.Dense(self.embed_dim)  # Output is of the same dimension as input

    def call(self, inputs, scope, training=False):
        """
        Args:
            inputs: Tensor, the input tokens
            scope: Tensor, the scope for aggregation (either foreground or background)
            training: Bool, whether we are in training mode or not
        """
        # Step 1: Layer Normalization
        x = self.layer_norm(inputs)

        # Step 2: Multi-Head Self-Attention (MSA)
        # The attention is applied to the input sequence based on the scope (foreground or background)
        attention_output = self.multi_head_attention(query=x, value=x, key=x)

        # Step 3: Add skip connection (residual connection)
        attention_output = attention_output + inputs

        # Step 4: MLP Layer (Feed-forward Network)
        x = self.layer_norm(attention_output)
        mlp_output = self.dense_1(x)
        mlp_output = self.dense_2(mlp_output)

        # Step 5: Add skip connection again (final residual connection)
        output = mlp_output + attention_output

        return output

    def get_config(self):
        """
        Returns the configuration of the layer, including its arguments.
        """
        config = super(StructuralAttention, self).get_config()
        config.update({
            'num_heads': self.num_heads,
            'embed_dim': self.embed_dim,
            'mlp_dim': self.mlp_dim
        })
        return config

def cbam_block(input_feature, ratio=8):
    channel = input_feature.shape[-1]

    shared_layer_one = layers.Dense(channel // ratio,
                                    activation='relu',
                                    kernel_initializer='he_normal',
                                    use_bias=True,
                                    bias_initializer='zeros')
    shared_layer_two = layers.Dense(channel,
                                    kernel_initializer='he_normal',
                                    use_bias=True,
                                    bias_initializer='zeros')

    # Channel Attention
    avg_pool = layers.GlobalAveragePooling2D()(input_feature)
    avg_pool = layers.Reshape((1, 1, channel))(avg_pool)
    avg_pool = shared_layer_one(avg_pool)
    avg_pool = shared_layer_two(avg_pool)

    max_pool = layers.GlobalMaxPooling2D()(input_feature)
    max_pool = layers.Reshape((1, 1, channel))(max_pool)
    max_pool = shared_layer_one(max_pool)
    max_pool = shared_layer_two(max_pool)

    cbam_feature = layers.Add()([avg_pool, max_pool])
    cbam_feature = layers.Activation('sigmoid')(cbam_feature)
    channel_refined_feature = layers.Multiply()([input_feature, cbam_feature])

    # Spatial Attention
    avg_pool = tf.reduce_mean(channel_refined_feature, axis=-1, keepdims=True)
    max_pool = tf.reduce_max(channel_refined_feature, axis=-1, keepdims=True)
    concat = layers.Concatenate(axis=-1)([avg_pool, max_pool])
    spatial_attention = layers.Conv2D(filters=1,
                                      kernel_size=7,
                                      strides=1,
                                      padding='same',
                                      activation='sigmoid',
                                      kernel_initializer='he_normal',
                                      use_bias=False)(concat)
    refined_feature = layers.Multiply()([channel_refined_feature, spatial_attention])
    return refined_feature


# --- Hybrid Structural Attention Enabled Explainable CNN ---


def blocks(input_shape, num_classes, out_channels=64, window_size=7, threshold=0.5):
    """
    Define the hybrid model with Structural Attention integrated.
    """
    inputs = Input(shape=input_shape)

    # Initial Convolution Block
    x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    # Apply Structural Attention after the first convolutional block
    sa_block = StructuralAttention(num_heads=2, embed_dim=32, mlp_dim=64)

    # Pass None for scope (or you can use a binary mask or real scope data here)
    x = sa_block(x, scope=None)  # Integrating the Structural Attention block

    # Apply CBAM Attention Block
    x = cbam_block(x)  # Attention block

    # Continue with additional layers after attention block
    x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    # Global Average Pooling
    x = layers.GlobalAveragePooling2D()(x)

    # Fully connected layers
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation='softmax', name="output")(x)

    # Define the model
    model = models.Model(inputs=inputs, outputs=[outputs])
    return model




# --- Proposed Function to Train and Evaluate ---
def proposed_model(x_train, x_test, y_train, y_test, train_percent, DB):
    input_shape = x_train.shape[1:]
    num_classes = len(np.unique(y_train))

    # One-hot encode labels
    y_train_cat = to_categorical(y_train, num_classes)
    y_test_cat = to_categorical(y_test, num_classes)

    model = blocks(input_shape, num_classes)

    # model.compile(optimizer='adam',
    #               loss={'output': 'categorical_crossentropy', 'attention_map': lambda y_true, y_pred: 0.0},
    #               metrics={'output': 'accuracy'})

    model.compile(optimizer=Adam(learning_rate=0.001), loss="categorical_crossentropy", metrics=["accuracy"])
    os.makedirs("Architectures/", exist_ok=True)

    # model.fit(x_train, {'output': y_train_cat, 'attention_map': np.zeros((x_train.shape[0], 25, 25, 1))},
    #           validation_data=(x_test, {'output': y_test_cat, 'attention_map': np.zeros((x_test.shape[0], 25, 25, 1))}),
    #           epochs=epochs,
    #           verbose=2)

    # y_pred_probs, _ = model.predict(x_test)
    # y_pred = np.argmax(y_pred_probs, axis=1)
    #
    # print("\nClassification Report:\n")
    # print(classification_report(y_test, y_pred))
    #
    # metrics = {
    #     'accuracy': np.mean(y_pred == y_test),
    #     'classification_report': classification_report(y_test, y_pred, output_dict=True)
    # }
    #
    # return metrics

    base_epochs = [1, 200, 300, 400, 500]
    total_epochs = base_epochs[-1]

    Checkpoint_dir = f"Checkpoint/{DB}/TP_{int(train_percent * 100)}"
    os.makedirs(Checkpoint_dir, exist_ok=True)
    metric_path = f"Analysis/Performance_Analysis/With_Smote/{DB}/"
    os.makedirs(metric_path, exist_ok=True)
    prev_epoch = 0

    for ep in reversed(base_epochs):
        ckt_path = os.path.join(Checkpoint_dir, f"model_epoch_{ep}.weights.h5")
        metrics_path = os.path.join(metric_path, f"metrics_{train_percent}percent_epoch{ep}.npy")
        if os.path.exists(ckt_path) and os.path.exists(metrics_path):
            print(f"Found existing full checkpoint and metrics for epoch {ep}, loading and resuming...")
            model.load_weights(ckt_path)
            prev_epoch = ep
            break

    metrics_all = {}
    for end_epochs in base_epochs:
        if end_epochs <= prev_epoch:
            continue

        print(f" Training from epoch {prev_epoch + 1} to {end_epochs} for TP={train_percent}%...")

        ckt_path = os.path.join(Checkpoint_dir, f"model_epoch_{end_epochs}.weights.h5")
        metrics_path = os.path.join(metric_path, f"metrics_{train_percent}percent_epoch{end_epochs}.npy")

        try:
            model.fit(x_train, y_train_cat, epochs=end_epochs, initial_epoch=prev_epoch, batch_size=8,
                      validation_split=0.2)
            plot_model(model, to_file=f"Architectures/model_architecture.png", show_shapes=True, show_layer_names=True)
            model.save(f"Saved_model/{DB}_model.h5")
            model.save_weights(ckt_path)
            print(f"Checkpoint saved at: {ckt_path}")

            preds = model.predict(x_test)
            y_pred2 = np.argmax(preds, axis=1)
            y_test_labels = np.argmax(y_test_cat, axis=1)
            metrics = main_est_parameters(y_test_labels, y_pred2)

            metrics_all[f"epoch_{end_epochs}"] = metrics
            np.save(metrics_path, metrics)
            print(f"Metrics saved at: {metrics_path}")
            prev_epoch = end_epochs
            model.save(f"Saved_model/{DB}_model.h5")
            model.save(f"Saved_model/{DB}_model.keras")
        except KeyboardInterrupt:
            print(
                f"Training interrupted during epoch chunk {prev_epoch + 1}-{end_epochs}. Not saving checkpoint or metrics.")
            raise
        print(f"\nCompleted training for {train_percent}% up to {prev_epoch} epochs.")
    return metrics_all
