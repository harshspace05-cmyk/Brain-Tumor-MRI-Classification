
import os
import tensorflow as tf
import matplotlib.pyplot as plt

# 1. Dataset settings
dataset_path = r"D:\ISRO PROJECT\Practise Datasets\Brain_tumor_MRI"
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 15
SEED = 42

# 2. Load training data
train_data = tf.keras.utils.image_dataset_from_directory(
    os.path.join(dataset_path, "Training"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="training",
    seed=SEED,
    label_mode="int"
)

# 3. Load validation data
val_data = tf.keras.utils.image_dataset_from_directory(
    os.path.join(dataset_path, "Training"),
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    subset="validation",
    seed=SEED,
    label_mode="int"
)

class_names = train_data.class_names
print("Classes:", class_names)

# 4. Normalize images
train_data = train_data.map(
    lambda images, labels: (images / 255.0, labels)
)
val_data = val_data.map(
    lambda images, labels: (images / 255.0, labels)
)

# 5. Build the custom CNN
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(128, 128, 3)),

    tf.keras.layers.Conv2D(32, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(64, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Conv2D(128, 3, activation="relu"),
    tf.keras.layers.MaxPooling2D(),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.5),
    tf.keras.layers.Dense(len(class_names), activation="softmax")
])

# 6. Compile
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0003),
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# 7. Save the best model based on validation loss
checkpoint = tf.keras.callbacks.ModelCheckpoint(
    "brain_tumor_best.keras",
    monitor="val_loss",
    save_best_only=True,
    verbose=1
)

# 8. Train (runs up to 15 epochs)
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=[checkpoint]
)

print("\nTraining finished.")
print("Best model saved as brain_tumor_best.keras")

