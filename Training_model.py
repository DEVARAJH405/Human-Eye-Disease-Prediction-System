import tensorflow as tf
import matplotlib.pyplot as plt
import pickle
from tensorflow.keras.utils import image_dataset_from_directory

print("Training Script Started")
print("Loading Dataset...")

# ============= DATASET PATHS =============
DATASET_PATH = "Dataset - train+val+test"

training_set = image_dataset_from_directory(
    DATASET_PATH + "/train",
    labels="inferred",
    label_mode="categorical",
    batch_size=32,
    image_size=(224, 224),
    shuffle=True
)
print("Training Set Loaded")

validation_set = image_dataset_from_directory(
    DATASET_PATH + "/val",
    labels="inferred",
    label_mode="categorical",
    batch_size=32,
    image_size=(224, 224),
    shuffle=True
)
print("Validation Set Loaded")

# ============= MODEL CREATION =============
INPUT_SHAPE = (224, 224, 3)

mobnet = tf.keras.applications.MobileNetV3Large(
    input_shape=INPUT_SHAPE,
    include_top=True,
    weights="imagenet",
    classes=1000,
    include_preprocessing=True
)

model = tf.keras.models.Sequential([
    tf.keras.layers.Input(shape=INPUT_SHAPE),
    mobnet,
    tf.keras.layers.Dense(4, activation='softmax')
])

metrics_list = [
    'accuracy',
    tf.keras.metrics.F1Score(average='macro')
]

# *** FIXED: NO LEGACY OPTIMIZER ***
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.0001),
    loss='categorical_crossentropy',
    metrics=metrics_list
)

print("Model Summary:")
model.summary()

print("Training Started...")

# ============= TRAIN MODEL =============
EPOCHS = 15
training_history = model.fit(
    training_set,
    validation_data=validation_set,
    epochs=EPOCHS
)

print("Training Completed")

# ============= SAVE MODEL =============
print("Saving Model...")
model.save("Trained_Model.h5")
model.save("Trained_Model.keras")

# ============= SAVE HISTORY =============
with open('Training_history.pkl', 'wb') as f:
    pickle.dump(training_history.history, f)

# ============= LOAD TEST SET =============
print("Loading Test Set...")
test_set = image_dataset_from_directory(
    DATASET_PATH + "/test",
    labels="inferred",
    label_mode="categorical",
    batch_size=64,
    image_size=(224, 224),
    shuffle=False
)
print("Test Set Loaded")

# ============= EVALUATE MODEL =============
test_loss, test_acc, f1_score = model.evaluate(test_set)
print("\nTest Loss:", test_loss)
print("Test Accuracy:", test_acc)
print("F1 Score:", f1_score)

# ============= PLOT LOSS GRAPH =============
epochs = range(1, EPOCHS + 1)

plt.plot(epochs, training_history.history['loss'], label='Training Loss', color='red')
plt.plot(epochs, training_history.history['val_loss'], label='Validation Loss', color='blue')
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
plt.show()

print("Training Script Finished Successfully")
