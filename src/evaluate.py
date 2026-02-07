import tensorflow as tf
from preprocess import get_data_generators

_, test_data = get_data_generators()
model = tf.keras.models.load_model("models/asl_model.h5")
loss, acc = model.evaluate(test_data)
print("Test Accuracy:", acc)