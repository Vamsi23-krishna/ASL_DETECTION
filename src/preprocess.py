import os
from tensorflow.keras.preprocessing.image import ImageDataGenerator

BASE_DIR = os.getcwd()
train_path = os.path.join(BASE_DIR, "data", "train")
# No test_path needed now

print("Train path:", train_path)

def get_data_generators():
    datagen = ImageDataGenerator(
        rescale=1./255,
        validation_split=0.2,  # 20% of train for validation/test
        rotation_range=15,     # Optional: light augmentation for train
        width_shift_range=0.1,
        height_shift_range=0.1,
        horizontal_flip=True
    )

    train_data = datagen.flow_from_directory(
        train_path,
        target_size=(64, 64),
        batch_size=32,
        class_mode='categorical',
        subset='training'      # 80% for training (~69,600 samples)
    )

    test_data = datagen.flow_from_directory(
        train_path,            # Reuse train path
        target_size=(64, 64),
        batch_size=32,
        class_mode='categorical',
        subset='validation'    # 20% for testing (~17,400 samples)
    )

    print("Train samples:", train_data.samples)
    print("Test samples:", test_data.samples)

    return train_data, test_data
