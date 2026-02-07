from tensorflow.keras import layers, models

def build_model():
    model = models.Sequential([
        layers.Conv2D(32,(3,3),activation='relu',input_shape=(64,64,3)),
        layers.MaxPooling2D(),

        layers.Conv2D(64,(3,3),activation='relu'),
        layers.MaxPooling2D(),

        layers.Conv2D(128,(3,3),activation='relu'),
        layers.MaxPooling2D(),

        layers.Flatten(),
        layers.Dense(256,activation='relu'),
        layers.Dense(29,activation='softmax'),
    ])
    model.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    return model

import numpy as np
model = build_model()

x = np.random.rand(4,64,64,3).astype("float32")

y = model.predict(x)
print("Output shape:", y.shape)