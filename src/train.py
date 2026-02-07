from preprocess import get_data_generators
from model import build_model

train_data, test_data = get_data_generators()
model = build_model()
model.fit(train_data, epochs=15, validation_data=test_data)
model.save("models/asl_model.h5")