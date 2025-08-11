#first tensorflow matplotlib project

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2' #SUPRESS LOG

import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

#1. load mnist dataset
print("loading data...")
(train_images, train_labels), (test_images, test_labels) = tf.keras.datasets.mnist.load_data()

#normalized pixel values (0-255 -> 0-1)
train_images, test_images = train_images / 255.0, test_images / 255.0

#2. build the model

model = models.Sequential([
    layers.Flatten(input_shape=(28, 28)),
    layers.Dense(128, activation='relu'),
    layers.Dense(10, activation='softmax')
    ])

#3. compile the model

model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'])

#4. train the model
print("training model...")
model.fit(train_images, train_labels, epochs=5, verbose=1)

#5. evaluate on the test set
test_loss, test_acc = model.evaluate(test_images, test_labels, verbose=0)
print(f"test accuracy: {test_acc * 100:.2f}%")

#6. predict and visualize some results
predictions = model.predict(test_images)

# plot first 5 predictions

for i in range(5):
    plt.imshow(test_images[i], cmap=plt.cm.binary)
    plt.title(f"predicted: {predictions[i].argmax()}, True: {test_labels[i]}")
    plt.axis(False)
    plt.savefig("output.png")
    print("saved output as output.png:")
