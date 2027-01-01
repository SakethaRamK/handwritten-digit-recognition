# MNIST Dataset

The MNIST dataset is used to train and evaluate the handwritten digit recognition neural network.

It consists of 28 × 28 grayscale images of handwritten digits ranging from 0 to 9, along with their corresponding labels.

## Dataset Setup

The dataset is stored in NumPy `.npz` format and is loaded using NumPy.

To use the dataset:

1. Download the MNIST dataset in `.npz` format.
2. Rename the file to `mnist.npz` if necessary.
3. Place it in this directory.

The preprocessing script loads the dataset, separates the training and testing data, reshapes the images into 784-element input vectors and normalizes the pixel values to the range 0–1.