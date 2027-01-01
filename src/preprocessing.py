import numpy
from pathlib import Path
import os
print(os.getcwd())

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = BASE_DIR / "dataset" / "mnist.npz"
data = numpy.load(DATASET_PATH)

x_train = data["x_train"]
y_train = data["y_train"]
x_test = data["x_test"]
y_test = data["y_test"]
image = x_train[0]
label = y_train[0]
x_train = x_train.reshape(-1,784) # reshape to convert from 28 X 28 to 1 X 784
x_test = x_test.reshape(-1,784) # flatten for individual image 
x_train = (x_train/255)
x_test = (x_test/255) # divide directly
test_image = x_train[0:1]
test_label = y_train[0:1]