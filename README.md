# Handwritten Digit Recognition

This project is built using Python and NumPy to recognize handwritten digits from 0 to 9 using the MNIST dataset.

I implemented the neural network using NumPy, including the forward propagation, backpropagation, activation functions and loss calculations. I also built a graphical interface using PySide6 where digits can be drawn and passed to the trained model for prediction.

## Features

- Neural network implemented using NumPy.
- Training using the MNIST dataset.
- Manual implementation of forward propagation and backpropagation.
- ReLU and Softmax activation functions.
- Cross-entropy loss.
- Mini-batch gradient descent.
- GUI for drawing and recognizing digits.
- Displays the predicted digit and confidence score.

## Neural Network

The network takes a 28 × 28 grayscale image as input. Each image is flattened into an array of 784 values, with pixel intensities normalized between 0 and 1.

The network has one hidden layer containing 16 neurons. Each neuron takes the input values, multiplies them by their corresponding weights, adds a bias and passes the result through the ReLU activation function.

The hidden layer's output is then passed to the output layer, which contains 10 neurons, one for each digit from 0 to 9. Softmax is applied to the output to obtain a score for each digit.

During training, cross-entropy loss is used to measure the difference between the predicted output and the actual label. Backpropagation is used to calculate the gradients, and the weights and biases are updated using mini-batch gradient descent.

## Technologies Used

- Python
- NumPy
- PySide6
- MNIST dataset

## Running the Project

Clone the repository:

```bash
git clone https://github.com/SakethaRamK/handwritten-digit-recognition.git
cd handwritten-digit-recognition
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python src/app.py
```

Draw a digit on the canvas and click **Predict** to get the model's prediction. Use **Clear** to draw another digit.

The trained model weights are included in the repository, so the application can be run without training the network again.

## Application Results

The following images show some predictions made using the GUI, including both correct and incorrect results.

### Correct Predictions

![Correct prediction 1](screenshots/gui1.png)
![Correct prediction 2](screenshots/gui2.png)
![Correct prediction 3](screenshots/gui3.png)
![Correct prediction 4](screenshots/gui4.png)

### Incorrect Prediction

![Incorrect prediction](screenshots/gui5.png)

## Training the Network

To train the network again, download the MNIST dataset in `.npz` format and place `mnist.npz` inside the `dataset` directory.

Run:

```bash
python src/network.py
```

The trained weights will be saved in `model_weights.npz`.

## Evaluation

The model achieved approximately **95.88% accuracy** on the MNIST test dataset.

## Future Improvements

- Improve preprocessing of digits drawn through the GUI.
- Experiment with different network architectures.
- Improve recognition of digits that are occasionally misclassified.