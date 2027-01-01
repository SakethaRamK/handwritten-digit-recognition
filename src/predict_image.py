import numpy as np
import neuron
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / "model_weights.npz"
x = np.load(MODEL_PATH)
w_layer = x["w_layer"]
bias_hl = x["bias_hl"]
w_output = x["w_output"]
bias_o = x["bias_o"]

def predict(arr):
    img = arr.reshape(-1,784)
    img = (img/255)
    a1 = neuron.relu(neuron.neuron(img,w_layer,bias_hl))
    out = neuron.softmax(neuron.neuron(a1,w_output,bias_o))
    prediction =  int(np.argmax(out,axis=1)[0])
    confidence = float(np.max(out,axis=1)[0]) * 100
    return (prediction,confidence)