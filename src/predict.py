import numpy as np
import preprocessing
import neuron
from pathlib import Path

MODEL_PATH = Path(__file__).resolve().parent.parent / "model_weights.npz"
x = np.load(MODEL_PATH)
w_layer = x["w_layer"]
bias_hl = x["bias_hl"]
w_output = x["w_output"]
bias_o = x["bias_o"]
b = int(len(preprocessing.x_test)/100)
l = []
count = 0
for batch in range(b):
    start = batch*100
    end = start + 100
    x_test = preprocessing.x_test[start:end]
    labels_test = preprocessing.y_test[start:end]
    a1 = neuron.relu(neuron.neuron(x_test,w_layer,bias_hl))
    out = neuron.softmax(neuron.neuron(a1,w_output,bias_o))
    loss = neuron.batch_cross_entropy(out,labels_test)
    l.append(loss)
    print(loss)
    predictions = np.argmax(out,axis=1)
    accuracy = np.mean(predictions == labels_test)
    count += np.sum(predictions == labels_test)
    print(accuracy)
print(np.mean(l))
print(count/len(preprocessing.y_test))