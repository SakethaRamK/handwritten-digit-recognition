import numpy as np
import neuron
import preprocessing
import math
from pathlib import Path

w_layer = np.random.randn(784,16)*math.sqrt(2/784) # 16 neurons in hidden layer (He initialization)
bias_hl = np.zeros(16) # hidden bias 0 array
w_output = np.random.randn(16,10)*math.sqrt(1/16) # for output layer (Xavier initialization)
bias_o = np.zeros(10) # output bias 0 array
alpha = 0.6


batches = int(len(preprocessing.x_train)/100)
for epoch in range(50):
    index = np.random.permutation(len(preprocessing.x_train))
    shuffle_x = preprocessing.x_train[index]
    shuffle_labels = preprocessing.y_train[index]
    for batch in range(batches):
        start = batch*100
        end = start + 100
        x = shuffle_x[start:end]
        z1 = neuron.relu(neuron.neuron(x,w_layer,bias_hl)) 
        out = neuron.softmax(neuron.neuron(z1,w_output,bias_o))
        labels = shuffle_labels[start:end]
        y = np.eye(10)[labels]
        loss = neuron.batch_cross_entropy(out, labels)
        dz2 = (out-y)/len(x)
        dw2 = np.dot(np.transpose(z1),dz2)
        db2 = np.sum(dz2,axis=0)
        da1 = np.dot(dz2,np.transpose(w_output))
        dz1 = da1*(z1>0)
        dw1 = np.dot(np.transpose(x),dz1)
        db1 = np.sum(dz1,axis=0)
        w_layer = w_layer - alpha*dw1
        bias_hl = bias_hl - alpha*db1
        w_output = w_output - alpha*dw2
        bias_o = bias_o - alpha*db2
MODEL_PATH = Path(__file__).resolve().parent.parent / "model_weights.npz"
np.savez(MODEL_PATH,w_layer = w_layer,bias_hl = bias_hl,w_output = w_output,bias_o = bias_o)
   

"""
x = preprocessing.test_image # use x.shape for the dimension
z1 = neuron.relu(neuron.neuron(x,w_layer,bias_hl)) # network
out = neuron.softmax(neuron.neuron(z1,w_output,bias_o))
label = preprocessing.test_label[0]
f = neuron.cross_entropy_loss(out,label)
print(np.argmax(out)) # np.argmax gives the index of the max element
print(label)
print(f)
"""

"""
print(dz2.shape)
print(dw2.shape)
print(db2.shape)
print(dz1.shape)
print(y[:3])
print(x.shape)
print(z1.shape)
print(out.shape)
print(labels.shape)
print(loss)
print(y.shape)
"""