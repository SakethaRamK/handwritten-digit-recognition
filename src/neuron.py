import numpy as np
def neuron(inputs,weights,bias):
    output = np.dot(inputs,weights) + bias # takes dot product for both the arrays
    return output

def actfunc(weight_sum):  #it is a step function weight_sum is one value
    return 1 if weight_sum >= 0 else 0

def relu(x): #returns the value if it is above 0 else 0
    return np.maximum(0,x) # returns the maximum between 0 and an element in the array

def sigmoid(x):
    return 1/(1+np.exp(-x)) # returns a value between 0 and 1

def softmax(x): # return a value between 0 and 1 for probability and they add up to 1
    maximum = np.max(x,axis=1,keepdims=True)
    x = x - maximum
    output = np.exp(x)
    output /= np.sum(output,axis=1,keepdims=True)
    return output

def cross_entropy_loss(output,label):
    return np.log(1/(output[label]+1e-15)) # it is natural log, function is -log(output[index])

def batch_cross_entropy(output,label):
    arr = []  # x = output[np.arange(len(output)),label] gives [[0,1][1,0]] then index as 0 row 1 column
    for i in range(len(output)):
        arr.append(cross_entropy_loss(output[i],label[i]))
    return np.mean(arr)