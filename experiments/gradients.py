import neuron
def function(w):
    return (neuron.relu(2*w+1)-5)**2

def gradient(f,x,h): # derivative for a function 
    return (f(x+h) - f(x))/h

def loss_function(inp,weight,bias,target):
    return (neuron.relu(inp*weight+bias)-target)**2

def anal_gradient(a,y,x):
    return 2*(a-y)*x

derivative = gradient(function,3,0.000001)
print(derivative)
print(loss_function(2,3,1,5))
print(anal_gradient(7,5,2))