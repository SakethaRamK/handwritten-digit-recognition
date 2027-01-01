import neuron
def backprop(x,w1,b1,w2,b2,y):
    z1 = x*w1 + b1
    a1 = neuron.relu(z1)
    z2 = a1*w2 + b2
    L = (z2 - y) ** 2
    dl_db2 = 2*(z2-y)
    dl_dw2 = dl_db2*a1
    relu_der = 1 if z1 > 0 else 0
    dl_dw1 = dl_db2*w2*relu_der*x
    dl_db1 = dl_db2*w2*relu_der
    return (L,dl_dw1,dl_db1,dl_dw2,dl_db2)

def grad_desc(alpha,w1,b1,w2,b2,x,y):
    props = backprop(x,w1,b1,w2,b2,y)
    w1_new = w1 - alpha*props[1]
    b1_new = b1 - alpha*props[2]
    w2_new = w2 - alpha*props[3]
    b2_new = b2 - alpha*props[4]
    return (props[0],w1_new,b1_new,w2_new,b2_new)

out = grad_desc(0.01,3,1,2,1,2,10)
for i in range(100):
    print(f"{i} {out[0]}")
    out = grad_desc(0.01,out[1],out[2],out[3],out[4],2,10)
    