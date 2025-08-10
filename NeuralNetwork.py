import numpy as np

weights=np.around(np.random.uniform(size=6),2)
biases=np.around(np.random.uniform(size=3),2)

print(weights)
print(biases)

x_1=0.5
x_2=0.85
print('x1 is{} and x2 is {}'.format(x_1,x_2))

z11=x_1*weights[0]+x_2*weights[1]+biases[0]
print('The weighted sum of the inputs at the first node in the hidden layer is {}'.format(z11))

z12=x_1*weights[2]+x_2*weights[3]+biases[1]
print('The weighted sum of the inputs at the second node in the hidden layer is {}'.format(z12))

a_11 = 1.0 / (1.0 + np.exp(-z11))
print('The activation of the first node in the hidden layer is {}'.format(np.around(a_11, decimals=4)))

a_12=1.0/(1.0+np.exp(-z12))
print('The activation of the second node in the hidden layer is {}'.format(np.around(a_12, decimals=4)))

z2=a_11*weights[4]+a_12*weights[5]+biases[2]
print('The weighted sum of the inputs at the node in the output layer is {}'.format(np.around(z2, decimals=4)))

a_2 = 1.0 / (1.0 + np.exp(-z2))
print('The output of the network for x1 = 0.5 and x2 = 0.85 is {}'.format(np.around(a_2, decimals=4)))


def initialize_Network(num_inputs,  num_hidden_layers, num_nodes_hidden, num_nodes_output):
    num_nodes_previous = num_inputs
    network = {}

    for layer in range(num_hidden_layers +1):
        if layer == num_hidden_layers:
            layer_name='output'
            num_nodes=num_nodes_output
        else:
            layer_name='layer{}'.format(layer+1)
            num_nodes=num_nodes_hidden[layer]
    network[layer_name] = {}
    for node in range(num_nodes):
        node_name = 'node{}'.format(node+1)
        network[layer_name][node_name] = {'weights':np.around(np.random.uniform(size=num_nodes_previous),decimals=2),
                                          'biases':np.around(np.random.uniform(size=1),decimals=2)}
    num_nodes_previous=num_nodes
    return network


network=initialize_Network(5,3,[3,2,3],1)