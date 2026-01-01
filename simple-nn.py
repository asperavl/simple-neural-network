import numpy as np
import matplotlib.pyplot as plt

def sigmoid(x):
    #we're defining the sigmoid function (activation function)

    return 1/(1+np.exp(-x))

def deriv_sigmoid(x):
    #the derivative of the sigmoid, f'(x) = f(x)*(1-f(x))
    
    fx = sigmoid(x)
    return fx*(1-fx)

def mse_loss(y_true,y_pred):
    #this finds the difference between predicted and true values using mean square error, the inputs are arrays of the same length
    
    return ((y_true-y_pred)**2).mean()

class NeuralNetwork:
    '''
    We are defining a neural network with:
        . 2 inputs
        . a hidden layer with 2 neurons
        . an outer layer with one neuron

    '''

    def __init__(self):
        
        #defining weights

        self.w1 = np.random.normal()
        self.w2 = np.random.normal()
        self.w3 = np.random.normal()
        self.w4 = np.random.normal()
        self.w5 = np.random.normal()
        self.w6 = np.random.normal()

        #defining biases

        self.b1 = np.random.normal()
        self.b2 = np.random.normal()
        self.b3 = np.random.normal()

    def feedforward(self,x):
        '''
        The general formula for when we feed forward is
            sigmoid(weight*input+bias)
        '''

        #x is an input array with 2 elements

        h1 = sigmoid(self.w1*x[0] + self.w2*x[1]+self.b1)
        h2 = sigmoid(self.w3*x[0] + self.w4*x[1]+self.b2)
        o1 = sigmoid(self.w5*h1 + self.w6*h2+self.b3)

        return o1
    def train(self,data,all_y_trues):
        '''
        the data here is a nx2 array, where n is the number of samples in the dataset

        all_y_trues is another array with n elements, and those elements correspond to those in data.
        '''

        learn_rate = .1
        epochs = 1000 #it is the number of times we go through the dataset
        losses = []
        for epoch in range(epochs):
            
            
            #zip() is used to go through two or more iterables ta the same time, pairs them up by position
            
            for x,y_true in zip(data,all_y_trues):
                sum_h1 = self.w1 * x[0]+ self.w2*x[1] + self.b1
                h1 = sigmoid(sum_h1)

                sum_h2 = self.w3 * x[0]+ self.w4*x[1] + self.b2
                h2 = sigmoid(sum_h2)

                sum_o1 = self.w5 * h1+ self.w6*h2 + self.b3
                o1 = sigmoid(sum_o1)

                y_pred = o1


                #we are finding the partial derivatives
                #naming: d_L_d_w1 means "partial L/partial w1"

                d_L_d_ypred = -2*(y_true-y_pred)

                #neuron o1
                d_ypred_d_w5 = h1 * deriv_sigmoid(sum_o1)
                d_ypred_d_w6 = h2 * deriv_sigmoid(sum_o1)
                d_ypred_d_b3 = deriv_sigmoid(sum_o1)

                d_ypred_d_h1 = self.w5 * deriv_sigmoid(sum_o1)
                d_ypred_d_h2 = self.w6 * deriv_sigmoid(sum_o1)

                #neuron h1
                d_h1_d_w1 = x[0]*deriv_sigmoid(sum_h1)
                d_h1_d_w2 = x[1]*deriv_sigmoid(sum_h1)
                d_h1_d_b1 = deriv_sigmoid(sum_h1)

                #neuron h2
                d_h2_d_w3 = x[0]*deriv_sigmoid(sum_h2)
                d_h2_d_w4 = x[1]*deriv_sigmoid(sum_h2)
                d_h2_d_b2 = deriv_sigmoid(sum_h2)

                #update weights and biases (backpropagation)
                
                #neuron h1

                self.w1 -= learn_rate*d_L_d_ypred*d_ypred_d_h1*d_h1_d_w1
                self.w2 -= learn_rate*d_L_d_ypred*d_ypred_d_h1*d_h1_d_w2
                self.b1 -= learn_rate*d_L_d_ypred*d_ypred_d_h1*d_h1_d_b1

                #neuron h2

                self.w3 -= learn_rate*d_L_d_ypred*d_ypred_d_h2*d_h2_d_w3
                self.w4 -= learn_rate*d_L_d_ypred*d_ypred_d_h2*d_h2_d_w4
                self.b2 -= learn_rate*d_L_d_ypred*d_ypred_d_h2*d_h2_d_b2

                #neuron o1

                self.w5 -= learn_rate*d_L_d_ypred*d_ypred_d_w5
                self.w6 -= learn_rate*d_L_d_ypred*d_ypred_d_w6
                self.b3 -= learn_rate*d_L_d_ypred*d_ypred_d_b3

            #calulating total loss at the end of each epoch
                
            y_preds = np.apply_along_axis(self.feedforward,1,data)
            loss = mse_loss(all_y_trues,y_preds)
            losses.append(loss)

            if epoch % 10 == 0:
                print("Epoch %d loss: %.3f" % (epoch, loss))
        
        return losses
               

#define dataset

data = np.array([[-2,-1], #Alice
                 [25,6],  #Bob
                 [17,4],  #Charlie
                 [-15,-6] #Diana
                 ])

all_y_trues = np.array([
    1, #Alice
    0, #Bob
    0, #Charlie
    1  #Diana
])

network = NeuralNetwork()
losses = network.train(data,all_y_trues)

plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Loss vs Epoch")
plt.show()


