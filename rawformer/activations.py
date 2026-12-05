import cupy as np


class Activation_ReLU:
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.maximum(0, inputs)

    def backward(self, dvalues):
        # self.dinputs = dvalues.copy()
        # self.dinputs[self.inputs <= 0] = 0
        self.dinputs = dvalues * (self.inputs > 0)

class Activation_Leaky_ReLU:
    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.maximum(0.2 * inputs, inputs)

    def backward(self, dvalues):
        # self.dinputs = dvalues.copy()
        # self.dinputs[self.inputs <= 0] *= 0.2   # scale gradient, not replace
        self.dinputs = dvalues * (self.inputs > 0)


class Activation_Softmax:
    def forward(self, inputs):
        # Solving re-materialisation of matrices over GPU to avoid memory spill
        inputs -= np.max(inputs, axis=-1, keepdims=True)      # in place: no new logits-sized buffers
        np.exp(inputs, out=inputs)
        inputs /= (np.sum(inputs, axis=-1, keepdims=True) + 1e-10)
        self.output = inputs

        # Previous implementation (commented out) was not numerically stable and created new buffers, which could lead to GPU memory issues. The current implementation modifies the inputs in place to save memory and improve numerical stability.
        # Numerically stable softmax
        # exp_values   = np.exp(inputs - np.max(inputs, axis=-1, keepdims=True))
        # probabilities = exp_values / (np.sum(exp_values, axis=-1, keepdims=True) + 1e-10)
        # self.output  = probabilities

    def backward(self, dvalues):
        s = self.output
        dot = np.sum(dvalues * s, axis=-1, keepdims=True)
        self.dinputs = s * (dvalues - dot)