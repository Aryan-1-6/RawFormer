import cupy as np
from config import DTYPE
from time import perf_counter

def gpu_time():
    np.cuda.Stream.null.synchronize()
    return perf_counter()

def one_hot(Y, num_classes):
    one_hot_Y = np.zeros((Y.size, num_classes))
    one_hot_Y[np.arange(Y.size), Y] = 1
    return one_hot_Y


class Layer_Dense:
    def __init__(self, n_inputs, n_neurons, seedval=0):
        np.random.seed(seedval)
        self.weights = (
            np.random.randn(n_inputs, n_neurons).astype(DTYPE, copy=False)
            * np.sqrt(1.0 / n_inputs)
        ).astype(DTYPE, copy=False)
        # self.biases = np.zeros((1, n_neurons), dtype=DTYPE)

    def forward(self, inputs):
        self.inputs = inputs
        self.output = np.dot(inputs, self.weights) #+ self.biases

    def backward(self, dvalues):
        original_shape = self.inputs.shape
        inputs_2d  = self.inputs.reshape(-1, original_shape[-1])
        dvalues_2d = dvalues.reshape(-1, dvalues.shape[-1])

        self.dweights = inputs_2d.T @ dvalues_2d
        # self.dbiases  = np.sum(dvalues_2d, axis=0, keepdims=True)

        dinputs_2d  = dvalues_2d @ self.weights.T
        self.dinputs = dinputs_2d.reshape(original_shape[:-1] + (self.weights.shape[0],))

class LayerNorm:
    def __init__(self, emb_dim):
        self.gamma = np.ones((1, 1, emb_dim),  dtype=np.float32)
        self.beta  = np.zeros((1, 1, emb_dim), dtype=np.float32)
        self.eps   = 1e-6

    def forward(self, x):
        self.x    = x
        xc = x - np.mean(x, axis=-1, keepdims=True)
        self.inv_std = 1.0 / np.sqrt(np.mean(xc * xc, axis=-1, keepdims=True) + self.eps)
        self.x_hat = xc * self.inv_std
        self.output = self.gamma * self.x_hat + self.beta
        return self.output

    def backward(self, dvalues):
        B, T, D = dvalues.shape
        N = D

        self.dgamma = np.sum(dvalues * self.x_hat, axis=(0, 1), keepdims=True)
        self.dbeta  = np.sum(dvalues,               axis=(0, 1), keepdims=True)

        dx_hat          = dvalues * self.gamma
        # inv_std         = 1.0 / np.sqrt(self.var + self.eps)
        sum_dxhat       = np.sum(dx_hat,            axis=-1, keepdims=True)
        sum_dxhat_xhat  = np.sum(dx_hat * self.x_hat, axis=-1, keepdims=True)

        self.dinputs = (1.0 / N) * self.inv_std * (
            N * dx_hat - sum_dxhat - self.x_hat * sum_dxhat_xhat
        )

        # Ensure dinputs is float32 to avoid dtype escalation issues in subsequent layers
        if self.dinputs.dtype != np.float32:
            self.dinputs = self.dinputs.astype(np.float32, copy=False)
        return self.dinputs