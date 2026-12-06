import cupy as np


class Optimizer_SGD:
    def __init__(self, learning_rate=0.00001):
        self.learning_rate = learning_rate

    def update_params(self, layer):
        layer.weights -= self.learning_rate * layer.dweights
        # layer.biases  -= self.learning_rate * layer.dbiases

_adam = np.ElementwiseKernel(
    'G g, float32 lr, float32 b1, float32 b2, float32 eps, float32 c1, float32 c2',
    'W w, float32 m, float32 v',
    '''
    float gf = (float)g;
    float mn = b1 * m + (1.0f - b1) * gf;
    float vn = b2 * v + (1.0f - b2) * gf * gf;
    m = mn;
    v = vn;
    w = (W)((float)w - lr * (mn / c1) / (sqrtf(vn / c2) + eps));
    ''',
    'adam_update')


# Primary optimizer
class OptimizerAdam:
    def __init__(self, learning_rate=0.0003, beta1=0.9, beta2=0.98,
                 epsilon=1e-8, warmup_steps=200):
        self.peak_lr      = learning_rate
        self.learning_rate = learning_rate
        self.beta1        = beta1
        self.beta2        = beta2
        self.epsilon      = epsilon
        self.warmup_steps = warmup_steps
        self.t            = 0

    def pre_update(self):
        self.t += 1
        # Linear warmup then constant LR
        if self.t < self.warmup_steps:
            self.learning_rate = self.peak_lr * (self.t / self.warmup_steps)
        else:
            self.learning_rate = self.peak_lr

        self.c1 = 1 - self.beta1 ** self.t
        self.c2 = 1 - self.beta2 ** self.t

    def _step(self, w, g, m, v):
        _adam(g, self.learning_rate, self.beta1, self.beta2, self.epsilon,
              self.c1, self.c2, w, m, v)    

    def update_params(self, layer):

        # ---- Dense layers ----
        if hasattr(layer, 'weights'):
            if not hasattr(layer, 'm_w'):
                layer.m_w = np.zeros_like(layer.weights, dtype=np.float32)
                layer.v_w = np.zeros_like(layer.weights, dtype=np.float32)

            # Optional gradient clipping (uncomment if gradients explode)
            # np.clip(layer.dweights, -1.0, 1.0, out=layer.dweights)
            # np.clip(layer.dbiases,  -1.0, 1.0, out=layer.dbiases)

            self._step(layer.weights, layer.dweights, layer.m_w, layer.v_w)

        # ---- LayerNorm ----
        if hasattr(layer, 'gamma'):
            if not hasattr(layer, 'm_g'):
                layer.m_g    = np.zeros_like(layer.gamma, dtype=np.float32)
                layer.v_g    = np.zeros_like(layer.gamma, dtype=np.float32)
                layer.m_beta = np.zeros_like(layer.beta, dtype=np.float32)
                layer.v_beta = np.zeros_like(layer.beta, dtype=np.float32)

            self._step(layer.gamma, layer.dgamma, layer.m_g,    layer.v_g)
            self._step(layer.beta,  layer.dbeta,  layer.m_beta, layer.v_beta)

    def update_params_embeddings(self, model):
        if not hasattr(model, 'embedding_momentums'):
            model.embedding_momentums = np.zeros(model.embeddings.shape, dtype=np.float32)
            model.embedding_cache     = np.zeros(model.embeddings.shape, dtype=np.float32)

        self._step(model.embeddings, model.dembeddings,
                   model.embedding_momentums, model.embedding_cache)