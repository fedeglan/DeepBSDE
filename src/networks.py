import tensorflow as tf

class FeedForwardNet(tf.keras.Model):
    """FeedForward Artificial Neural Network. Child class of tf.keras.Model.
    The network structure is composed by an initial batch norm layer, 
    followed by a series of hidden layers composed by batch_norm -> dense -> relu,
    and finally another dense layer and batch norm layer.

    Args:
        n_units (list): list containing the number of units for each layer of the network.
    
    Attributes:
        batch_norm_layers (list): batch normalization layers list. Layers are of type tf.keras.layers.BatchNormalization.
        dense_layers (list): dense layers list. Layers are of type tf.keras.layers.Dense.
    """
    def __init__(self, n_units, d_type):
        # Configurate
        super(FeedForwardNet, self).__init__()
        n_units = n_units
        # Build layers
        self._build(n_units, d_type)

    def _build(self, n_units, d_type):
        # Batch Norm layers
        tf.random.set_seed(1)
        self.batch_norm_layers = [tf.keras.layers.BatchNormalization(
                                      momentum=0.99,
                                      epsilon=1e-6,
                                      beta_initializer = tf.random_normal_initializer(0.0, stddev=0.1),
                                      gamma_initializer = tf.random_uniform_initializer(0.1, 0.5),
                                      dtype = d_type)
                                 for _ in range(len(n_units))]
        # Dense layers
        self.dense_layers = [tf.keras.layers.Dense(n_units[i], 
                                                    kernel_initializer = tf.keras.initializers.VarianceScaling(),
                                                    use_bias = False,
                                                    activation = None,
                                                    dtype = d_type)
                            for i in range(1, len(n_units))]

    def call(self, x, isTraining):
        """
        Performs forward pass for network. Converts x into y_hat = NN(x)

        Args:
            x (np.array): numpy array containing data.
            isTraining (bool): boolean to indicate training for batch_norm layers.
        
        Returns:
            tf.Tensor: tensor containing transformed data. y_hat = NN(x).
        """
        x = self.batch_norm_layers[0](x, isTraining)
        for i in range(len(self.dense_layers) - 1):
            x = self.dense_layers[i](x)
            x = self.batch_norm_layers[i+1](x, isTraining)
            x = tf.nn.relu(x)
        x = self.dense_layers[-1](x)
        x = self.batch_norm_layers[-1](x, isTraining)
        return x