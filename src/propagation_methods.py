import tensorflow as tf
import numpy as np

class ForwardMethod(tf.keras.Model):
    """Forward propagation method. Also known as Forward Deep BSDE method. Child class of tf.keras.Model.

    Args:
        config (dict): dictionary containing configuration parameters for the model.
        bsde (Equation): object of type Equation.
        sub_net_obj (tf.keras.Model): neural network model class of type tf.keras.Model.

    Attributes:
        y0 (tf.Variable): initial value of the BSDE (variable of interest).
        z0 (tf.Variable): initial Z value in the BSDE.
        sub_nets (list): list of sub-networks to approximate Z at each time t.
        bsde (Equation): object of type Equation.
        dims (int): dimension of X process.
    """
    def __init__(self, config, bsde, sub_net_obj):
        super(ForwardMethod, self).__init__()
        self.bsde = bsde
        # Unpack params
        y0_range = config['net_config']['y0_range']
        n_units = config['net_config']['n_units']
        self.dims = config['eqn_config']['dims']
        # Create Y0 and Z0
        self.y0 = tf.Variable(np.random.uniform(low = y0_range[0], high = y0_range[1], 
                                                size=[1]), dtype = tf.float32)
        self.z0 = tf.Variable(np.random.uniform(low=-.1, high=.1, 
                                                size=[1, self.dims]), dtype = tf.float32)
        # Build sub-networks
        self.sub_nets = [sub_net_obj(n_units) for _ in range(len(self.bsde.time) - 1)]

    def call(self, inputs, isTraining):
        """ Performs forward pass for the model. Integrates the BSDE equation.

        Args:
            inputs (tuple): tuple containing the Wiener process dW and the dynamics X (in that order).
            isTraining (bool): boolean to indicate training for batch_norm layers.

        Returns:
            tf.Tensor: tensor containing the terminal value of Y (BSDE).
        """
        # Unpack inputs (dW, X)
        dw, x = inputs
        dw = tf.cast(dw, dtype = tf.float32)
        x = tf.cast(x, dtype = tf.float32)
  
        # Initialize Y and Z
        ones = tf.ones(shape = tf.stack([tf.shape(dw)[0], 1]), dtype = np.float32)
        y = ones * self.y0
        z = tf.matmul(ones, self.z0)
        
        # Forward loop
        for i in range(0, len(self.bsde.time)-1):
          if i != 0:
            delta_t = self.bsde.time[i] - self.bsde.time[i-1]
          else:
            delta_t = self.bsde.time[i]
          y = y - delta_t * self.bsde.f_func(self.bsde.time[i], x[:, :, i], y, z) + \
              tf.reduce_sum(z * dw[:, :, i], 1, keepdims=True)
          z = self.sub_nets[i](x[:, :, i+1], isTraining) / self.dims
        
        # Terminal time
        delta_t = self.bsde.time[-1] - self.bsde.time[-2]
        y = y - delta_t * self.bsde.f_func(self.bsde.time[i], x[:, :, -2], y, z) + \
            tf.reduce_sum(z * dw[:, :, -1], 1, keepdims=True)

        return y