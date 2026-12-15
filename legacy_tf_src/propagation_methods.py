import tensorflow as tf
import numpy as np
import copy

#import sys, os
#root_folder = os.path.dirname(__file__)
#sys.path.append(root_folder)
#from utils import compute_derivative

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
        self.d_type = config['eqn_config']['dtype']
        # Create Y0 and Z0
        self.y0 = tf.Variable(np.random.uniform(low = y0_range[0], high = y0_range[1], 
                                                size=[1]), dtype = self.d_type)
        self.z0 = tf.Variable(np.random.uniform(low=-.1, high=.1, 
                                                size=[1, self.dims]), dtype = self.d_type)
        # Build sub-networks
        self.sub_nets = [sub_net_obj(n_units, self.d_type) for _ in range(self.bsde.n_time_steps-1)]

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
        dw = tf.cast(dw, dtype = self.d_type)
        x = tf.cast(x, dtype = self.d_type)
  
        # Initialize Y and Z
        ones = tf.ones(shape = tf.stack([tf.shape(dw)[0], 1]), dtype = self.d_type)
        y = ones * self.y0
        z = tf.matmul(ones, self.z0)
        
        # Forward loop
        for i in range(0, self.bsde.n_time_steps - 1):
          delta_t = self.bsde.time[i+1] - self.bsde.time[i]
          y = y - delta_t * self.bsde.f_func(self.bsde.time[i], x[:, :, i], y, z) + \
              tf.reduce_sum(z * dw[:, :, i], 1, keepdims=True)
          z = self.sub_nets[i](x[:, :, i+1], isTraining) / self.dims
        
        # Terminal time
        delta_t = self.bsde.time[-1] - self.bsde.time[-2]
        y = y - delta_t * self.bsde.f_func(self.bsde.time[i], x[:, :, -1], y, z) + \
            tf.reduce_sum(z * dw[:, :, -1], 1, keepdims=True)

        return y

class BackwardMethod(tf.keras.Model):
    """Backward propagation method. Also known as Backward Deep BSDE method. Child class of tf.keras.Model.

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
        super(BackwardMethod, self).__init__()
        self.bsde = bsde
        # Unpack params
        n_units = config['net_config']['n_units']
        self.dims = config['eqn_config']['dims']
        self.d_type = config['eqn_config']['dtype']
        batch_size = config['net_config']['batch_size']
        # Build sub-networks
        self.sub_nets = [sub_net_obj(n_units, self.d_type) for _ in range(self.bsde.n_time_steps)]
        # Y placeholder for computing df_dy
        self.y_placeholder = tf.Variable(np.zeros(shape = (batch_size, 1), 
                                         dtype = self.d_type), trainable = False)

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
        dw = tf.cast(dw, dtype = self.d_type)
        x = tf.cast(x, dtype = self.d_type)
  
        # Starts from the terminal condition Y = g(T, X_T)
        y = tf.reshape(self.bsde.g_func(self.bsde.time[-1], x[:,:,-1]), [-1,1])
        
        # Backward loop
        for i in reversed(range(self.bsde.n_time_steps)):
          delta_t = self.bsde.time[i+1] - self.bsde.time[i]
          
          # Z approximation
          z = self.sub_nets[i](x[:, :, i], isTraining) / self.dims
          #z = tf.where(z / (x[:,:,i] * self.bsde.sigma) > 1.0, 1.0 * (x[:,:,i] * self.bsde.sigma), z)
          #z = tf.where(z / (x[:,:,i] * self.bsde.sigma) < -1.0, -1.0 * (x[:,:,i] * self.bsde.sigma), z)
          #z = (z * x[:,:,i] * self.bsde.sigma) / self.dims

          # Compute f(t,x,y,z)
          f_value = self.bsde.f_func(self.bsde.time[i], x[:, :, i], y, z)
        
          # Compute df_dy
          self.y_placeholder.assign(y)
          with tf.GradientTape() as tape:
            tape.watch(self.y_placeholder)
            f_val = self.bsde.f_func(self.bsde.time[i], x[:, :, i], self.y_placeholder, z)
            df_dy = tape.gradient(f_val, self.y_placeholder)

          # Propagate backward
          y = y + (delta_t * f_value - tf.reduce_sum(z * dw[:, :, i], axis=1, keepdims=True)) / (1.0 - df_dy * delta_t)

        # Save y0, z0
        self.y0 = tf.reduce_mean(y)
        self.z0 = tf.reduce_mean(z * self.dims, axis=0)
        return y

class LSQBackwardMethod(tf.keras.Model):
    """Least squares Backward propagation method. Also known as LSQ Backward Deep BSDE method. Child class of tf.keras.Model.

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
        super(LSQBackwardMethod, self).__init__()
        self.bsde = bsde
        # Unpack params
        n_units = config['net_config']['n_units']
        self.dims = config['eqn_config']['dims']
        self.d_type = config['eqn_config']['dtype']
        batch_size = config['net_config']['batch_size']
        # Build sub-networks
        self.sub_nets = [sub_net_obj(n_units, self.d_type) for _ in range(self.bsde.n_time_steps)]
        # Y placeholder for computing df_dy
        self.y_placeholder = tf.Variable(np.zeros(shape = (batch_size, 1), 
                                         dtype = self.d_type), trainable = False)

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
        dw = tf.cast(dw, dtype = self.d_type)
        x = tf.cast(x, dtype = self.d_type)
  
        # Starts from the terminal condition Y = g(T, X_T)
        y = tf.reshape(self.bsde.g_func(self.bsde.time[-1], x[:,:,-1]), [-1,1])
        
        # Backward loop
        for i in range(self.bsde.n_time_steps-1, -1, -1):
          delta_t = self.bsde.time[i+1] - self.bsde.time[i]
          
          # Z approximation
          z = self.sub_nets[i](x[:, :, i], isTraining)
          z = tf.where(z / (x[:,:,i] * self.bsde.sigma) > 1.0, 1.0 * (x[:,:,i] * self.bsde.sigma), z)
          z = tf.where(z / (x[:,:,i] * self.bsde.sigma) < -1.0, -1.0 * (x[:,:,i] * self.bsde.sigma), z)
          z = z / self.dims

          # Compute f(t,x,y,z)
          f_value = self.bsde.f_func(self.bsde.time[i], x[:, :, i], y, z)
        
          # Compute df_dy
          self.y_placeholder.assign(y)
          with tf.GradientTape() as tape:
            tape.watch(self.y_placeholder)
            f_val = self.bsde.f_func(self.bsde.time[i], x[:, :, i], self.y_placeholder, z)
            df_dy = tape.gradient(f_val, self.y_placeholder)

          # Propagate backward
          y = y + (delta_t * f_value - tf.reduce_sum(z * dw[:, :, i], 1, keepdims=True)) / (1. - df_dy * delta_t)
          
          # Early exercise
          if i != 0:
            g_t_x = tf.reshape(self.bsde.g_func(self.bsde.time[i], x[:, :, i]), [-1,1])
            #Ey = self._poly_reg(x[:,:,i], y, g_t_x)
            #flag = self._hvside(g_t_x - Ey)
            flag = self._hvside(g_t_x - y)
            y = (1-flag) * y + flag * g_t_x

        # Save y0, z0
        self.y0 = tf.reduce_mean(y)
        self.z0 = tf.reduce_mean(z * self.dims, axis=0)
        return y
    
    def _poly_reg(self, x, y, g_t_x):
        g_hvside = self._hvside(g_t_x)
        flag = g_hvside * tf.ones(shape=[1,self.bsde.dims], 
                                  dtype= self.d_type)
        X, Y = x * flag , y * g_hvside
        X_poly = [X[:,i] for i in range(self.bsde.dims)]
        X_poly.extend([X[:,i]**2 for i in range(self.bsde.dims)])
        X_poly.insert(0, tf.reshape(g_hvside, [-1,]))
        X_poly = tf.stack(X_poly, axis=1)
        coefs = tf.linalg.solve(tf.matmul(tf.transpose(X_poly), X_poly),
                                tf.matmul(tf.transpose(X_poly), Y))
        preds = tf.matmul(X_poly, coefs)
        return preds
    
    def _hvside(self, x):
        return tf.maximum(tf.zeros(shape = tf.shape(x),
                                   dtype = self.d_type), 
                          tf.sign(x))


class RForwardMethod(tf.keras.Model):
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
        super(RForwardMethod, self).__init__()
        self.bsde = bsde
        # Unpack params
        y0_range = config['net_config']['y0_range']
        n_units = config['net_config']['n_units']
        self.dims = config['eqn_config']['dims']
        self.d_type = config['eqn_config']['dtype']
        # Create Y0 and Z0
        self.y0 = tf.Variable(np.random.uniform(low = y0_range[0], high = y0_range[1], 
                                                size=[1]), dtype = self.d_type)
        self.z0 = tf.Variable(np.random.uniform(low=-.1, high=.1, 
                                                size=[1, self.dims]), dtype = self.d_type)
        # Build sub-networks
        self.sub_nets = [sub_net_obj(n_units, self.d_type) for _ in range(self.bsde.n_time_steps-1)]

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
        dw = tf.cast(dw, dtype = self.d_type)
        x = tf.cast(x, dtype = self.d_type)
  
        # Initialize Y and Z
        ones = tf.ones(shape = tf.stack([tf.shape(dw)[0], 1]), dtype = self.d_type)
        y = ones * self.y0
        z = tf.matmul(ones, self.z0)
        
        # Forward loop
        for i in range(0, self.bsde.n_time_steps-1):
          delta_t = self.bsde.time[i+1] - self.bsde.time[i]
          y = y - delta_t * self.bsde.f_func(self.bsde.time[i], x[:, :, i], y, z) + \
              tf.reduce_sum(z * dw[:, :, i], 1, keepdims=True) - delta_t * self.bsde.q_func(self.bsde.time[i], x[:, :, i], y)
          #y += -delta_t * self.bsde.q_func(self.bsde.time[i], x[:, :, i+1], y)
          #g_t_x = self.bsde.g_func(self.bsde.time[i+1], x[:, :, i+1])
          #flag = self._hvside(g_t_x - y)
          #y = (1-flag) * y + flag * g_t_x

          z = self.sub_nets[i](x[:, :, i+1], isTraining)
        
        # Terminal time
        delta_t = self.bsde.time[-1] - self.bsde.time[-2]
        y = y - delta_t * self.bsde.f_func(self.bsde.time[-1], x[:, :, -2], y, z) + \
              tf.reduce_sum(z * dw[:, :, -1], 1, keepdims=True) - delta_t * self.bsde.q_func(self.bsde.time[i], x[:, :, -2], y)
        #y += -delta_t * self.bsde.q_func(self.bsde.time[i], x[:, :, -1], y)
        return y

    def _hvside(self, x):
        return tf.maximum(tf.zeros(shape = tf.shape(x),
                                   dtype = self.d_type), 
                          tf.sign(x))

class RBackwardMethod(tf.keras.Model):
    """Least squares Backward propagation method. Also known as LSQ Backward Deep BSDE method. Child class of tf.keras.Model.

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
        super(RBackwardMethod, self).__init__()
        self.bsde = bsde
        # Unpack params
        n_units = config['net_config']['n_units']
        self.dims = config['eqn_config']['dims']
        self.d_type = config['eqn_config']['dtype']
        batch_size = config['net_config']['batch_size']
        # Build sub-networks
        self.sub_nets = [sub_net_obj(n_units, self.d_type) for _ in range(self.bsde.n_time_steps)]
        # Y placeholder for computing df_dy
        self.y_placeholder = tf.Variable(np.zeros(shape = (batch_size, 1), 
                                         dtype = self.d_type), trainable = False)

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
        dw = tf.cast(dw, dtype = self.d_type)
        x = tf.cast(x, dtype = self.d_type)
  
        # Starts from the terminal condition Y = g(T, X_T)
        y = tf.reshape(self.bsde.g_func(self.bsde.time[-1], x[:,:,-1]), [-1,1])
        
        # Backward loop
        for i in range(self.bsde.n_time_steps-1, -1, -1):
          delta_t = self.bsde.time[i+1] - self.bsde.time[i]
          
          # Z approximation
          z = self.sub_nets[i](x[:, :, i], isTraining) / self.dims

          # Compute f(t,x,y,z)
          f_value = self.bsde.f_func(self.bsde.time[i], x[:, :, i], y, z)
        
          # Propagate backward
          y = y + delta_t * f_value - tf.reduce_sum(z * dw[:, :, i], 1, keepdims=True) + delta_t * self.bsde.q_func(self.bsde.time[i], x[:, :, i], y)
          # Early exercise
          #if i != 0:
          #  g_t_x = tf.reshape(self.bsde.g_func(self.bsde.time[i], x[:, :, i]), [-1,1])
            #Ey = self._poly_reg(x[:,:,i], y, g_t_x)
          #  flag = self._hvside(g_t_x - y)
          #  flag = self._hvside(g_t_x - y)
          #  y = (1-flag) * y + flag * g_t_x

        # Save y0, z0
        self.y0 = tf.reduce_mean(y)
        self.z0 = tf.reduce_mean(z * self.dims, axis=0)
        return y
    
    def _hvside(self, x):
        return tf.maximum(tf.zeros(shape = tf.shape(x),
                                   dtype = self.d_type), 
                          tf.sign(x))