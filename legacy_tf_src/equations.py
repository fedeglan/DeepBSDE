import numpy as np
import tensorflow as tf

class Equation(object):
    """BSDE equation base class.
    Args:
      config (dict): dictionary containing configuration parameters for the BSDE.

    Attributes:
      dims (int): dimension of X process.
      time (array, list): time array where the equation is defined.
      n_time_steps (int): number of time steps, equal to the length of time array.
    """

    def __init__(self, config):
        self.dims = config['dims'] 
        self.time = config['time']
        self.d_type = config['dtype']
        self.n_time_steps = len(self.time) - 1

    def sample(self, n_samples):
        """Generates a sample of X forward SDE and dW Wiener process.
        
        Args:
          n_samples (int): number of samples to generate.

        Returns:
          tuple: containing the Wiener process dW and the dynamics X (in that order).
        """
        return self._sample(n_samples)

    def f_func(self, t, x, y, z):
        """Generator function of the PDE.
        
        Args:
          t (float): current timestep.
          x (float, array): a sample of X dynamic.
          y (float, array): a sample of Y.
          z (float, array): a sample of Z.
        
        Returns:
          float, array: generator function transformation.
        """
        return self._f_func(t, x, y, z)

    def g_func(self, t, x):
        """Terminal condition of the PDE.
        
        Args:
          t (float): current timestep.
          x (float, array): a sample of X dynamic.

        Returns:
          float, array: terminal function transformation.
        """
        return self._g_func(t, x)

    def q_func(self, t, x, y):
      return self._q_func(t, x, y)

class BlackScholes(Equation):
  """Black-Scholes-Merton differential equation.
     f(t, x, y, z) = -rY
     g(t, x) = (X - K)+ | (K - X)+ 

  Args:
      config (dict): dictionary containing configuration parameters for the BSDE.

  Attributes:
    x0 (int, list): initial value for the underlying asset/s.
    corr_matrix (array): correlation matrix between the underlying assets. For a single asset, this field is not relevant.
    mu (float, array): drift of the underlying asset/s.
    sigma (float, array): volatility of the underlying asset/s.
    risk_free_rate (float): risk-free rate of the market.
    strike_price (float): strike price of the option.
    option_type (str): takes 'put' or 'call'.
  """
  
  def __init__(self, config):
        super(BlackScholes, self).__init__(config)
        self.x0 = config['x0']
        self.corr_matrix = config['corr_matrix']
        self.mu = config['mu']
        self.sigma = config['sigma']
        self.risk_free_rate = config['risk_free_rate']
        self.strike_price = config['strike_price']
        self.option_type = config['option_type']

  def _sample(self, n_samples):
      dw = np.zeros([n_samples, self.dims, self.n_time_steps])
      x = np.zeros((n_samples, self.dims, self.n_time_steps + 1))
      x[:,:,0] = self.x0
      for i in range(self.n_time_steps):
        delta_t = self.time[i+1] - self.time[i]
        # Wiener Process
        if self.dims == 1:
          dw[:,:,i] = np.sqrt(delta_t) * np.random.standard_normal((n_samples, self.dims))
        else:
          dw[:,:,i] = np.sqrt(delta_t) * np.random.multivariate_normal(np.zeros(self.dims), 
                                                                         self.corr_matrix, 
                                                                         n_samples)
        # X process
        x[:,:,i+1] = x[:,:,i] * np.exp((self.mu - 0.5 * self.sigma**2) *\
                     delta_t + self.sigma * dw[:,:,i])
      return dw, x
  
  def _f_func(self, t, x, y, z):
    return -self.risk_free_rate * y

  def _g_func(self, t, x):
    x = tf.cast(x, dtype = self.d_type)
    if self.option_type == 'call':
      return tf.reduce_mean(tf.maximum(x - self.strike_price, 0), axis=1)
    elif self.option_type == 'put':
      return tf.maximum(self.strike_price - tf.reduce_mean(x, axis=1), 0)
    else:
      raise Exception("Please provide an existing option_type (call or put).")
  
  def _q_func(self, t, x, y):
    return tf.where(y <= self._g_func(t, x), self.risk_free_rate * self.strike_price, 0)
    #return tf.where(y <= self._g_func(t, x), self._g_func(t, x) - y, 0)