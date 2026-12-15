import tensorflow as tf
import numpy as np
from tqdm.notebook import tqdm
import time

import sys, os
root_folder = os.path.dirname(__file__)
sys.path.append(root_folder)
from propagation_methods import ForwardMethod, BackwardMethod, LSQBackwardMethod, RForwardMethod, RBackwardMethod

class BSDESolver:
    """Solver for BSDEs base class.

    Args:
        config (dict): dictionary containing configuration parameters for the model.
        bsde (Equation): class of type Equation.
        sub_net_obj (tf.keras.Model): neural network model class for sub-networks of type tf.keras.Model.
    
    Attributes:
        bsde (Equation): object of type Equation.
        epochs (int): number of training steps.
        batch_size (int): batch size for generating X and dW samples.
        training_history (dict): dictionary containing the values of Y0 and the loss function for each training epoch.
        model (tf.keras.Model): propagation model class. For example: ForwardMethod.
    """
    def __init__(self, config, bsde_obj, sub_net_obj):
        self.bsde = bsde_obj(config['eqn_config'])
        self.epochs = config['net_config']['epochs']
        self.batch_size = config['net_config']['batch_size']
        lr_schedule = config['net_config']['lr_schedule']
        self._config(config, sub_net_obj)
        self.optimizer = tf.keras.optimizers.Adam(learning_rate = lr_schedule)

    def solve(self):
        """Trains the propagation model and solves the BSDE.
        """
        # Train NN and solve BSDE
        start_time = time.time()
        self.training_history = {'y0':[], 'z0':[], 'loss':[]}
        for e in tqdm(range(self.epochs)):
            inputs = self.bsde.sample(self.batch_size)
            self.train_step(inputs)
            self.training_history['loss'].append(self.loss_fn(inputs, isTraining = False).numpy())
            self.training_history['y0'].append(self.get_y0())
            self.training_history['z0'].append(self.get_z0())
        
        # Return solution & runtime
        y0_sol, z0_sol = self.get_solution()
        run_time = time.time() - start_time
        return {'y0':y0_sol, 'z0':z0_sol, 'runtime':run_time}

    def loss_fn(self, inputs, isTraining):
        """Computes the loss function of the Deep Neural Network.

        Args:
            inputs (tuple): tuple containing the Wiener process dW and the dynamics X (in that order).
            isTraining (bool): boolean to indicate training for batch_norm layers.

        Returns:
            float: loss function.
        """
        return self._loss_fn(inputs, isTraining)

    @tf.function
    def train_step(self, train_data):
        """Performs the training step.

        Args:
            train_data (tuple): tuple containing the Wiener process dW and the dynamics X (in that order).
        """
        # NN train step
        with tf.GradientTape(persistent=True) as tape:
            loss = self.loss_fn(train_data, isTraining = True)
        grad = tape.gradient(loss, self.model.trainable_variables)
        del tape
        self.optimizer.apply_gradients(zip(grad, self.model.trainable_variables))

    def get_y0(self):
        """Outputs Y0
        """
        try:
            return self.model.y0.numpy()[0]
        except:
            return self.model.y0.numpy()
    
    def get_z0(self):
        """Outputs Z0
        """
        return self.model.z0.numpy()

    def get_solution(self):
        """Outputs Y0 & Z0 optimum
        """
        return self._get_solution()

class ForwardSolver(BSDESolver):
    """Solves a BSDE with the Forward Method. Child class of BSDESolver.

    Args:
        config (dict): dictionary containing configuration parameters for the model.
        bsde (Equation): class of type Equation.
        sub_net_obj (tf.keras.Model): neural network model class for sub-networks of type tf.keras.Model.
    
    Attributes:
        bsde (Equation): object of type Equation.
        epochs (int): number of training steps.
        batch_size (int): batch size for generating X and dW samples.
        training_history (dict): dictionary containing the values of Y0 and the loss function for each training epoch.
        model (tf.keras.Model): propagation model class, in this case the ForwardMethod is selected.
    """

    def _config(self, config, sub_net_obj):
        # Instantiates Forward Method.
        self.model = ForwardMethod(config, self.bsde, sub_net_obj)

    def _loss_fn(self, inputs, isTraining):
        # Compute loss as [Y_T - g(T, X_T)]^2
        dw, x = inputs
        y_terminal = self.model(inputs, isTraining)
        loss = tf.reduce_mean((y_terminal - self.bsde.g_func(self.bsde.time[-1], x[:, :, -1]))**2)
        return loss

    def _get_solution(self):
        return self.model.y0.numpy()[0], self.model.z0.numpy()

class BackwardSolver(BSDESolver):
    """Solves a BSDE with the Backward Method. Child class of BSDESolver.

    Args:
        config (dict): dictionary containing configuration parameters for the model.
        bsde (Equation): class of type Equation.
        sub_net_obj (tf.keras.Model): neural network model class for sub-networks of type tf.keras.Model.
    
    Attributes:
        bsde (Equation): object of type Equation.
        epochs (int): number of training steps.
        batch_size (int): batch size for generating X and dW samples.
        training_history (dict): dictionary containing the values of Y0 and the loss function for each training epoch.
        model (tf.keras.Model): propagation model class, in this case the ForwardMethod is selected.
    """

    def _config(self, config, sub_net_obj):
        # Instantiates Backward Method.
        self.model = BackwardMethod(config, self.bsde, sub_net_obj)

    def _loss_fn(self, inputs, isTraining):
        # Compute loss as Var(Y_0)
        y0 = self.model(inputs, isTraining)
        loss = tf.math.reduce_variance(y0)
        return loss
    
    def _get_solution(self):
        y0_sol = np.mean(self.training_history['y0'])
        z0_sol = np.mean(self.training_history['z0'], axis=0)
        return y0_sol, z0_sol


class LSQBackwardSolver(BSDESolver):
    """Solves a BSDE with the LSQ Backward Method. Child class of BSDESolver.

    Args:
        config (dict): dictionary containing configuration parameters for the model.
        bsde (Equation): class of type Equation.
        sub_net_obj (tf.keras.Model): neural network model class for sub-networks of type tf.keras.Model.
    
    Attributes:
        bsde (Equation): object of type Equation.
        epochs (int): number of training steps.
        batch_size (int): batch size for generating X and dW samples.
        training_history (dict): dictionary containing the values of Y0 and the loss function for each training epoch.
        model (tf.keras.Model): propagation model class, in this case the ForwardMethod is selected.
    """

    def _config(self, config, sub_net_obj):
        # Instantiates Backward Method.
        self.model = LSQBackwardMethod(config, self.bsde, sub_net_obj)

    def _loss_fn(self, inputs, isTraining):
        # Compute loss as Var(Y_0)
        y0 = self.model(inputs, isTraining)
        loss = tf.math.reduce_variance(y0)
        return loss
    
    def _get_solution(self):
        y0_sol = np.mean(self.training_history['y0'])
        z0_sol = np.mean(self.training_history['z0'], axis=0)
        return y0_sol, z0_sol

class RForwardSolver(BSDESolver):
    """Solves a BSDE with the Forward Method. Child class of BSDESolver.

    Args:
        config (dict): dictionary containing configuration parameters for the model.
        bsde (Equation): class of type Equation.
        sub_net_obj (tf.keras.Model): neural network model class for sub-networks of type tf.keras.Model.
    
    Attributes:
        bsde (Equation): object of type Equation.
        epochs (int): number of training steps.
        batch_size (int): batch size for generating X and dW samples.
        training_history (dict): dictionary containing the values of Y0 and the loss function for each training epoch.
        model (tf.keras.Model): propagation model class, in this case the ForwardMethod is selected.
    """

    def _config(self, config, sub_net_obj):
        # Instantiates Forward Method.
        self.model = RForwardMethod(config, self.bsde, sub_net_obj)

    def _loss_fn(self, inputs, isTraining):
        # Compute loss as [Y_T - g(T, X_T)]^2
        dw, x = inputs
        y_terminal = self.model(inputs, isTraining)
        loss = tf.reduce_mean((y_terminal - self.bsde.g_func(self.bsde.time[-1], x[:, :, -1]))**2)
        #loss += (2.0 / self.bsde.time[-1]) * self.model.reg_loss
        return loss

    def _get_solution(self):
        return self.model.y0.numpy()[0], self.model.z0.numpy()

class RBackwardSolver(BSDESolver):

    def _config(self, config, sub_net_obj):
        # Instantiates Backward Method.
        self.model = RBackwardMethod(config, self.bsde, sub_net_obj)

    def _loss_fn(self, inputs, isTraining):
        # Compute loss as Var(Y_0)
        y0 = self.model(inputs, isTraining)
        loss = tf.math.reduce_variance(y0)
        return loss
    
    def _get_solution(self):
        y0_sol = np.mean(self.training_history['y0'])
        z0_sol = np.mean(self.training_history['z0'], axis=0)
        return y0_sol, z0_sol