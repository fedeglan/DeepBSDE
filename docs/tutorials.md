# Tutorials

## Pricing a 100D Call Option

```python
import DeepBSDE

# Set params
np.random.seed(1)

corr = np.ones((100,100))*0.3
np.fill_diagonal(corr,1)
lr_decay_steps = np.int32(np.log(0.9) * 5000 / np.log(5e-04/1.))

config = {'eqn_config':{'x0':100, 'dims':100, 'time':np.arange(0,1 + 1/2, 1/2),
                        'mu':0.01, 'sigma':np.random.uniform(0.1, 1, 100), 'risk_free_rate':0.01, 'strike_price':100,
                        'corr_matrix':corr, 'option_type':'call'},
          'net_config':{'n_units':[1,110,110,1], 'y0_range':(1,100),
                        'lr_schedule':tf.keras.optimizers.schedules.ExponentialDecay(np.float32(1.),
                                                                 decay_steps = lr_decay_steps,
                                                                 decay_rate = np.float32(0.9),
                                                                 staircase = True), 
                        'epochs':5000, 'batch_size':256}
          }

# Create solver obj
solver_obj = DeepBSDE.ForwardSolver(config, DeepBSDE.BlackScholes, DeepBSDE.FeedForwardNet)

# Solve equation
solver_obj.solve()

# Plot DeepBSDE solution vs Monte Carlo solution
plt.plot(solver_obj.training_history['y0'])
plt.axhline(21.4, c='r')
plt.xlabel("N Epochs")
plt.ylabel("BSDE Solution")
plt.show()
```