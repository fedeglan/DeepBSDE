# Neural Sub-Networks

A crutial component for the Deep BSDE methods is the **sub-network**. The sub-network is the core of any
propagation method, because is the neural network that approximates Z (a function of the gradient of the BSDE/PDE).

## Available Sub-Networks
The following networks are implemented in the package. Is important to remark that the user can create its own 
networks of type tf.keras.Model.

### FeedForward Network
This kind of neural network is an ANN with an initial batch normalization layer followed by a series of $n$ hidden layers
of the form $batch \ normalization -> dense \ layer -> ReLu \ activation$, and finally a dense layer with another batch normalization layer. Formally we have

$$
X \rightarrow BN(\theta^{BN}_1) \rightarrow h(\theta^{h}_1)  ... h(\theta^{h}_{n_{hidden}}) \rightarrow Dense(\theta^{D}_{n-1}) BN(\theta^{BN}_n)
$$

where $BN$ stands for batch normalization, $D$ for dense layer and $h$ for hidden layer. $h = BN(\theta^{BN}_i) \rightarrow Dense(\theta^{D}_i) \rightarrow ReLu$

<table>
    <tr>
        <th style="width:0%"> <span style="font-family: courier, serif; font-size:12pt; font-style:bold; color :#f05b5b">FeedForwardNet</span>
    </tr>
</table>

::: networks.FeedForwardNet
    options:
      show_source: false
      heading_level: 7