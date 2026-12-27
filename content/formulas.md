## Neurons and losses

| What | Formula | Remember |
|---|---|---|
| Weighted sum | $z = w^\top x + b$ | Add the bias once per neuron |
| Sigmoid | $\sigma(z)=\dfrac{1}{1+e^{-z}}$ | Slope $\sigma(1-\sigma)$, at most $0.25$ |
| Tanh | $\tanh z$ | Slope $1-\tanh^2 z$, at most $1$ |
| ReLU | $\max(0,z)$ | Slope $1$ if $z>0$, else $0$ |
| Leaky or parametric ReLU | $z$ if $z>0$, else $\alpha z$ | Slope $\alpha$ on the negative side, so it never dies |
| Maxout | $\max_i (w_i^\top x+b_i)$ | Gradient goes only to the winning piece |
| Softmax | $p_i=\dfrac{e^{z_i}}{\sum_j e^{z_j}}$ | All zeros in gives equal probabilities |
| Cross-entropy | $L=-\ln p_{\text{true}}$ | Natural log unless told otherwise |
| Softmax with cross-entropy | $\dfrac{\partial L}{\partial z}=\hat y-y$ | Prediction minus one-hot truth |
| Dense layer parameters | $n_{\text{in}}\,n_{\text{out}}+n_{\text{out}}$ | Drop the last term if biases are ignored |

## Optimisers

Here $g_t$ is the gradient at step $t$ and $\eta$ is the learning rate.

| Method | Update |
|---|---|
| Gradient descent | $w_{t+1}=w_t-\eta g_t$ |
| Momentum | $u_t=\beta u_{t-1}+\eta g_t$<br>$w_{t+1}=w_t-u_t$ |
| Nesterov | Same as momentum, but the gradient is taken at $w_t-\beta u_{t-1}$ |
| AdaGrad | $v_t=v_{t-1}+g_t^2$<br>$w_{t+1}=w_t-\dfrac{\eta}{\sqrt{v_t+\epsilon}}\,g_t$ |
| RMSProp | $v_t=\beta v_{t-1}+(1-\beta)g_t^2$<br>then the AdaGrad step |
| Adam | $m_t=\beta_1m_{t-1}+(1-\beta_1)g_t$<br>$v_t=\beta_2v_{t-1}+(1-\beta_2)g_t^2$<br>$\hat m_t=\dfrac{m_t}{1-\beta_1^t}$<br>$\hat v_t=\dfrac{v_t}{1-\beta_2^t}$<br>$w_{t+1}=w_t-\dfrac{\eta}{\sqrt{\hat v_t+\epsilon}}\,\hat m_t$ |

Updates per epoch are $\lceil N/B\rceil$ for $N$ samples in batches of $B$. On $f=\tfrac{1}{2} a x^2$, plain gradient descent converges only if $\eta<2/a$.

## Regularisation

| What | Formula |
|---|---|
| $L_2$ penalty | $\tilde L=L+\dfrac{\lambda}{2}\lVert w\rVert^2$<br>gives $w\leftarrow w-\eta(g+\lambda w)$ |
| $L_2$ without the half | $\tilde L=L+\lambda\lVert w\rVert^2$<br>gives $w\leftarrow w-\eta(g+2\lambda w)$ |
| Bias and variance | $\text{Bias}=\mathbb{E}[\hat f]-f$<br>$\text{Var}=\mathbb{E}\big[(\hat f-\mathbb{E}[\hat f])^2\big]$ |
| Dropout, keep probability $p$ | Expected active units $=np$<br>Possible thinned networks $=2^n$ |

## Convolution

| What | Formula |
|---|---|
| Output size | $\left\lfloor\dfrac{n+2p-k}{s}\right\rfloor+1$ |
| Same size at stride 1 | $p=\dfrac{k-1}{2}$ |
| Parameters | $m\,(k\cdot k\cdot c_{\text{in}}+1)$ for $m$ filters, without the $+1$ if there is no bias |
| Pooling | Same size formula, zero parameters |

## Word embeddings

| What | Formula |
|---|---|
| PMI | $\ln\dfrac{\text{count}(w,c)\,N}{\text{count}(w)\,\text{count}(c)}$ |
| PPMI | $\max(0,\text{PMI})$ |
| Rank-$k$ SVD storage | $mk+k+kn$ numbers for an $m\times n$ matrix |
| CBOW or skip-gram parameters | $2Vd$ for both matrices, no bias |
| Skip-gram pairs | Add up the context words that actually exist at every position |
| Negative sampling loss | $-\ln\sigma(w^\top c)-\sum\ln\sigma(-w_{\text{neg}}^\top c)$ |
| Cosine similarity | $\dfrac{a\cdot b}{\lVert a\rVert\,\lVert b\rVert}$ |

## Recurrent networks

$$s_t=\sigma(Ux_t+Ws_{t-1}+b),\qquad \hat y_t=\text{softmax}(Vs_t+c)$$

Input size $n$, state size $d$, output size $k$:

| Network | Parameters with bias |
|---|---|
| RNN | $dn+d^2+d+(kd+k)$ |
| GRU | $3(dn+d^2+d)+(kd+k)$ |
| LSTM | $4(dn+d^2+d)+(kd+k)$ |

With every weight zero, each step predicts $1/k$ for each class, so the loss over $T$ steps is $T\ln k$.

## Attention and Transformers

$$\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

| What | Formula |
|---|---|
| Context vector | $c_t=\sum_j\alpha_{tj}h_j$<br>with $\alpha_{tj}=\operatorname{softmax}_j(e_{tj})$ |
| Additive score | $e_{tj}=V^\top\tanh(Us_{t-1}+Wh_j)$ |
| Attention weights in one head | $T^2$ for $T$ tokens. Multiply by heads and batch size |
| $Q, K, V$ weights | $3\,h\,d_{\text{model}}\,d_k$ |
| Output projection | $(h\,d_v)\,d_{\text{model}}$ |
| Feed-forward layer | $2\,d_{\text{model}}d_{\text{ff}}+d_{\text{ff}}+d_{\text{model}}$ with bias |
| Decoder mask | $0$ on and below the diagonal, $-\infty$ above it |
