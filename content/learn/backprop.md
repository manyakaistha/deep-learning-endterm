A neural network takes numbers, multiplies them by weights, passes each result through a nonlinear curve called an activation function, and adjusts its weights by sending the error backward with the chain rule. That backward pass is backpropagation. The end-term papers test every piece of this loop: counting neurons and parameters, shaping activation curves, running forward passes, computing gradients by hand, and spotting when gradients vanish or die.

:::pre You need
- Basic vectors, dot products, matrix shapes, exponents, natural logarithms $\ln$, derivatives, softmax, and cross-entropy: review [the maths page](learn-foundations.html) if any feel shaky.
- A neuron computes a weighted sum $z = \mathbf{w}^T \mathbf{x} + b$ (a dot product plus a bias scalar) and applies an activation function $g(z)$.
- The chain rule multiplies local slopes along a path: if $y = f(g(x))$, then $\frac{dy}{dx} = f'(g(x)) \cdot g'(x)$.
- Gradient descent nudges every parameter downhill: $w_{\text{new}} = w - \eta \frac{\partial L}{\partial w}$, where $\eta > 0$ is the learning rate.
:::

## What gets asked

Counts cover the 10 end-term papers from May 2024 to May 2026.

| Pattern | Papers | Total marks | Typical part |
| :--- | :--- | :--- | :--- |
| Backprop chain rule and linear collapse | 3 of 10 | 8 | 2 to 3 marks |
| Dead ReLU | 2 of 10 | 9 | 2 to 3 marks |
| ReLU vs Maxout | 1 of 10 | 7 | 2 to 3 marks |
| Zero initialization output | 1 of 10 | 7 | 2 to 3 marks |
| Activation slopes | 2 of 10 | 6 | 1 to 3 marks |
| Skip connections | 2 of 10 | 6 | 2 marks |
| Deep network training | 2 of 10 | 6 | 3 marks |
| Zero initialization loss | 1 of 10 | 6 | 3 marks |
| Unsupervised pretraining | 2 of 10 | 4 | 2 marks |
| Sigmoid update step | 1 of 10 | 4 | 1 to 2 marks |
| Sigmoid shifting and steepness | 1 of 10 | 3 | 3 marks |
| Step vs sigmoid | 1 of 10 | 3 | 3 marks |
| Saturation and vanishing gradients | 1 of 10 | 2 | 2 marks |
| PReLU neuron | 1 of 10 | 2 | 2 marks |
| Tower functions | 1 of 10 | 2 | 2 marks |

Older end-term papers (2022 to 2023) and quizzes also test parameter counting, softmax outputs, and output-layer gradients; those skills appear in the sections below so you are covered for them too.

## Layers, parameter counts and linear collapse

A **fully connected (dense) layer** connects every input unit to every neuron in the next layer. Each neuron computes $z = \mathbf{w}^T \mathbf{x} + b$ and outputs $h = g(z)$.

### Counting neurons and learnable parameters

A weight matrix connecting $n_{\text{in}}$ inputs to $n_{\text{out}}$ neurons holds $n_{\text{in}} \cdot n_{\text{out}}$ weights (shape $n_{\text{in}} \times n_{\text{out}}$ in counting problems, or $n_{\text{out}} \times n_{\text{in}}$ when writing $W\mathbf{x}$). Add one bias per neuron:

$$\text{parameters in one layer} = n_{\text{in}} \cdot n_{\text{out}} + n_{\text{out}}$$

A **neuron** is a computation unit that takes inputs and produces an output, so raw input features do not count. Dropout only masks activations during training, so it never lowers parameter count.

**Example.** For $3$ inputs, $4$ hidden neurons, and $2$ outputs (with bias and dropout): neurons $= 4 + 2 = 6$; parameters $= (3\times 4 + 4) + (4\times 2 + 2) = 16 + 10 = 26$.

### Why layers need nonlinear activations

With identity activation $g(z) = z$, stacking $\mathbf{h}_1 = W_1 \mathbf{x} + \mathbf{b}_1$ and $\mathbf{h}_2 = W_2 \mathbf{h}_1 + \mathbf{b}_2$ collapses to one affine layer:

$$\mathbf{h}_2 = (W_2 W_1)\mathbf{x} + (W_2 \mathbf{b}_1 + \mathbf{b}_2) = W'\mathbf{x} + \mathbf{b}'$$

Depth adds no curved boundaries without a nonlinear activation such as sigmoid or ReLU.

**Example.** With $W_1 = \begin{bmatrix} 1 & 2 \\ -1 & 3 \end{bmatrix}$, $\mathbf{b}_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$, $W_2 = \begin{bmatrix} 2 & -1 \end{bmatrix}$, $b_2 = 4$, and $\mathbf{x} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}$: two layers give $\mathbf{h}_1 = [5, 1]^T$ and $\hat{y} = 2(5) - 1(1) + 4 = 13$. Collapsed, $W' = [3, 1]$ and $b' = 6$, giving $3(2) + 1(1) + 6 = 13$.

### Output activations and loss pairing

Layers can use different activations. Mutually exclusive multi-class classification with one-hot targets pairs **softmax** $\hat{y}_k = e^{a_k} / \sum_j e^{a_j}$ with categorical cross-entropy $L = -\sum_k y_k \ln \hat{y}_k$. Softmax entries are positive and sum to $1$, so raising one class lowers the others. Elementwise sigmoid outputs independent values in $(0, 1)$, so it pairs with binary cross-entropy.

**Example.** For logits $\mathbf{a} = [2, 0, -1]^T$: $e^2 \approx 7.3891$, $e^0 = 1$, $e^{-1} \approx 0.3679$, sum $\approx 8.7569$, giving $\hat{\mathbf{y}} \approx [0.8438, 0.1142, 0.0420]$. If class $2$ (logit $0$) is true, $L = -\ln(0.1142) \approx 2.1698$. A zero logit still gets positive probability because $e^0 = 1$.

{{pyq:640653699290}}

## Activation functions, slopes and tower functions

A step function jumps from $0$ to $1$ at $z = 0$. Its slope is $0$ everywhere else and undefined at $0$, so gradient descent cannot learn through it. Smooth activations give useful derivatives:

| Activation | Formula | Output range | Derivative | Peak slope |
| :--- | :--- | :--- | :--- | :--- |
| Sigmoid $\sigma(z)$ | $\frac{1}{1+e^{-z}}$ | $(0, 1)$ | $\sigma(z)(1-\sigma(z))$ | $0.25$ at $z=0$ |
| $\tanh(z)$ | $\frac{e^z - e^{-z}}{e^z + e^{-z}}$ | $(-1, 1)$ | $1 - \tanh^2(z)$ | $1$ at $z=0$ |
| ReLU | $\max(0, z)$ | $[0, \infty)$ | $1$ if $z>0$, $0$ if $z<0$ | $1$ for $z>0$ |
| Leaky ReLU / PReLU | $z$ if $z>0$, $\alpha z$ if $z\le 0$ | $(-\infty, \infty)$ | $1$ if $z>0$, $\alpha$ if $z\le 0$ | $1$ for $z>0$ |
| ELU ($a=1$) | $z$ if $z>0$, $e^z - 1$ if $z\le 0$ | $(-1, \infty)$ | $1$ if $z>0$, $e^z$ if $z\le 0$ | $1$ for $z\ge 0$ |

**Worked example (PReLU).** Let $\mathbf{x} = [2, -4]^T$, $\mathbf{w} = [0.5, 1.0]^T$, $b = 1.0$, and $\alpha = 0.2$. The pre-activation is $z = (0.5)(2) + (1.0)(-4) + 1.0 = -2.0$. Because $z \le 0$, PReLU outputs $0.2 \times (-2.0) = -0.4$ (unlike standard ReLU, which outputs $0$). For ELU with $a = 1$, $f(0) = e^0 - 1 = 0$ and the slope at $0$ is $e^0 = 1$, so gradients still pass when $z = 0$.

When comparing function slopes at a point such as $x = 1$, differentiate first: $\frac{d}{dx}\log_{10}(x) = \frac{1}{x \ln 10} \approx 0.4343$ (do not forget the $\frac{1}{\ln 10}$ factor), $\frac{d}{dx}\ln(x^2) = \frac{2}{x} = 2$, $\frac{d}{dx}\sqrt{x} = \frac{1}{2\sqrt{x}} = 0.5$, and $\frac{d}{dx}x^3 = 3x^2 = 3$.

### Shifting and stretching the sigmoid

For $\sigma(wx + b) = \frac{1}{1 + e^{-(wx+b)}}$:

- The midpoint where $\sigma(x) = 0.5$ solves $wx + b = 0$, giving $x_{\text{mid}} = -b/w$.
- The slope is $\sigma'(x) = w\,\sigma(x)(1-\sigma(x))$, whose peak value at the midpoint is $w/4$ (steepness $|w|/4$).

When $w > 0$, increasing $b$ shifts the curve **left** (for $w = 2$, raising $b$ from $0$ to $4$ moves $x_{\text{mid}}$ from $0$ to $-2$), and increasing $w$ increases the slope. When $w < 0$, write $w = -|w|$ so $x_{\text{mid}} = b/|w|$: increasing $b$ shifts the curve **right** (for $w = -2$, raising $b$ from $0$ to $4$ moves $x_{\text{mid}}$ from $0$ to $+2$), and increasing $w$ (moving from $-8$ to $-2$) shrinks $|w|$ so steepness drops from $2.0$ to $0.5$.

### Tower functions from two sigmoids

A smooth 1D **tower (bump) function** of height $h$ on $[a, b]$ subtracts a right shifted sigmoid from a left shifted sigmoid:

$$t(x) = h\,\sigma\bigl(k(x - a)\bigr) - h\,\sigma\bigl(k(x - b)\bigr)$$

where $k > 0$ sets edge steepness. **Worked example.** For height $h = 3$, edges $a = 1, b = 4$, and $k = 6$: at $x = -2$, $t \approx 0.0000$; at $x = 1$, $t = 1.5000$; at $x = 2.5$, $t \approx 2.9993$; at $x = 4$, $t = 1.5000$; at $x = 7$, $t \approx 0.0000$. Each 1D tower uses $2$ hidden sigmoid neurons, and one linear output neuron sums all $M$ towers, giving $2M + 1$ neurons in total (for $M = 50$, that is $101$). In 2D, two perpendicular pairs ($4$ hidden neurons) add up to $2$ inside a box and $1$ on four infinite arms, so a $5$th output sigmoid neuron is needed to cut off the arms.

{{pyq:6406531862734}}

{{widget:activation}}

## Forward pass, dead ReLU and Maxout

A **dead ReLU** occurs when a neuron's pre-activation $a$ is negative for an input (or every input). Because $\operatorname{ReLU}(a) = 0$ and $\operatorname{ReLU}'(a) = 0$ for $a < 0$, the chain rule multiplies every incoming gradient by $0$. Even when the output loss is non-zero, zero gradient reaches the weights feeding that neuron, so they do not update.

In a very deep network (say $50$ hidden layers) with all weights equal to $1$ and zero bias, a negative first-layer sum collapses to $0$ after ReLU, feeds $0$ through every remaining ReLU layer, and still exits a final sigmoid layer as $\sigma(0) = 0.5$, not $0$.

**Maxout** replaces the fixed floor $0$ with a learned maximum over $k$ linear pieces: $h_i = \max_{r=1,\dots,k} (\mathbf{g}_r^{(i)T}\mathbf{x} + b_r^{(i)})$. During backpropagation, the $\max$ gate routes slope $1$ to the single **winning** piece and slope $0$ to the losing pieces.

**Worked example (ReLU vs Maxout).** Take input $\mathbf{x} = [3, 1]^T$, linear output weights $\mathbf{w}_{\text{out}} = [1, 1]^T$, and zero biases everywhere.

- **ReLU hidden layer** with $W = \begin{bmatrix} -2 & 1 \\ 1 & 2 \end{bmatrix}$:
  - $a_1 = (-2)(3) + (1)(1) = -5 \implies h_1 = \max(0, -5) = 0$.
  - $a_2 = (1)(3) + (2)(1) = 5 \implies h_2 = \max(0, 5) = 5$.
  - Output: $\hat{y}_A = 1(0) + 1(5) = 5$.
  - Gradient for $w_{11}$: because $a_1 = -5 < 0$, $\operatorname{ReLU}'(a_1) = 0$, so $\frac{\partial L}{\partial w_{11}} = 0$ regardless of the loss formula.
- **Maxout hidden layer** ($k = 2$) with $G^{(1)} = \begin{bmatrix} -2 & 1 \\ 2 & -1 \end{bmatrix}$ and $G^{(2)} = \begin{bmatrix} 1 & 2 \\ -1 & -3 \end{bmatrix}$:
  - Unit 1 scores: $[-5, 5] \implies h_1 = \max(-5, 5) = 5$ (second branch wins).
  - Unit 2 scores: $[5, -6] \implies h_2 = \max(5, -6) = 5$ (first branch wins).
  - Output: $\hat{y}_B = 1(5) + 1(5) = 10$.
  - Backprop into unit 1: the winning branch $[2, -1]$ receives local slope $1$ and gradient $\frac{\partial L}{\partial \hat{y}_B} \cdot 1 \cdot [3, 1]$, so its weights update. The losing branch $[-2, 1]$ receives $0$.

Notice a small quirk for quiz problems with dropout: under standard dropout with drop probability $p$, multiply each hidden neuron's activation by keep probability $(1 - p)$ at test time before feeding the output layer.

{{pyq:6406532124747}}

## Backpropagation and the single-neuron update step

### Chain rule refresher

If a loss depends on $x$ through intermediate values $z = 2x + 1$, $u = z^2$, and $L = 3u$, multiply the local derivatives backward:

$$\frac{dL}{dx} = \frac{dL}{du} \cdot \frac{du}{dz} \cdot \frac{dz}{dx} = 3 \cdot 2z \cdot 2 = 12(2x + 1)$$

At $x = 1$, $z = 3$, so $\frac{dL}{dx} = 3 \cdot 6 \cdot 2 = 36$. Backpropagation applies this exact rule across every layer of a network, reusing the upstream error $\delta^{(\ell+1)}$ so no path is computed twice.

<figure><svg viewBox="0 0 700 216" role="img" aria-label="Forward pass and backward chain rule through one sigmoid neuron"><defs><marker id="arrB" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 Z" fill="#a4c8ea"/></marker><marker id="arrY" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 Z" fill="#f3d67c"/></marker></defs><text x="20" y="26" fill="#a4c8ea" font-size="15" font-weight="600">Forward pass (values flow left to right)</text><rect x="18" y="46" width="106" height="54" rx="8" fill="#212925" stroke="#46534c"/><text x="71" y="79" text-anchor="middle" fill="#ecefe9" font-size="16">w₁, b, x</text><line x1="124" y1="73" x2="174" y2="73" stroke="#a4c8ea" stroke-width="2" marker-end="url(#arrB)"/><rect x="176" y="46" width="128" height="54" rx="8" fill="#212925" stroke="#46534c"/><text x="240" y="79" text-anchor="middle" fill="#ecefe9" font-size="16">z = wᵀx + b</text><line x1="304" y1="73" x2="354" y2="73" stroke="#a4c8ea" stroke-width="2" marker-end="url(#arrB)"/><rect x="356" y="46" width="118" height="54" rx="8" fill="#212925" stroke="#46534c"/><text x="415" y="79" text-anchor="middle" fill="#ecefe9" font-size="16">ŷ = σ(z)</text><line x1="474" y1="73" x2="524" y2="73" stroke="#a4c8ea" stroke-width="2" marker-end="url(#arrB)"/><rect x="526" y="46" width="156" height="54" rx="8" fill="#212925" stroke="#46534c"/><text x="604" y="79" text-anchor="middle" fill="#ecefe9" font-size="16">L = ½(y − ŷ)²</text><line x1="150" y1="78" x2="150" y2="124" stroke="#909c94" stroke-dasharray="4 4"/><line x1="330" y1="78" x2="330" y2="124" stroke="#909c94" stroke-dasharray="4 4"/><line x1="500" y1="78" x2="500" y2="124" stroke="#909c94" stroke-dasharray="4 4"/><line x1="600" y1="149" x2="72" y2="149" stroke="#f3d67c" stroke-width="2" marker-end="url(#arrY)"/><rect x="86" y="128" width="128" height="42" rx="6" fill="#212925" stroke="#f3d67c"/><text x="150" y="154" text-anchor="middle" fill="#f3d67c" font-size="15">∂z/∂w₁ = x₁</text><rect x="256" y="128" width="148" height="42" rx="6" fill="#212925" stroke="#f3d67c"/><text x="330" y="154" text-anchor="middle" fill="#f3d67c" font-size="15">∂ŷ/∂z = ŷ(1−ŷ)</text><rect x="434" y="128" width="132" height="42" rx="6" fill="#212925" stroke="#f3d67c"/><text x="500" y="154" text-anchor="middle" fill="#f3d67c" font-size="15">∂L/∂ŷ = ŷ − y</text><text x="350" y="200" text-anchor="middle" fill="#ecefe9" font-size="16">Backward pass: ∂L/∂w₁ = (ŷ − y) · ŷ(1 − ŷ) · x₁</text></svg><figcaption>Forward values (blue) compute the loss; backward local slopes (yellow) multiply along the chain to produce the gradient for weight $w_1$.</figcaption></figure>

### One gradient descent step with squared error

For a single sigmoid neuron with squared loss $L = \frac{1}{2}(y - \hat{y})^2$, the pre-activation gradient is:

$$\delta = \frac{\partial L}{\partial z} = (\hat{y} - y)\,\hat{y}(1 - \hat{y})$$

Then $\frac{\partial L}{\partial w_i} = \delta x_i$ and $\frac{\partial L}{\partial b} = \delta$ (do not multiply $\frac{\partial L}{\partial b}$ by $x_i$).

**Worked example.** Let $\mathbf{x} = [2, -1]^T$, $\mathbf{w} = [0.5, 1.0]^T$, $b = 0$, $y = 1$, and $\eta = 2$.

1. Forward: $z = (0.5)(2) + (1.0)(-1) + 0 = 0$, $\hat{y} = \sigma(0) = 0.5$, loss $L = \frac{1}{2}(1 - 0.5)^2 = 0.125$.
2. Gradient: $\delta = (0.5 - 1)(0.5)(0.5) = -0.125$. So $\frac{\partial L}{\partial w_1} = (-0.125)(2) = -0.25$, $\frac{\partial L}{\partial w_2} = (-0.125)(-1) = 0.125$, and $\frac{\partial L}{\partial b} = -0.125$.
3. Update ($\mathbf{w}_{\text{new}} = \mathbf{w} - \eta \nabla L$):
   - $w_1^{\text{new}} = 0.5 - 2(-0.25) = 1.0$, $w_2^{\text{new}} = 1.0 - 2(0.125) = 0.75$, $b^{\text{new}} = 0 - 2(-0.125) = 0.25$.
4. New loss: $z_{\text{new}} = 1.0(2) + 0.75(-1) + 0.25 = 1.5$, $\hat{y}_{\text{new}} = \frac{1}{1+e^{-1.5}} \approx 0.8176$, $L_{\text{new}} = \frac{1}{2}(1 - 0.8176)^2 \approx 0.0166$. Loss dropped from $0.125$ to $0.0166$.

For a multi-output layer $\mathbf{a} = W\mathbf{h} + \mathbf{b}$, the weight gradient is the **outer product** $\frac{\partial L}{\partial W} = \boldsymbol{\delta}\mathbf{h}^T$. A quick shortcut for the sum of all matrix entries is:

$$\sum_{k,j} \frac{\partial L}{\partial W_{kj}} = \left(\sum_k \delta_k\right)\left(\sum_j h_j\right)$$

**Worked example.** With $\mathbf{h} = [2, -1, 1]^T$, $\mathbf{a} = [0, 1]^T$, $\mathbf{y} = [0, 1]^T$, and sigmoid outputs: $\hat{\mathbf{y}} \approx [0.5, 0.7311]^T$, $\delta_1 = (0.5)(0.5)(0.5) = 0.125$, $\delta_2 = (-0.2689)(0.7311)(0.2689) \approx -0.0529$. Since $\sum \delta_k \approx 0.0721$ and $\sum h_j = 2$, the sum of all $6$ entries in $\frac{\partial L}{\partial W}$ is $0.0721 \times 2 = 0.1442$.

### Binary cross-entropy with sigmoid cancellation

When binary cross-entropy $L = -[y\ln\hat{y} + (1-y)\ln(1-\hat{y})]$ is paired with a sigmoid output, the $\hat{y}(1-\hat{y})$ denominator from $\frac{\partial L}{\partial \hat{y}} = -\frac{y-\hat{y}}{\hat{y}(1-\hat{y})}$ cancels $\sigma'(z) = \hat{y}(1-\hat{y})$. The pre-activation gradient simplifies to $\hat{y} - y$:

- Full-batch GD averages over all $N$ samples: $\Delta w_j = -\eta \frac{1}{N} \sum_{i=1}^N (\hat{y}^{(i)} - y^{(i)}) h_j^{(i)}$.
- Mini-batch GD averages over $B$ samples: $\Delta w_j = -\eta \frac{1}{B} \sum_{i=1}^B (\hat{y}^{(i)} - y^{(i)}) h_j^{(i)}$.
- SGD uses one sample $i$: $\Delta w_j = -\eta (\hat{y}^{(i)} - y^{(i)}) h_j^{(i)}$.

{{pyq:6406531045507}}

{{pyq:6406531425472}}

## Saturation, vanishing gradients and skip connections

A neuron **saturates** when $|z|$ is large enough that its activation curve goes flat, pushing $g'(z) \approx 0$. Compare the derivatives at large pre-activations:

- At $z = 0$: $\sigma'(0) = 0.25$ and $\tanh'(0) = 1.0$.
- At $z = 5$: $\sigma'(5) \approx 0.006648$ and $\tanh'(5) \approx 0.000182$.
- At $z = 10$: $\sigma'(10) \approx 0.000045$ and $\tanh'(10) \approx 0.000000$.

Because every layer multiplies the backward signal by its activation slope, stacking $L$ sigmoid layers scales gradients by roughly $0.25^L$: $0.25^5 \approx 9.77 \times 10^{-4}$, $0.25^{10} \approx 9.54 \times 10^{-7}$, and $0.25^{20} \approx 9.10 \times 10^{-13}$. That is the **vanishing gradient problem**. Large gradients cause the opposite problem: **exploding gradients** overshoot good regions and destabilize training.

ReLU beats sigmoid on vanishing gradients because its slope stays exactly $1$ for all $z > 0$ ($1^L = 1$). Note that $\tanh$ is preferred over sigmoid because its outputs are zero-centered in $(-1, 1)$, not because it fixes saturation: both flatten at large $|z|$. Leaky ReLU fixes dead ReLU neurons by keeping slope $\alpha > 0$ on the negative side.

:::note Fixes that help deep networks (and what does not)
- **Helps:** Leaky ReLU, careful weight initialization (Xavier for $\tanh$, He for ReLU), skip connections, and **unsupervised layerwise pretraining** (training layers one by one without labels to reach better initial weights before supervised fine-tuning).
- **Does not fix vanishing gradients:** increasing the training set size. More data fights overfitting, not shrinking layer derivatives.
:::

If a plot shows a single weight $w(t)$ flattening out after noisy steps, you cannot prove the training loss reached zero. Either a neuron entered a dead or vanishing-gradient region, or optimization stalled at a non-zero local minimum.

### Skip connections as gradient highways

A **skip (residual) connection** adds a block's input directly to its output: $h = x + \operatorname{ReLU}(w x)$.

<figure><svg viewBox="0 0 700 220" role="img" aria-label="Two-block skip connection creating a gradient highway past a dead ReLU"><defs><marker id="arrG" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 Z" fill="#a4c8ea"/></marker><marker id="arrS" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 Z" fill="#f3d67c"/></marker></defs><text x="16" y="124" fill="#ecefe9" font-size="16">x</text><line x1="30" y1="118" x2="86" y2="118" stroke="#a4c8ea" stroke-width="2" marker-end="url(#arrG)"/><circle cx="56" cy="118" r="4" fill="#f3d67c"/><polyline points="56,118 56,50 318,50 318,96" fill="none" stroke="#f3d67c" stroke-width="2" marker-end="url(#arrS)"/><text x="187" y="40" text-anchor="middle" fill="#f3d67c" font-size="15">skip: +x (slope +1)</text><rect x="88" y="94" width="84" height="48" rx="8" fill="#212925" stroke="#46534c"/><text x="130" y="124" text-anchor="middle" fill="#ecefe9" font-size="15">w₁ · x</text><line x1="172" y1="118" x2="196" y2="118" stroke="#a4c8ea" stroke-width="2" marker-end="url(#arrG)"/><rect x="198" y="94" width="76" height="48" rx="8" fill="#212925" stroke="#46534c"/><text x="236" y="124" text-anchor="middle" fill="#ecefe9" font-size="15">ReLU</text><line x1="274" y1="118" x2="298" y2="118" stroke="#a4c8ea" stroke-width="2" marker-end="url(#arrG)"/><circle cx="318" cy="118" r="19" fill="#212925" stroke="#a4c8ea" stroke-width="2"/><text x="318" y="124" text-anchor="middle" fill="#ecefe9" font-size="18">⊕</text><line x1="337" y1="118" x2="394" y2="118" stroke="#a4c8ea" stroke-width="2" marker-end="url(#arrG)"/><text x="352" y="104" text-anchor="middle" fill="#a4c8ea" font-size="15">h₁</text><circle cx="366" cy="118" r="4" fill="#f3d67c"/><polyline points="366,118 366,50 626,50 626,96" fill="none" stroke="#f3d67c" stroke-width="2" marker-end="url(#arrS)"/><text x="496" y="40" text-anchor="middle" fill="#f3d67c" font-size="15">skip: +h₁ (slope +1)</text><rect x="396" y="94" width="84" height="48" rx="8" fill="#212925" stroke="#46534c"/><text x="438" y="124" text-anchor="middle" fill="#ecefe9" font-size="15">w₂ · h₁</text><line x1="480" y1="118" x2="504" y2="118" stroke="#a4c8ea" stroke-width="2" marker-end="url(#arrG)"/><rect x="506" y="94" width="76" height="48" rx="8" fill="#212925" stroke="#46534c"/><text x="544" y="124" text-anchor="middle" fill="#ecefe9" font-size="15">ReLU</text><line x1="582" y1="118" x2="606" y2="118" stroke="#a4c8ea" stroke-width="2" marker-end="url(#arrG)"/><circle cx="626" cy="118" r="19" fill="#212925" stroke="#a4c8ea" stroke-width="2"/><text x="626" y="124" text-anchor="middle" fill="#ecefe9" font-size="18">⊕</text><line x1="645" y1="118" x2="660" y2="118" stroke="#a4c8ea" stroke-width="2"/><text x="665" y="124" fill="#ecefe9" font-size="16">f(x)</text><text x="236" y="168" text-anchor="middle" fill="#b9c3bb" font-size="15">active (slope 1)</text><text x="544" y="168" text-anchor="middle" fill="#b9c3bb" font-size="15">inactive (slope 0)</text><text x="350" y="202" text-anchor="middle" fill="#f3d67c" font-size="15">∂f/∂h₁ = 1 + 0 = 1, so the gradient still reaches w₁</text></svg><figcaption>Each skip branch adds a constant +1 term to the derivative across its block, keeping gradients alive when a ReLU shuts off.</figcaption></figure>

**Worked example.** Let $w_1 = 2$, $w_2 = -4$, and $x = 1$.

1. Block 1: $w_1 x = 2 > 0$, so $h_1 = 1 + \max(0, 2) = 3$.
2. Block 2: $w_2 h_1 = -12 < 0$, so $f(1) = 3 + \max(0, -12) = 3$ (the skip path carries $h_1 = 3$ forward).
3. Derivative $\frac{\partial f}{\partial w_1}$: since the second ReLU is inactive ($\text{slope } 0$), $\frac{\partial f}{\partial h_1} = 1 + 0 = 1$. Since the first ReLU is active ($\text{slope } 1$), $\frac{\partial h_1}{\partial w_1} = x = 1$. Multiplying gives $\frac{\partial f}{\partial w_1} = 1 \times 1 = 1$.

{{pyq:6406531859437}}

{{pyq:6406531425059}}

## Zero initialization and starting loss

When every weight is $0$ (and biases are $0$ or ignored), every pre-activation $z$ equals $0$ regardless of the input $\mathbf{x}$. Trace the output carefully:

- Sigmoid output: $\hat{y} = \sigma(0) = 0.5$ (not $0$).
- Linear output: $\hat{y} = 0$ (even if hidden sigmoid layers output $0.5$, the zero output weights multiply them to $0$).
- Softmax output over $K$ classes: if all logits are equal (all $0$, or all equal constant $c$ from identical final weights), $e^c$ cancels and every class gets probability $\hat{y}_i = 1/K$.

### What happens to gradients on step 1

With all weights equal to $0$:

- Every hidden layer receives zero error because backpropagation multiplies by the next layer's zero weight matrix: $(W^{(\ell+1)})^T \delta^{(\ell+1)} = \mathbf{0}$. So hidden weights $W^{(1)}$ stay $0$ after update 1.
- The **output bias** gradient does not multiply by $\mathbf{h}$ or $W$: for softmax with cross-entropy, $\frac{\partial L}{\partial \mathbf{b}_{\text{out}}} = \hat{\mathbf{y}} - \mathbf{y} \neq \mathbf{0}$. For $K = 5$ classes with true class $0$ ($\mathbf{y} = [1, 0, 0, 0, 0]^T$) and $\hat{\mathbf{y}} = [0.2, \dots, 0.2]^T$, the output bias gradient is $[-0.8, 0.2, 0.2, 0.2, 0.2]^T$. So it is false to claim all parameter gradients are zero.

### Initial loss formulas

- **Binary cross-entropy at $\hat{y} = 0.5$:** each sample contributes $-\ln(0.5) = \ln 2 \approx 0.6931$ whether $y = 1$ or $y = 0$. For $3$ samples, the total loss is $3\ln 2 \approx 2.0794$ (average is $\ln 2 \approx 0.6931$).
- **Multi-class cross-entropy with uniform softmax ($K$ classes):** a single sample has loss $-\ln(1/K) = \ln K$. For $K = 5$, $L = \ln 5 \approx 1.6094$, even if earlier layers are unknown.

{{pyq:6406532135773}}

{{pyq:640653904139}}

## Do not lose marks here

:::trap Common exam traps
- **Counting inputs as neurons:** a $3 \to 4 \to 2$ network has $6$ neurons, not $9$.
- **Reducing parameters for dropout:** dropout masks activations, not parameters ($26$ stays $26$).
- **$\sigma(0) = 0$:** false. $\sigma(0) = 0.5$; zero weights give $\hat{y} = 0.5$ with sigmoid output, $0$ with linear.
- **Peak sigmoid slope vs output:** $\sigma'(0) = 0.25$, not $1$.
- **Shift direction for $w < 0$:** for $w = -2$, raising $b$ from $0$ to $4$ moves $x_{\text{mid}}$ to $+2$ (right), not $-2$.
- **Extra $\sigma'(z)$ with BCE + sigmoid:** gradient w.r.t. $z$ is $\hat{y} - y$. (Squared error keeps $\hat{y}(1 - \hat{y})$.)
- **Multiplying $\frac{\partial L}{\partial b}$ by $x$:** $\frac{\partial z}{\partial b} = 1$, so bias gradient has no $x$ factor.
- **Large error implying large gradient:** at $z = 10, y = 0$, error is $\approx 1$ but $\sigma'(10) \approx 4.5 \times 10^{-5}$.
- **Label $0$ giving loss $0$:** in softmax, $0$ is a class index, giving loss $\ln K$ under uniform predictions.
- **Total vs average loss:** $2$ samples at $\hat{y} = 0.5$ give total BCE $2\ln 2 \approx 1.386$, average $0.693$.
:::

## Two-minute recap

- Dense layer $n_{\text{in}} \to n_{\text{out}}$ has $n_{\text{in}} n_{\text{out}} + n_{\text{out}}$ parameters; inputs are not neurons, and dropout keeps all parameters.
- Identity activations collapse to $W'\mathbf{x} + \mathbf{b}'$; nonlinearities enable curved boundaries.
- Peak slopes: $\sigma'(0) = 0.25$, $\tanh'(0) = 1$, $\operatorname{ReLU}'(z) = 1$ for $z > 0$ and $0$ for $z < 0$.
- Sigmoid midpoint is $-b/w$ with steepness $|w|/4$; $w < 0$ flips shift direction and flattens as $w$ increases.
- Dead ReLU gives zero gradient for $a < 0$; Leaky ReLU ($\alpha > 0$) and Maxout (winning branch) keep gradients alive.
- Squared-error sigmoid gradient: $(\hat{y} - y)\hat{y}(1 - \hat{y}) x_i$; BCE + sigmoid: $(\hat{y} - y) x_i$; softmax + CE: $\hat{\mathbf{y}} - \mathbf{y}$.
- Skip connections add $+1$ to $\frac{\partial f}{\partial h}$, carrying gradients past inactive ReLUs.
- Zero weights give $\sigma(0) = 0.5$, linear output $0$, uniform softmax $1/K$ with loss $\ln K$, frozen hidden weights on step 1, and non-zero output bias gradient.

## Key terms

- **Activation function**: A function applied to a neuron's pre-activation score to introduce nonlinearity.
- **Backpropagation**: Applying the chain rule backward from the loss to compute every weight and bias gradient.
- **Binary cross-entropy**: The negative log-likelihood loss pairing a binary label $y \in \{0, 1\}$ with a sigmoid probability.
- **Chain rule**: The calculus rule that multiplies local derivatives along a composition of functions.
- **Dead ReLU**: A ReLU neuron whose negative pre-activation outputs zero slope and stops updating.
- **Exploding gradient**: A very large gradient that causes unstable, overshooting weight updates.
- **Fully connected layer**: A layer where every input connects to every neuron with one weight plus one bias per neuron.
- **Leaky ReLU**: A ReLU variant that multiplies negative inputs by a small positive slope $\alpha$ instead of zero.
- **Maxout**: An activation unit that outputs the maximum of $k$ learned affine functions of the input.
- **Pre-activation**: The raw weighted sum $z = \mathbf{w}^T \mathbf{x} + b$ entering a neuron before its activation function.
- **Saturation**: The flat regime of sigmoid or $\tanh$ at large $|z|$ where derivatives approach zero.
- **Sigmoid**: The smooth S-shaped function $\sigma(z) = 1 / (1 + e^{-z})$ mapping real numbers to $(0, 1)$.
- **Skip connection**: A residual shortcut that adds a block's input directly to its output to preserve gradient flow.
- **Softmax**: A function turning a vector of raw scores into positive probabilities summing to $1$.
- **Tower function**: A smooth rectangular bump built by subtracting two shifted steep sigmoid functions.
- **Unsupervised layerwise pretraining**: Training layers sequentially without labels to initialize weights before supervised fine-tuning.
- **Vanishing gradient**: Repeated multiplication by small derivatives across layers that shrinks early-layer gradients toward zero.
