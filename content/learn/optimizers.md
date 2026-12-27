An optimizer updates a neural network's weights step by step so the loss gets smaller. Without a good update rule, training either crawls, bounces out of control, or stalls on steep slopes. The end-term exam tests this with small by-hand updates, update-count arithmetic, learning rate schedules, and comparisons between adaptive methods.

:::pre You need
- Basic vectors, matrix multiplication, dot products, exponents, and derivatives from [the maths page](learn-foundations.html).
- What a loss function measures: a single number that gets smaller as predictions improve.
- How backpropagation gives the gradient for each weight (see [the backprop page](learn-backprop.html) if you need a refresher).
- Partial derivatives, dot-product angle, finite geometric series, and floor division, each taught briefly below right before use.
:::

## What gets asked

In the 10 end-term papers from May 2024 to May 2026, optimizer questions appeared in the following patterns.

| Pattern | Papers (/10) | Total marks | Marks/part |
| :--- | :--- | :--- | :--- |
| Gradient descent steps by hand | 2 | 6 | 3 |
| AdaGrad effective learning rate by hand | 2 | 6 | 3 |
| Batch size: variance and update counts | 2 | 4 | 1 to 3 |
| Learning rate schedule (step decay) | 1 | 3 | 3 |
| Step direction compared with the gradient | 1 | 3 | 3 |
| RMSProp decay factor $\beta$ | 1 | 3 | 3 |
| Comparing optimizers | 1 | 2 | 2 |
| When gradient descent diverges | 1 | 2 | 2 |
| Why AdaGrad scales each parameter | 1 | 2 | 2 |
| Sparse features and rare updates | 1 | 2 | 2 |
| Epochs, batches and total loss | 1 | 2 | 2 |

Earlier papers before May 2024 also tested Adam bias correction, momentum update matrix shapes, and reading loss contour plots. Each section below prepares you for those older patterns as well.

## Batches, epochs and update counts

Think of training like marking exam scripts. Full-batch gradient descent reads every script before making one note. Stochastic gradient descent (SGD) adjusts after every single script: fast at first, very noisy. Mini-batch gradient descent sits in between, averaging a small stack of scripts per update.

Define three counts:
- $N$: total number of training samples.
- $B$: mini-batch size (samples used per update).
- $E$: number of epochs (one epoch is one full pass over all $N$ samples).

Then the update count rules are:
$$\text{Updates per epoch} = \frac{N}{B}, \qquad \text{Total updates } U = E \cdot \frac{N}{B}.$$

Compare the three variants:

| Method | Batch | Updates/epoch | Variance |
| :--- | :--- | :--- | :--- |
| Batch GD | $N$ | $1$ | Lowest |
| Mini-batch GD | $B$ | $N / B$ | Medium ($\propto 1/B$) |
| SGD | $1$ | $N$ | Highest |

**Worked example.** Suppose $N = 240$, $B = 60$, and $E = 5$. Each epoch makes $240 / 60 = 4$ updates. Over $5$ epochs, total updates are $5 \times 4 = 20$. Now halve the batch size to $B' = 30$ and double the epochs to $E' = 10$. Updates per epoch become $240 / 30 = 8$, and total updates become $10 \times 8 = 80$, which is $4$ times larger.

Three quick exam twists on this formula:
- **Accumulated loss:** if $N = 200$, $B = 25$, $E = 4$, and each mini-batch iteration adds an average loss of $0.3$, you get $200 / 25 = 8$ iterations per epoch and $8 \times 4 = 32$ iterations in total. Total loss is $32 \times 0.3 = 9.60$. Do not multiply by $B$ again.
- **Line search:** trying several candidate step sizes $\eta$ inside full-batch GD only evaluates the loss. It still performs $1$ weight update per epoch.
- **Data parallelism:** splitting one mini-batch of $32$ samples across $32$ workers (plus $1$ master machine that averages the gradients) works for feedforward networks, CNNs, RNNs, and Transformers. Inside one RNN sequence, time steps remain sequential, yet different sequences still run in parallel across workers.

Larger batches give cleaner (lower-variance) gradients, not a guarantee of a better minimum.

{{pyq:6406532266918}}

## Gradient descent by hand and when it diverges

Gradient descent moves downhill on a loss surface by stepping opposite to the slope. The learning rate $\eta$ controls how far each step goes.

### Prerequisite: partial derivatives and the gradient

For a function $f(x, y)$, the partial derivative $\frac{\partial f}{\partial x}$ treats $y$ as a constant and differentiates with respect to $x$. The gradient $\nabla f(x, y) = \left(\frac{\partial f}{\partial x}, \frac{\partial f}{\partial y}\right)$ packs both slopes into a vector pointing uphill.

For $f(x, y) = \frac{1}{2}(16x^2 + 2y^2)$:
$$\frac{\partial f}{\partial x} = \frac{1}{2}(32x) = 16x, \qquad \frac{\partial f}{\partial y} = \frac{1}{2}(4y) = 2y.$$
At $(x, y) = (1, 2)$, the gradient is $\nabla f(1, 2) = (16, 4)$. Notice the $\frac{1}{2}$ cancels the $2$ from differentiating the square.

### Update rule and stability

Vanilla gradient descent updates every coordinate with the same $\eta$:
$$x_{t+1} = x_t - \eta \frac{\partial f}{\partial x}(x_t, y_t), \qquad y_{t+1} = y_t - \eta \frac{\partial f}{\partial y}(x_t, y_t).$$

For a bowl $f(x, y) = \frac{1}{2}(ax^2 + by^2)$ with positive constants $a$ and $b$, the two coordinates decouple:
$$x_{t+1} = (1 - \eta a) x_t, \qquad y_{t+1} = (1 - \eta b) y_t.$$
A coordinate converges to $0$ only when the absolute value of its multiplier is strictly less than $1$:
$$|1 - \eta a| < 1 \iff 0 < \eta < \frac{2}{a}.$$
A negative multiplier does not automatically diverge; $-0.5$ still shrinks toward $0$. Divergence happens when the multiplier drops below $-1$, so the coordinate flips sign and grows.

**Worked example.** Take $f(x, y) = \frac{1}{2}(16x^2 + 2y^2)$, start at $(x_0, y_0) = (1, 2)$, and use $\eta = 0.2$.
1. Multipliers: $1 - 0.2(16) = 1 - 3.2 = -2.2$ for $x$, and $1 - 0.2(2) = 1 - 0.4 = 0.6$ for $y$.
2. Step 1: $x_1 = 1 - 0.2(16) = -2.2$, and $y_1 = 2 - 0.2(4) = 1.2$. Their sum is $x_1 + y_1 = -1.0$.
3. Step 2: $x_2 = (-2.2)(-2.2) = 4.84$, and $y_2 = (1.2)(0.6) = 0.72$.
4. Stability limits: $x$ needs $\eta < 2/16 = 0.125$, while $y$ allows $\eta < 2/2 = 1.0$. Because $\eta = 0.2 > 0.125$, the $x$-coordinate diverges while $y$ shrinks.

If the bowl is symmetric, such as $f(x, y) = 2(x^2 + y^2)$ with $\eta = 0.1$, both coordinates share $\nabla f = (4x, 4y)$ and multiplier $1 - 0.1(4) = 0.6$. After $3$ steps, $(x_3, y_3) = 0.6^3 (x_0, y_0) = 0.216(x_0, y_0)$.

### Reading contour plots

A contour plot connects points with the same loss value. Concentric circles with values increasing outward indicate a convex bowl with one global minimum. To tell whether loss decreases or oscillates, read the contour label at each arrow tip. Parameter coordinates can zigzag up and down while the loss still drops monotonically at every step. Straight parallel contours indicate no change along that diagonal, so a wide central band of repeated labels signals a flat ridge or flat valley.

{{pyq:6406532266896}}

{{pyq:6406532266897}}

## Update direction and sparse features

The gradient points in the direction of steepest increase, yet you do not always have to travel at an exact $180^\circ$ opposite angle to lower the loss. And when a dataset is full of zeros, some weights barely move at all.

### Prerequisite: dot product and angle between vectors

For two vectors $g$ and $d$, their dot product connects their coordinates to the angle $\theta$ between them:
$$g^T d = \sum_i g_i d_i = \lVert g \rVert \lVert d \rVert \cos\theta,$$
where $\lVert g \rVert = \sqrt{\sum_i g_i^2}$ is vector length. The cosine decides the sign: $\cos 0^\circ = 1$, $\cos 90^\circ = 0$, $\cos 120^\circ = -0.5$, and $\cos 180^\circ = -1$.

For a small step $\eta d$, the loss change is roughly:
$$\Delta L \approx \eta \, \nabla L^T d = \eta \lVert \nabla L \rVert \lVert d \rVert \cos\theta.$$
- $0^\circ \le \theta < 90^\circ$: $\cos\theta > 0$, so loss increases (uphill).
- $\theta = 90^\circ$: $\cos\theta = 0$, tangent to the contour, no first-order change.
- $90^\circ < \theta < 180^\circ$: $-1 < \cos\theta < 0$, so loss decreases, though less than at $180^\circ$.
- $\theta = 180^\circ$: $\cos\theta = -1$, steepest decrease.

**Worked example.** Let $\nabla L = (3, 4)$ and $d = (-4, 1)$. The dot product is $(3)(-4) + (4)(1) = -8$. The lengths are $\lVert \nabla L \rVert = 5$ and $\lVert d \rVert = \sqrt{17} \approx 4.123$, giving $\cos\theta = -8 / (5 \times 4.123) \approx -0.388$ ($\theta \approx 112.8^\circ$). With $\eta = 0.1$, $\Delta L \approx 0.1(-8) = -0.8$. The step goes downhill even though it is not straight opposite $\nabla L$.

<figure><svg viewBox="0 0 700 248" role="img" aria-label="Elliptical contours showing divergence along a steep axis, and angles relative to the gradient showing uphill versus downhill directions.">
<rect x="0" y="0" width="700" height="248" rx="8" fill="#181f1b"/>
<rect x="14" y="14" width="328" height="220" rx="6" fill="#212925" stroke="#46534c" stroke-width="1.2"/>
<text x="178" y="38" text-anchor="middle" font-size="15" font-weight="600" fill="#ecefe9">Steep x vs flat y contours</text>
<line x1="42" y1="130" x2="314" y2="130" stroke="#46534c" stroke-width="1"/>
<line x1="178" y1="54" x2="178" y2="202" stroke="#46534c" stroke-width="1"/>
<text x="314" y="149" text-anchor="end" font-size="15" fill="#b9c3bb">x</text>
<text x="186" y="61" font-size="15" fill="#b9c3bb">y</text>
<ellipse cx="178" cy="130" rx="18" ry="29" fill="none" stroke="#909c94" stroke-width="1.2"/>
<ellipse cx="178" cy="130" rx="40" ry="49" fill="none" stroke="#909c94" stroke-width="1.2"/>
<ellipse cx="178" cy="130" rx="70" ry="67" fill="none" stroke="#909c94" stroke-width="1.2"/>
<circle cx="178" cy="130" r="3" fill="#a4c8ea"/>
<defs>
<marker id="arrY" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M0 1 L10 5 L0 9 z" fill="#f3d67c"/>
</marker>
<marker id="arrB" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M0 1 L10 5 L0 9 z" fill="#a4c8ea"/>
</marker>
<marker id="arrG" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
<path d="M0 1 L10 5 L0 9 z" fill="#ecefe9"/>
</marker>
</defs>
<circle cx="206" cy="79" r="4.5" fill="#f3d67c"/>
<text x="216" y="79" font-size="15" fill="#ecefe9">x0</text>
<line x1="206" y1="79" x2="119" y2="99" stroke="#f3d67c" stroke-width="2.2" marker-end="url(#arrY)"/>
<circle cx="116" cy="100" r="4.5" fill="#f3d67c"/>
<text x="88" y="97" font-size="15" fill="#ecefe9">x1</text>
<line x1="116" y1="100" x2="275" y2="114" stroke="#f3d67c" stroke-width="2.2" marker-end="url(#arrY)"/>
<circle cx="278" cy="114" r="4.5" fill="#f3d67c"/>
<text x="286" y="112" font-size="15" fill="#ecefe9">x2</text>
<text x="178" y="222" text-anchor="middle" font-size="15" fill="#f3d67c">x overshoots and grows</text>
<rect x="358" y="14" width="328" height="220" rx="6" fill="#212925" stroke="#46534c" stroke-width="1.2"/>
<text x="522" y="38" text-anchor="middle" font-size="15" font-weight="600" fill="#ecefe9">Step angle vs gradient</text>
<path d="M450 124 A72 72 0 0 0 594 124 Z" fill="#a4c8ea" fill-opacity="0.16" stroke="none"/>
<line x1="406" y1="124" x2="638" y2="124" stroke="#909c94" stroke-width="1.4" stroke-dasharray="6 5"/>
<text x="410" y="116" font-size="15" fill="#b9c3bb">90°</text>
<text x="610" y="116" font-size="15" fill="#b9c3bb">90°</text>
<text x="612" y="97" text-anchor="end" font-size="15" fill="#b9c3bb">uphill</text>
<line x1="522" y1="124" x2="522" y2="62" stroke="#ecefe9" stroke-width="2.4" marker-end="url(#arrG)"/>
<text x="534" y="68" font-size="15" fill="#ecefe9">∇L (0°)</text>
<line x1="522" y1="124" x2="522" y2="188" stroke="#f3d67c" stroke-width="2.4" marker-end="url(#arrY)"/>
<text x="534" y="191" font-size="15" fill="#f3d67c">−∇L (180°)</text>
<line x1="522" y1="124" x2="574" y2="162" stroke="#a4c8ea" stroke-width="2.2" marker-end="url(#arrB)"/>
<text x="580" y="162" font-size="15" fill="#a4c8ea">125°</text>
<circle cx="522" cy="124" r="4.5" fill="#ecefe9"/>
<text x="522" y="222" text-anchor="middle" font-size="15" fill="#a4c8ea">90° to 180°: loss drops</text>
</svg><figcaption>Left: a shared learning rate that is too large for the steep $x$ axis flips sign and grows wider every step. Right: any step between $90^\circ$ and $180^\circ$ from $\nabla L$ lowers the loss for a small step size.</figcaption></figure>

### Sparse features in SGD

For a linear neuron $\hat{y}_i = \sum_j w_j x_{ij}$ with squared error $L_i = (\hat{y}_i - y_i)^2$, the weight gradient on sample $i$ is:
$$\frac{\partial L_i}{\partial w_j} = 2(\hat{y}_i - y_i)\, x_{ij}.$$
When $x_{ij} = 0$, the gradient is zero and weight $w_j$ does not update. By contrast, the bias feature is always $x_{i0} = 1$, so the bias updates on every sample with a nonzero error.

**Worked example.** In this 3-sample feature matrix, count nonzero entries per column:
$$X = \begin{bmatrix} 1 & 3 & 0 & 2 \\ 1 & 0 & 4 & 0 \\ 1 & -2 & 0 & 0 \end{bmatrix}.$$
Column $0$ (bias) has $3$ nonzeros, column $1$ has $2$, and columns $2$ and $3$ each have $1$. In one epoch of SGD (assuming nonzero errors), $w_2$ and $w_3$ tie for the fewest updates ($1$ each).

{{pyq:6406531045503}}

{{pyq:6406531425038}}

## AdaGrad and per-parameter scaling

Vanilla gradient descent forces one learning rate on every direction. If one coordinate is steep and another is flat, a safe step on the steep side barely moves the flat side. AdaGrad solves this by giving each coordinate its own running sum of past squared gradients.

For each parameter coordinate with gradient $g_t$:
$$v_t = v_{t-1} + g_t^2, \qquad \eta_{\text{eff}}^{(t)} = \frac{\eta}{\sqrt{v_t + \epsilon}}, \qquad w_{t+1} = w_t - \eta_{\text{eff}}^{(t)} g_t.$$
Here $v_0 = 0$, $\eta$ is the base learning rate, and $\epsilon$ (often $10^{-8}$) sits inside the square root to prevent division by zero.

**Worked example.** Return to $f(x, y) = \frac{1}{2}(16x^2 + 2y^2)$ at $(x_0, y_0) = (1, 2)$, with $\eta = 0.2$ and $\epsilon = 10^{-8}$.
1. Initial gradient: $g_x = 16$, $g_y = 4$.
2. Accumulators: $v_x^{(1)} = 0 + 16^2 = 256$, and $v_y^{(1)} = 0 + 4^2 = 16$.
3. Effective learning rates:
   $$\eta_x^{(1)} = \frac{0.2}{\sqrt{256 + 10^{-8}}} \approx \frac{0.2}{16} = 0.0125, \qquad \eta_y^{(1)} = \frac{0.2}{\sqrt{16 + 10^{-8}}} \approx \frac{0.2}{4} = 0.0500.$$
4. Sum: $\eta_x^{(1)} + \eta_y^{(1)} \approx 0.0625$.
5. Updated point: $x_1 = 1 - 0.0125(16) = 0.8$, and $y_1 = 2 - 0.05(4) = 1.8$.

On step 1, AdaGrad reduces the learning rate along steep $x$ by a factor of $\sqrt{256} = 16$ (equal to $|g_x|$, not $g_x^2$). Along flatter $y$, it shrinks by only $4$.

Three facts the exam loves to test about AdaGrad:
- **Monotonic decay:** because $g_t^2 \ge 0$, $v_t$ never decreases. Effective learning rates can only stay flat or shrink; they never rise again on a later gentle slope.
- **Dense vs sparse features:** dense features get frequent gradients, so $v_t$ grows quickly and their learning rate decays fast. Sparse features stay zero most of the time, so $v_t$ grows slowly and their rate decays slowly.
- **When $\epsilon = 0$:** on step 1, $g_0 / \sqrt{g_0^2} = \operatorname{sgn}(g_0) = \pm 1$, which cancels magnitude and applies a fixed shift $\pm\eta$. For $f(x, y) = 2(x^2 + y^2)$ with $\eta = 0.2$ and $\epsilon = 0$, starting at $(1, 3)$ gives $(x_2/x_0, y_2/y_0) \approx (0.6751, 0.8878)$, while starting at $(4, 4)$ gives $(0.9156, 0.9156)$. No single scaling factor $\alpha$ satisfies $(x_2, y_2) = \alpha(x_0, y_0)$.

{{pyq:6406532266898}}

## RMSProp and momentum

AdaGrad's growing sum eventually freezes training on long runs because $\eta / \sqrt{v_t + \epsilon}$ shrinks toward zero. RMSProp fixes that by forgetting old squared gradients using an exponential moving average.

### RMSProp

With decay hyperparameter $\beta \in (0, 1)$ and $v_0 = 0$:
$$v_t = \beta v_{t-1} + (1 - \beta) g_t^2, \qquad w_{t+1} = w_t - \frac{\eta_0}{\sqrt{v_t + \epsilon}} g_t.$$
Notice the split: $\beta$ weights the past average $v_{t-1}$, while $(1 - \beta)$ weights the current squared gradient $g_t^2$. Higher $\beta$ (say $0.9$) trusts history more and reacts slowly to the current step. Lower $\beta$ (say $0.1$) trusts the current gradient more.

**Worked example (RMSProp vs AdaGrad).** Take $\beta = 0.8$, $\eta_0 = 0.02$, $\epsilon = 0$, $v_0 = 0$, and gradients $g_1 = 5, g_2 = 0, g_3 = 0$.

| Step | $g_t$ | RMSProp $v_t$ | RMSProp $\eta_0 / \sqrt{v_t}$ | AdaGrad $v_t$ | AdaGrad $\eta_0 / \sqrt{v_t}$ |
| :--- | :--- | :--- | :--- | :--- | :--- |
| $1$ | $5$ | $0.8(0) + 0.2(25) = 5.0$ | $0.00894$ | $25$ | $0.00400$ |
| $2$ | $0$ | $0.8(5.0) + 0 = 4.0$ | $0.01000$ | $25$ | $0.00400$ |
| $3$ | $0$ | $0.8(4.0) + 0 = 3.2$ | $0.01118$ | $25$ | $0.00400$ |

When gradients drop to $0$, RMSProp's $v_t$ decays and its effective learning rate recovers upward. AdaGrad stays frozen at $0.00400$.

### Momentum and Nesterov acceleration

Momentum smooths the **direction** of updates by averaging past gradients $g_t$ (not squared gradients $g_t^2$). A common form for weight matrix $W_3$ in a network with layer output $h_2$ and pre-activation gradient $\nabla a_3$ is:
$$u_3^t = \beta u_3^{t-1} + (1 - \beta)\, \nabla a_3^t (h_2^t)^T, \qquad W_3^{t+1} = W_3^t - \eta u_3^t.$$
Two details show up in exams:
- **Matrix shape:** $\nabla a_3^t$ is a column vector and $(h_2^t)^T$ is a row vector, so their outer product $\nabla a_3^t (h_2^t)^T$ is a matrix equal to $\nabla W_3^t$, matching $W_3$. Thus $u_3^t$ is a matrix, not a vector or scalar.
- **Zero-init bias:** because $u_3^0 = 0$, early values are pulled toward zero and need bias correction (dividing by $1 - \beta^t$ for 1-based $t$).

Nesterov Accelerated Gradient (NAG) evaluates the gradient at a look-ahead position $\theta - \gamma v_{t-1}$ before updating velocity. Remember: momentum and NAG change the direction and velocity using one global $\eta$; they do not adapt per-parameter learning rates.

{{pyq:6406531045508}}

## Adam, bias correction and adaptive variants

Adam combines momentum (first moment $m_t$) with RMSProp's squared-gradient scaling (second moment $v_t$). Both start at $0$:
$$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2.$$
Typical defaults are $\beta_1 = 0.9$ and $\beta_2 = 0.999$. Because $m_0 = 0$ and $v_0 = 0$, early averages are shrunk heavily toward zero.

### Prerequisite: finite geometric series

For any ratio $r \ne 1$, the sum of the first $n$ powers starting at $r^0 = 1$ is:
$$\sum_{k=0}^{n-1} r^k = \frac{1 - r^n}{1 - r}.$$
Check with $r = 0.9$ and $n = 3$: $1 + 0.9 + 0.81 = 2.71$, and $(1 - 0.9^3) / (1 - 0.9) = 0.271 / 0.1 = 2.71$.

### Bias correction: watch whether $t$ starts at $0$ or $1$

Unrolling $m_t$ when $\mathbb{E}[g_\tau] = \mathbb{E}[g]$ gives $(1 - \beta_1)$ times a finite geometric series. The exponent depends on where counting starts:
- If $t$ starts at **$1$** ($t = 1, 2, \dots$), there are $t$ terms, so $\mathbb{E}[m_t] = (1 - \beta_1^t) \mathbb{E}[g]$, and:
  $$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}.$$
- If $t$ starts at **$0$** ($t = 0, 1, \dots$), there are $t + 1$ terms, so $\mathbb{E}[m_t] = (1 - \beta_1^{t+1}) \mathbb{E}[g]$, and:
  $$\hat{m}_t = \frac{m_t}{1 - \beta_1^{t+1}}, \qquad \hat{v}_t = \frac{v_t}{1 - \beta_2^{t+1}}.$$

**Worked example.** Let $\beta_1 = 0.9$, $\beta_2 = 0.999$, and constant gradient $g = 4$.
- At the first step with **0-based** $t = 0$: $m_0 = 0.1(4) = 0.4$. Dividing by $1 - 0.9^{0+1} = 0.1$ gives $\hat{m}_0 = 4.0$. Dividing by $1 - 0.9^0 = 0$ would fail.
- At the second step with **0-based** $t = 1$: $m_1 = 0.9(0.4) + 0.1(4) = 0.76$. Dividing by $1 - 0.9^{1+1} = 0.19$ gives $\hat{m}_1 = 0.76 / 0.19 = 4.0$.
- With **1-based** $t = 1$: $v_1 = 0.001(4^2) = 0.016$, and $\hat{v}_1 = 0.016 / (1 - 0.999^1) = 16.0$.

### Comparing all optimizer families

| Optimizer | Momentum | Per-param | LR rises | Key detail |
| :--- | :--- | :--- | :--- | :--- |
| SGD | No | No | N/A | One global $\eta$ |
| Momentum / NAG | Yes | No | N/A | NAG looks ahead |
| AdaGrad | No | Yes | No | $\sum g_\tau^2$ only grows |
| RMSProp | No | Yes | Yes | EMA decay $\beta$ |
| AdaDelta | No | Yes | Yes | Drops manual $\eta_0$ |
| Adam | Yes | Yes | Yes | Momentum + RMSProp + bias fix |
| AdaMax | Yes | Yes | Yes | Uses $L_\infty$ max norm |
| NAdam | Yes (NAG) | Yes | Yes | Adam + Nesterov |

{{pyq:640653614060}}

{{widget:optimizer}}

## Learning rate schedules

Even with a fixed optimizer, changing the global learning rate $\eta$ over time lets you take large steps early and settle accurately later.

### Prerequisite: floor division and zero-based indexing

Floor division $\lfloor x \rfloor$ rounds $x$ down to the largest whole number $\le x$: $\lfloor 1.9 \rfloor = 1$. With zero-based indexing, $T$ total updates are numbered $t = 0, 1, \dots, T - 1$, so the final update uses index $t = T - 1$, not $t = T$.

### Four common schedules

<figure><svg viewBox="0 0 700 256" role="img" aria-label="Four learning rate schedules plotted against update step t: step decay, exponential decay, triangular cyclic, and cosine annealing with abrupt warm restarts.">
<rect x="0" y="0" width="700" height="256" rx="8" fill="#181f1b"/>
<rect x="14" y="14" width="328" height="104" rx="6" fill="#212925" stroke="#46534c" stroke-width="1.2"/>
<text x="30" y="36" font-size="15" font-weight="600" fill="#ecefe9">Step decay</text>
<text x="326" y="36" text-anchor="end" font-size="15" fill="#b9c3bb">flat, then halve</text>
<line x1="36" y1="101" x2="322" y2="101" stroke="#909c94" stroke-width="1.2"/>
<line x1="36" y1="49" x2="36" y2="101" stroke="#909c94" stroke-width="1.2"/>
<polyline points="36,53 132,53 132,75 228,75 228,88 318,88" fill="none" stroke="#f3d67c" stroke-width="2.6"/>
<rect x="358" y="14" width="328" height="104" rx="6" fill="#212925" stroke="#46534c" stroke-width="1.2"/>
<text x="374" y="36" font-size="15" font-weight="600" fill="#ecefe9">Exponential decay</text>
<text x="670" y="36" text-anchor="end" font-size="15" fill="#b9c3bb">smooth drop</text>
<line x1="380" y1="101" x2="666" y2="101" stroke="#909c94" stroke-width="1.2"/>
<line x1="380" y1="49" x2="380" y2="101" stroke="#909c94" stroke-width="1.2"/>
<path d="M380 51 Q 430 89, 662 97" fill="none" stroke="#f3d67c" stroke-width="2.6"/>
<rect x="14" y="131" width="328" height="111" rx="6" fill="#212925" stroke="#46534c" stroke-width="1.2"/>
<text x="30" y="153" font-size="15" font-weight="600" fill="#ecefe9">Triangular cyclic</text>
<text x="326" y="153" text-anchor="end" font-size="15" fill="#b9c3bb">cycle = 2μ</text>
<line x1="36" y1="210" x2="322" y2="210" stroke="#909c94" stroke-width="1.2"/>
<line x1="36" y1="165" x2="36" y2="210" stroke="#909c94" stroke-width="1.2"/>
<polyline points="36,204 106,167 176,204 246,167 316,204" fill="none" stroke="#a4c8ea" stroke-width="2.6"/>
<text x="106" y="230" text-anchor="middle" font-size="15" fill="#b9c3bb">μ</text>
<text x="176" y="230" text-anchor="middle" font-size="15" fill="#b9c3bb">2μ</text>
<rect x="358" y="131" width="328" height="111" rx="6" fill="#212925" stroke="#46534c" stroke-width="1.2"/>
<text x="374" y="153" font-size="15" font-weight="600" fill="#ecefe9">Cosine + restarts</text>
<text x="670" y="153" text-anchor="end" font-size="15" fill="#b9c3bb">abrupt jump up</text>
<line x1="380" y1="210" x2="666" y2="210" stroke="#909c94" stroke-width="1.2"/>
<line x1="380" y1="165" x2="380" y2="210" stroke="#909c94" stroke-width="1.2"/>
<path d="M380 168 C 425 168, 475 204, 520 204" fill="none" stroke="#a4c8ea" stroke-width="2.6"/>
<line x1="520" y1="204" x2="520" y2="168" stroke="#f3d67c" stroke-width="2.2" stroke-dasharray="5 3"/>
<path d="M520 168 C 565 168, 615 204, 660 204" fill="none" stroke="#a4c8ea" stroke-width="2.6"/>
<text x="520" y="230" text-anchor="middle" font-size="15" fill="#b9c3bb">restart</text>
</svg><figcaption>Comparison of four learning rate schedules versus update count $t$. Triangular cyclic changes slope without jumping in value; cosine annealing with warm restarts jumps abruptly back to $\eta_{\max}$.</figcaption></figure>

- **Step decay:** multiplies $\eta$ by a factor $r$ after every $s$ updates: $\eta = \eta_0 \cdot r^{\lfloor T / s \rfloor}$. In validation-based step decay, you halve $\eta$ when validation error worsens or plateaus, not when it drops.
- **Exponential decay:** $\eta_t = \eta_0 \exp(-t / \tau)$, evaluated at update step $t$.
- **Triangular cyclic LR:** ramps linearly up from $\eta_{\min}$ to $\eta_{\max}$ over $\mu$ steps, then back down over $\mu$ steps. Full cycle length is $2\mu$. It hits $\eta_{\min}$ at $t = 0, 2\mu, 4\mu, \dots$ and $\eta_{\max}$ at odd multiples $\mu, 3\mu, \dots$.
- **Cosine annealing (with warm restarts) and warm start:** follows $\eta_{\min} + \frac{1}{2}(\eta_{\max} - \eta_{\min})(1 + \cos(\pi T_{\text{cur}} / T_i))$, then jumps abruptly back up to $\eta_{\max}$ after $T_i$ steps. Warm start begins at a high learning rate and decays it.

**Worked examples.**
1. *Step decay:* $\eta_0 = 0.2$, $80$ updates/epoch, halve every $120$ updates. After $2$ epochs, $T = 160$, so $k = \lfloor 160 / 120 \rfloor = 1$ and $\eta = 0.2 \times 0.5^1 = 0.1$. After $3$ epochs, $T = 240$, $k = 2$, and $\eta = 0.05$.
2. *Exponential decay:* $N = 12$, $B = 3$, $E = 2$, $\eta_t = \exp(-t / 4)$ with $t$ starting at $0$. Updates per epoch $= 12/3 = 4$; total updates $= 8$, numbered $t = 0, \dots, 7$. Final learning rate: $\eta_7 = \exp(-7/4) \approx 0.1738$ (not $\eta_8 \approx 0.1353$).
3. *Triangular cyclic:* with $\mu = 400$, $\eta_{\min} = 0.001$, and $\eta_{\max} = 0.05$, $\eta_0 = 0.001$, $\eta_{200} = 0.0255$, $\eta_{400} = 0.0500$, and $\eta_{800} = 0.001$.

{{pyq:6406531862732}}

## Do not lose marks here

- **Forgetting $\frac{1}{2}$ in partial derivatives:** for $f = \frac{1}{2}(16x^2 + 2y^2)$, $\partial f/\partial x = 16x$, not $32x$.
- **Assuming negative multiplier means divergence:** $x_{t+1} = -0.5 x_t$ converges; divergence requires $|1 - \eta a| > 1$ (like $-2.2$, not $-0.5$).
- **Confusing zigzagging weights with oscillating loss:** read contour labels at each arrowhead; loss can drop every step even while $y$ flips sign.
- **Treating AdaGrad's reduction as $g^2$ instead of $|g|$:** dividing by $\sqrt{g^2 + \epsilon}$ shrinks the rate by $|g| = 16$, not $256$ or $4$.
- **Calling RMSProp or AdaDelta momentum:** they average squared gradients $g_t^2$ to adapt step size, not raw gradients $g_t$ for velocity.
- **Using $1 - \beta_1^t$ when $t$ starts at $0$:** at $t = 0$, $1 - \beta_1^0 = 0$ divides by zero. Use $1 - \beta_1^{t+1}$.
- **Plugging $t = T$ instead of $t = T - 1$ for zero-based schedules:** $8$ updates starting from $t = 0$ end at $t = 7$ ($\exp(-7/4) \approx 0.1738$), not $t = 8$ ($0.1353$).
- **Forgetting $(1 - \beta)$ in RMSProp's first step:** with $\beta = 0.8$ and $g_1 = 5$, $v_1 = 0.2 \times 25 = 5$, not $25$.
- **Multiplying updates by candidate line-search rates or batch size:** line search tries values of $\eta$ but performs $1$ update per epoch; accumulated batch loss multiplies by iterations, not samples.

## Two-minute recap

- Total parameter updates equal $E \cdot N / B$; doubling $B$ halves updates per epoch and lowers gradient variance.
- Vanilla GD on $\frac{1}{2}(ax^2 + by^2)$ multiplies $x$ by $1 - \eta a$; it converges only when $|1 - \eta a| < 1$ ($0 < \eta < 2/a$).
- Any small step between $90^\circ$ and $180^\circ$ from $\nabla L$ lowers the loss because $\cos\theta < 0$; $180^\circ$ is steepest.
- Zero feature entries give zero weight gradient in SGD; the bias ($x_0 = 1$) updates whenever error is nonzero.
- AdaGrad sums $g_t^2$ per parameter: its effective rate shrinks by $\sqrt{v_t + \epsilon}$ and never increases again; sparse features decay slowly.
- RMSProp replaces AdaGrad's sum with an EMA $v_t = \beta v_{t-1} + (1-\beta)g_t^2$, so the effective rate can rise when gradients shrink.
- Momentum and NAG average raw gradients (no per-parameter scale); Adam combines momentum with RMSProp and needs bias correction ($1-\beta^{t+1}$ for 0-based $t$).
- Step decay uses floor division $\lfloor T / s \rfloor$, triangular cyclic has full period $2\mu$, and cosine restarts jump abruptly back up to $\eta_{\max}$.

## Key terms

- **Epoch**: One full pass over every example in the training dataset.
- **Mini-batch gradient descent**: Updating weights after averaging gradients over a subset of $B$ samples.
- **Stochastic gradient descent (SGD)**: Updating weights after every single sample, giving high gradient variance.
- **Learning rate ($\eta$)**: Scalar controlling how far each step moves along the update direction.
- **Gradient ($\nabla f$)**: Vector of partial derivatives pointing in the direction of steepest increase.
- **Contour plot**: A 2D map connecting points that share the same loss value.
- **Sparse feature**: An input column that is zero on most examples, causing rare weight updates.
- **Momentum**: Averaging past gradients to smooth update directions across steps.
- **Nesterov accelerated gradient (NAG)**: Momentum that evaluates the gradient at a look-ahead point.
- **AdaGrad**: Adaptive optimizer dividing steps by the square root of all past squared gradients summed.
- **RMSProp**: Adaptive optimizer using a decaying average of squared gradients so step sizes can recover.
- **Adam**: Optimizer combining momentum and RMSProp with zero-initialization bias correction.
- **Bias correction**: Dividing zero-initialized moving averages by $1 - \beta^t$ (or $1 - \beta^{t+1}$ for 0-based $t$).
- **AdaMax**: Adam variant replacing the $L_2$ squared-gradient norm with the $L_\infty$ max norm.
- **AdaDelta**: Adaptive optimizer replacing the manual learning rate with the RMS of past updates.
- **NAdam**: Adam variant using Nesterov look-ahead momentum.
- **Step decay**: Schedule multiplying $\eta$ by a constant after a fixed number of updates or a plateau.
- **Cosine annealing**: Schedule lowering $\eta$ along a cosine curve, with warm restarts jumping back to $\eta_{\max}$.
