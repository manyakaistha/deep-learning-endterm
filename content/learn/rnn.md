A recurrent neural network (RNN) reads a sequence one item at a time and updates a running memory vector, called the hidden state, at every step. LSTM and GRU cells replace that plain update with learned gates so memory survives longer sequences. The exam tests five practical skills: spotting sequence tasks, counting parameters, running forward passes and zero-init loss, differentiating through time, and checking whether gradients vanish or explode.

:::pre You need
- Vectors, matrix multiplication, dot products, exponents, natural logs ($\ln$), derivatives, softmax and cross-entropy: review [the maths page](learn-foundations.html) if any of these feel rusty.
- Chain rule and plain gradient descent updates ($w_{\text{new}} = w - \eta g$): see [the backprop page](learn-backprop.html) if needed.
- Element-wise product ($\odot$): multiplying two vectors of the same shape entry by entry, so $[2, 3]^T \odot [4, 5]^T = [8, 15]^T$.
- Matrix shape rule: if $M$ has shape $r \times c$ and $v$ has length $c$, then $Mv$ has length $r$.
:::

## What gets asked

Counts below cover **the 10 end-term papers from May 2024 to May 2026**.

| Pattern | Papers | Total | Per part |
| :--- | :--- | :--- | :--- |
| Toy RNN forward pass and $\partial L / \partial w$ | 2 of 10 | 14 | 1 to 3 |
| RNN parameter count (full, encoder) | 3 of 10 | 10 | 2 to 3 |
| Vanishing and exploding gradients | 1 of 10 | 8 | 2 to 3 |
| Zero-init output and loss | 2 of 10 | 7 | 2 to 3 |
| LSTM and GRU parameter counts | 2 of 10 | 7 | 2 to 3 |
| LSTM and GRU gates | 2 of 10 | 5 | 2 to 3 |
| Sequence learning tasks | 1 of 10 | 4 | 4 |
| BPTT weight update | 1 of 10 | 3 | 3 |
| Scalar or vector forward pass | 1 of 10 | 2 | 1 |
| Unrolling and step count | 1 of 10 | 2 | 2 |
| Vanilla RNN vs LSTM parameters | 1 of 10 | 2 | 2 |
| Cross-entropy loss at a step | 1 of 10 | 1 | 1 |

## Sequence tasks and unrolling in time

Think of reading a sentence while updating a scratchpad note after each word. That note is the hidden state $s_t$ (some papers write $h_t$).

An RNN fits whenever order matters in input, output, or both: next-word prediction, review sentiment, translation, stock forecasting, speech recognition, video captioning, and next-frame prediction. Static single-image tasks (edges, digits, cat/dog) belong to [CNNs](learn-cnn.html). A video is an ordered list of frames, so video tasks are sequence tasks.

<figure><svg viewBox="0 0 700 280" role="img" aria-label="An RNN unrolled across three time steps sharing weights U, W, and V">
  <defs>
    <marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#909c94"/></marker>
    <marker id="arrY" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#f3d67c"/></marker>
    <marker id="arrB" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,1 L9,5 L0,9 z" fill="#a4c8ea"/></marker>
  </defs>
  <text x="350" y="24" text-anchor="middle" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="15">Same weights U, W and V are reused at every time step</text>
  <rect x="172" y="42" width="76" height="40" rx="8" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="210" y="68" text-anchor="middle" fill="#a4c8ea" font-family="system-ui, -apple-system, sans-serif" font-size="17" font-weight="600">ŷ₁</text>
  <rect x="342" y="42" width="76" height="40" rx="8" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="380" y="68" text-anchor="middle" fill="#a4c8ea" font-family="system-ui, -apple-system, sans-serif" font-size="17" font-weight="600">ŷ₂</text>
  <rect x="512" y="42" width="76" height="40" rx="8" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="550" y="68" text-anchor="middle" fill="#a4c8ea" font-family="system-ui, -apple-system, sans-serif" font-size="17" font-weight="600">ŷ₃</text>
  <rect x="28" y="124" width="66" height="46" rx="8" fill="#212925" stroke="#46534c" stroke-width="1.5" stroke-dasharray="4 3"/>
  <text x="61" y="153" text-anchor="middle" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="17">s₀</text>
  <rect x="166" y="122" width="88" height="50" rx="10" fill="#212925" stroke="#f3d67c" stroke-width="2"/>
  <text x="210" y="153" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="18" font-weight="600">s₁</text>
  <rect x="336" y="122" width="88" height="50" rx="10" fill="#212925" stroke="#f3d67c" stroke-width="2"/>
  <text x="380" y="153" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="18" font-weight="600">s₂</text>
  <rect x="506" y="122" width="88" height="50" rx="10" fill="#212925" stroke="#f3d67c" stroke-width="2"/>
  <text x="550" y="153" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="18" font-weight="600">s₃</text>
  <rect x="172" y="214" width="76" height="40" rx="8" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="210" y="240" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="17">x₁</text>
  <rect x="342" y="214" width="76" height="40" rx="8" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="380" y="240" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="17">x₂</text>
  <rect x="512" y="214" width="76" height="40" rx="8" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="550" y="240" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="17">x₃</text>
  <line x1="94" y1="147" x2="162" y2="147" stroke="#f3d67c" stroke-width="2" marker-end="url(#arrY)"/>
  <text x="128" y="138" text-anchor="middle" fill="#f3d67c" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600">W</text>
  <line x1="254" y1="147" x2="332" y2="147" stroke="#f3d67c" stroke-width="2" marker-end="url(#arrY)"/>
  <text x="293" y="138" text-anchor="middle" fill="#f3d67c" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600">W</text>
  <line x1="424" y1="147" x2="502" y2="147" stroke="#f3d67c" stroke-width="2" marker-end="url(#arrY)"/>
  <text x="463" y="138" text-anchor="middle" fill="#f3d67c" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600">W</text>
  <line x1="594" y1="147" x2="640" y2="147" stroke="#909c94" stroke-width="1.5" stroke-dasharray="4 4"/>
  <text x="658" y="152" text-anchor="middle" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="18">...</text>
  <line x1="210" y1="214" x2="210" y2="176" stroke="#909c94" stroke-width="2" marker-end="url(#arr)"/>
  <text x="228" y="199" text-anchor="start" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600">U</text>
  <line x1="380" y1="214" x2="380" y2="176" stroke="#909c94" stroke-width="2" marker-end="url(#arr)"/>
  <text x="398" y="199" text-anchor="start" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600">U</text>
  <line x1="550" y1="214" x2="550" y2="176" stroke="#909c94" stroke-width="2" marker-end="url(#arr)"/>
  <text x="568" y="199" text-anchor="start" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600">U</text>
  <line x1="210" y1="122" x2="210" y2="86" stroke="#a4c8ea" stroke-width="2" marker-end="url(#arrB)"/>
  <text x="228" y="108" text-anchor="start" fill="#a4c8ea" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600">V</text>
  <line x1="380" y1="122" x2="380" y2="86" stroke="#a4c8ea" stroke-width="2" marker-end="url(#arrB)"/>
  <text x="398" y="108" text-anchor="start" fill="#a4c8ea" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600">V</text>
  <line x1="550" y1="122" x2="550" y2="86" stroke="#a4c8ea" stroke-width="2" marker-end="url(#arrB)"/>
  <text x="568" y="108" text-anchor="start" fill="#a4c8ea" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600">V</text>
  <text x="61" y="272" text-anchor="middle" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="15">initial</text>
  <text x="210" y="272" text-anchor="middle" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="15">t = 1</text>
  <text x="380" y="272" text-anchor="middle" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="15">t = 2</text>
  <text x="550" y="272" text-anchor="middle" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="15">t = 3</text>
</svg><figcaption>Unrolling an RNN for three steps draws three copies of the same cell. Only one set of weights $U$, $W$ and $V$ exists in memory.</figcaption></figure>

### One-hot vectors and counting time steps

A one-hot vector marks one symbol from a vocabulary of size $n$ with a single $1$ and $n - 1$ zeros: in `{a, b, c, d}`, `c` is $[0, 0, 1, 0]^T$.

Reading $T$ inputs (or generating $T$ symbols with no end-of-sequence token) computes $s_1, \dots, s_T$: exactly $T$ updates. Do not count the fixed initial state $s_0$. Training with BPTT for 200 iterations on a 10-word sentence sums all 10 step gradients first and updates $W$ **200 times**, once per iteration.

{{pyq:6406532124757}}

{{pyq:6406532124763}}

## Counting parameters in a vanilla RNN

Unrolling an RNN draws one cell per time step, but those cells reuse the same matrices and biases (**parameter sharing**). The sequence length $T$ never changes the parameter count.

At each step $t$, a vanilla RNN computes:
$$s_t = f(U x_t + W s_{t-1} + b), \qquad \hat{y}_t = O(V s_t + c)$$
Here $x_t \in \mathbb{R}^n$ is the input, $s_t, s_{t-1} \in \mathbb{R}^d$ are the hidden states, $\hat{y}_t \in \mathbb{R}^k$ is the output, $f$ is an activation ($\tanh$ or sigmoid $\sigma$), and $O$ is usually softmax. Activation functions have zero trainable parameters.

Match matrix shapes to the vector equations:
- $U \in \mathbb{R}^{d \times n}$ has $d \times n$ entries.
- $W \in \mathbb{R}^{d \times d}$ has $d \times d$ entries.
- $b \in \mathbb{R}^d$ has $d$ entries (omit if no bias).
- $V \in \mathbb{R}^{k \times d}$ has $k \times d$ entries.
- $c \in \mathbb{R}^k$ has $k$ entries (omit if no bias).

**Worked example (full RNN).** Suppose $n = 6$, $d = 4$, $k = 3$, biases are included, and $T = 12$:
- Hidden equation: $U$ has $4 \times 6 = 24$, $W$ has $4 \times 4 = 16$, $b$ has $4$. Subtotal $= 44$.
- Output equation: $V$ has $3 \times 4 = 12$, $c$ has $3$. Subtotal $= 15$.
- Total $= 44 + 15 = 59$. Ignore $T = 12$.

**Worked example (encoder-only RNN).** For an encoder in [seq2seq](learn-seq2seq.html) with embedding size $d_e = 9$, hidden size $d_h = 5$, vocabulary $20$, no biases, and given embeddings, count only $U$ and $W$: $5 \times 9 + 5 \times 5 = 70$. Ignore vocabulary size $20$.

{{pyq:6406532124762}}

## Forward pass and loss at each time step

A forward pass applies the hidden and output equations from $t = 1$ to $t = T$, carrying each new state $s_t$ into the next step.

### Sigmoid, tanh, softmax and natural log

These four functions appear in almost every numerical RNN question:
- Sigmoid: $\sigma(z) = \frac{1}{1 + e^{-z}}$. Memorize $\sigma(0) = 0.5$. With logs, the minus signs cancel: $\sigma(-\ln 4) = \frac{1}{1 + e^{\ln 4}} = \frac{1}{1 + 4} = 0.2$.
- Hyperbolic tangent: $\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}$. Note $\tanh(0) = 0$ and $\tanh(0.5) \approx 0.4621$.
- Softmax turns a vector of raw scores (logits) $z$ into probabilities summing to $1$: $O(z)_j = \frac{e^{z_j}}{\sum_m e^{z_m}}$.
- Cross-entropy loss with a one-hot true label $y$ uses the **natural logarithm** $\ln$ (base $e$): $L = -\sum_j y_j \ln(\hat{y}_j) = -\ln(\hat{y}_{\text{true}})$. For example, $-\ln(1/4) = \ln 4 \approx 1.3863$.

**Worked example.** Let a scalar RNN ignore biases, with $x_1 = 1.0$, $x_2 = 0.5$, $s_0 = 0.0$, $U = 0.8$, $W = 0.5$, $V = [1.0, -1.0]^T$, hidden activation $\sigma$, and output activation softmax. Find $o_1$, $o_2$, and the cross-entropy loss at $t = 2$ for target $y_2 = [0, 1]^T$.

1. Step $t = 1$: $a_1 = U x_1 + W s_0 = 0.8(1.0) + 0.5(0.0) = 0.8$. Then $s_1 = \sigma(0.8) \approx 0.6900$.
2. Output at $t = 1$: $z_1 = V s_1 = [0.6900, -0.6900]^T$. Exponentiate: $e^{0.6900} \approx 1.9937$ and $e^{-0.6900} \approx 0.5016$, sum $\approx 2.4953$. So $o_1 \approx [0.7990, 0.2010]^T$.
3. Step $t = 2$: carry $s_1$ forward. $a_2 = 0.8(0.5) + 0.5(0.6900) = 0.4 + 0.3450 = 0.7450$. Then $s_2 = \sigma(0.7450) \approx 0.6781$.
4. Output at $t = 2$: $z_2 = [0.6781, -0.6781]^T$. Exponentiate: $e^{0.6781} \approx 1.9701$, $e^{-0.6781} \approx 0.5076$, sum $\approx 2.4777$. So $o_2 \approx [0.7951, 0.2049]^T$.
5. Loss at $t = 2$: target $y_2$ picks the second entry, so $L_2 = -\ln(0.2049) \approx 1.5852 \approx 1.59$. (Full precision gives $1.5854$, which also rounds to $1.59$.)

:::note Truncate vs round
Older exam problems sometimes say "consider only the first two decimal places of any number". That means **truncate toward zero**, not round: $\tanh(0.52) = 0.4777$ becomes $0.47$, not $0.48$.
:::

{{pyq:6406531862741}}

## Zero-initialized RNNs and cross-entropy loss

If every weight matrix and bias vector is initialized to zero ($U = 0, W = 0, V = 0, b = 0, c = 0$), every matrix product gives zero regardless of the input sequence.

Trace what happens with $k$ output classes and sigmoid hidden units:
1. Hidden state: $s_t = \sigma(0) = [0.5, \dots, 0.5]^T$. It is nonzero, because $\sigma(0) = 0.5$.
2. Output logits: $z_t = V s_t + c = 0 \cdot s_t + 0 = [0, \dots, 0]^T$. Multiplying by $V = 0$ wipes out the hidden state.
3. Softmax output: every entry is $\frac{e^0}{\sum_{j=1}^k e^0} = \frac{1}{k}$.
4. Single-step cross-entropy loss for any one-hot true label: $\ell_t = -\ln(1/k) = \ln k$.
5. Total loss summed over $T$ time steps: $L_{\text{total}} = T \ln k$.

**Worked example.** With $k = 4$ classes, all parameters zero, and $T = 6$ steps, every step predicts $[0.25, 0.25, 0.25, 0.25]^T$. One step gives $\ell_t = -\ln(0.25) = \ln 4 \approx 1.386294$. Total: $6 \times 1.386294 = 8.317766 \approx 8.32$. (Rounding to $1.39$ early gives $8.34$.)

For a zero-initialized GRU with $k$ classes, every gate is $\sigma(0) = 0.5$, the candidate is $\tanh(0) = 0$, the hidden state stays $0$, logits are $0$, and softmax returns $[1/k, \dots, 1/k]^T$. (If an older MCQ omits writing softmax, options summing to $1$ imply it.)

{{pyq:6406531045518}}

## Backpropagation through time (BPTT)

Because the same recurrent weight $w$ is reused at every time step, changing $w$ affects the final loss along two paths: directly at the last step, and indirectly through earlier hidden states. BPTT applies the chain rule across all unrolled steps and adds those paths together.

### Product rule and sigmoid derivative

For a sigmoid unit $s = \sigma(z)$, its derivative is $\sigma'(z) = s(1 - s)$. At $s = 0.5$, that peaks at $0.25$.

In a 2-step scalar RNN with $z_1 = w s_0 + u x_1$, $s_1 = \sigma(z_1)$, $z_2 = w s_1 + u x_2$, $s_2 = \sigma(z_2)$, linear output $\hat{y} = v s_2$, and loss $L = \frac{1}{2}(\hat{y} - y)^2$, apply the chain rule and product rule to $w s_1$:
$$\frac{\partial L}{\partial w} = (\hat{y} - y) \cdot v \cdot s_2(1 - s_2) \cdot \left(s_1 + w \frac{\partial s_1}{\partial w}\right)$$
where $\frac{\partial s_1}{\partial w} = s_1(1 - s_1) s_0$. Notice the indirect term vanishes when $s_0 = 0$, but stays nonzero whenever $s_0 \neq 0$.

**Worked example.** Let $w = 0.5$, $u = 1$, $v = 3$, $s_0 = 0$, $x_1 = -\ln 4$, $x_2 = 0.1$, and $y = 0$. Find $\frac{\partial L}{\partial w}$ and update $w$ with learning rate $\eta = 0.2$.

1. Forward pass: $z_1 = 0.5(0) + 1(-\ln 4) = -\ln 4$, so $s_1 = \sigma(-\ln 4) = 0.2$.
2. Step 2: $z_2 = 0.5(0.2) + 1(0.1) = 0.2$, so $s_2 = \sigma(0.2) \approx 0.549834$.
3. Output: $\hat{y} = 3(0.549834) \approx 1.649502$. (Output is linear, so do not apply sigmoid.)
4. Outer derivatives: $\frac{\partial L}{\partial \hat{y}} = 1.649502 - 0 = 1.649502$, $\frac{\partial \hat{y}}{\partial s_2} = 3$, and $\frac{\partial s_2}{\partial z_2} = 0.549834(1 - 0.549834) \approx 0.247517$.
5. Inner derivative: since $s_0 = 0$, $\frac{\partial s_1}{\partial w} = 0$, so $\frac{\partial z_2}{\partial w} = s_1 + 0 = 0.2$.
6. Multiply: $\frac{\partial L}{\partial w} = 1.649502 \times 3 \times 0.247517 \times 0.2 \approx 0.244967$.
7. Gradient descent update: $w_{\text{new}} = w - \eta \frac{\partial L}{\partial w} = 0.5 - 0.2(0.244967) \approx 0.451$.

By contrast, if $s_0$ were $0.5$ instead of $0$, the indirect term $w \frac{\partial s_1}{\partial w} \approx 0.045988$ would add to $s_1 \approx 0.243001$ to give $\frac{\partial z_2}{\partial w} \approx 0.288989$.

For a softmax output $o = O(V s_2)$ with cross-entropy loss and true one-hot label $y$, the logit gradient simplifies to $\nabla_z L = o - y$, and the output-weight gradient is the outer product $\nabla_V L = (o - y) s_2^T$.

{{pyq:6406531425489}}

## Vanishing and exploding gradients

Multiplying a number by itself many times drives extreme behavior: $0.5^{20} \approx 0.000001$, while $1.25^{20} \approx 86.7$. In an RNN with $a_j = W s_{j-1}$ and $s_j = \sigma(a_j)$, the one-step Jacobian (matrix of partial derivatives) is:
$$J_j = \frac{\partial s_j}{\partial s_{j-1}} = \operatorname{diag}(\sigma'(a_j)) W$$
To relate a later state $s_T$ back to an earlier state $s_1$, BPTT multiplies $T - 1$ Jacobians:
$$\frac{\partial s_T}{\partial s_1} = \prod_{j=2}^{T} J_j$$
When every step shares the same diagonal $W = \operatorname{diag}(\lambda, \lambda)$ and constant slope $\sigma'(a_{j,i}) = g$, the product simplifies to $\operatorname{diag}\bigl((g\lambda)^{T-1}, (g\lambda)^{T-1}\bigr)$. Whether gradients vanish or explode depends on the **product** $g\lambda$, not on $g < 1$ alone or the sign of $\lambda$:
- If $|g\lambda| < 1$, gradients shrink toward $0$ (**vanishing gradients**, causing short-term memory).
- If $|g\lambda| > 1$, gradients grow without bound (**exploding gradients**, causing unstable updates and `NaN`).

**Worked example.** Assume a $2$-unit hidden state, constant $\sigma'(a_{j,i}) = 0.25$ at every step, and compare $\frac{\partial s_5}{\partial s_1}$. There are $5 - 1 = 4$ transitions, not $5$.
- Case 1 ($W = \operatorname{diag}(2, 2)$): $J = \operatorname{diag}(0.25 \times 2, 0.25 \times 2) = \operatorname{diag}(0.5, 0.5)$. Then $J^4 = \operatorname{diag}(0.5^4, 0.5^4) = \operatorname{diag}(0.0625, 0.0625)$. Sum of diagonal entries (trace) $= 0.125$. Since $0.5 < 1$, gradients vanish.
- Case 2 ($W = \operatorname{diag}(5, 5)$): $J = \operatorname{diag}(0.25 \times 5, 0.25 \times 5) = \operatorname{diag}(1.25, 1.25)$. Then $J^4 = \operatorname{diag}(1.25^4, 1.25^4) \approx \operatorname{diag}(2.4414, 2.4414)$. Trace $\approx 4.88$. Since $1.25 > 1$, gradients explode.

Notice also: if an exam prompt explicitly tells you to assume a constant slope (even one larger than the real sigmoid maximum of $0.25$), plug in the prompt's stated value.

What actually fixes each problem:
- **Gradient clipping** caps gradients above a threshold. It fixes **exploding** gradients, never vanishing ones.
- **Careful initialization** keeps activations out of flat saturated regions where slopes near zero stall training.
- **LSTM and GRU gates** create additive state paths to fight **vanishing** gradients (short-term memory).
- **ReLU alone** does not solve vanishing gradients in a vanilla RNN, because repeated multiplication by $W$ can still shrink gradients toward $0$, and negative pre-activations have slope $0$.

Vanilla RNNs can also be stacked into multiple hidden layers (deep RNNs).

{{pyq:640653821485}}

## LSTM and GRU: gates and parameter counts

A vanilla RNN overwrites its entire hidden state at every step. A **Long Short-Term Memory (LSTM)** cell adds a separate long-term memory track called the cell state $c_t$ (some papers write $s_t$) and uses three sigmoid gates ($f_t, i_t, o_t$) with values in $[0, 1]$ to control what to drop, what to add, and what to expose. A **Gated Recurrent Unit (GRU)** simplifies that design: it merges the cell and hidden states into one vector $h_t$, drops the separate output gate, and combines the **forget and input** gates into one **update gate** $z_t$.

<figure><svg viewBox="0 0 700 320" role="img" aria-label="Comparison of LSTM cell with two state tracks and three gates versus GRU cell with one state track and two gates">
  <rect x="14" y="14" width="330" height="292" rx="12" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="179" y="43" text-anchor="middle" fill="#f3d67c" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">LSTM: 2 states, 3 gates (4 blocks)</text>
  <line x1="30" y1="84" x2="328" y2="84" stroke="#f3d67c" stroke-width="3"/>
  <text x="34" y="72" text-anchor="start" fill="#f3d67c" font-family="system-ui, -apple-system, sans-serif" font-size="15">cₜ₋₁</text>
  <text x="324" y="72" text-anchor="end" fill="#f3d67c" font-family="system-ui, -apple-system, sans-serif" font-size="15">cₜ</text>
  <circle cx="88" cy="84" r="13" fill="#171d1a" stroke="#f3d67c" stroke-width="2"/>
  <text x="88" y="90" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="16">×</text>
  <circle cx="188" cy="84" r="13" fill="#171d1a" stroke="#f3d67c" stroke-width="2"/>
  <text x="188" y="90" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="16">+</text>
  <circle cx="188" cy="134" r="12" fill="#171d1a" stroke="#a4c8ea" stroke-width="1.5"/>
  <text x="188" y="139" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="15">×</text>
  <circle cx="294" cy="134" r="12" fill="#171d1a" stroke="#a4c8ea" stroke-width="1.5"/>
  <text x="294" y="139" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="15">×</text>
  <line x1="68" y1="172" x2="84" y2="97" stroke="#909c94" stroke-width="1.5"/>
  <line x1="145" y1="172" x2="179" y2="143" stroke="#909c94" stroke-width="1.5"/>
  <line x1="221" y1="172" x2="196" y2="143" stroke="#909c94" stroke-width="1.5"/>
  <line x1="188" y1="122" x2="188" y2="97" stroke="#909c94" stroke-width="1.5"/>
  <line x1="262" y1="84" x2="262" y2="134" stroke="#f3d67c" stroke-width="1.5"/>
  <line x1="262" y1="134" x2="282" y2="134" stroke="#909c94" stroke-width="1.5"/>
  <line x1="294" y1="172" x2="294" y2="146" stroke="#909c94" stroke-width="1.5"/>
  <line x1="306" y1="134" x2="328" y2="134" stroke="#a4c8ea" stroke-width="2.5"/>
  <text x="322" y="122" text-anchor="end" fill="#a4c8ea" font-family="system-ui, -apple-system, sans-serif" font-size="15">hₜ</text>
  <rect x="34" y="172" width="66" height="52" rx="7" fill="#171d1a" stroke="#a4c8ea" stroke-width="1.5"/>
  <text x="67" y="194" text-anchor="middle" fill="#a4c8ea" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">fₜ</text>
  <text x="67" y="214" text-anchor="middle" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="15">σ</text>
  <rect x="110" y="172" width="66" height="52" rx="7" fill="#171d1a" stroke="#a4c8ea" stroke-width="1.5"/>
  <text x="143" y="194" text-anchor="middle" fill="#a4c8ea" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">iₜ</text>
  <text x="143" y="214" text-anchor="middle" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="15">σ</text>
  <rect x="186" y="172" width="66" height="52" rx="7" fill="#171d1a" stroke="#909c94" stroke-width="1.5"/>
  <text x="219" y="194" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">c̃ₜ</text>
  <text x="219" y="214" text-anchor="middle" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="15">tanh</text>
  <rect x="262" y="172" width="66" height="52" rx="7" fill="#171d1a" stroke="#a4c8ea" stroke-width="1.5"/>
  <text x="295" y="194" text-anchor="middle" fill="#a4c8ea" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">oₜ</text>
  <text x="295" y="214" text-anchor="middle" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="15">σ</text>
  <text x="179" y="254" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="15">Separate cell cₜ and hidden hₜ</text>
  <text x="179" y="280" text-anchor="middle" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="15">8 weight matrices (U, W per block)</text>
  <rect x="356" y="14" width="330" height="292" rx="12" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="521" y="43" text-anchor="middle" fill="#a4c8ea" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">GRU: 1 state, 2 gates (3 blocks)</text>
  <line x1="372" y1="84" x2="670" y2="84" stroke="#a4c8ea" stroke-width="3"/>
  <text x="376" y="72" text-anchor="start" fill="#a4c8ea" font-family="system-ui, -apple-system, sans-serif" font-size="15">hₜ₋₁</text>
  <text x="666" y="72" text-anchor="end" fill="#a4c8ea" font-family="system-ui, -apple-system, sans-serif" font-size="15">hₜ</text>
  <circle cx="448" cy="84" r="13" fill="#171d1a" stroke="#a4c8ea" stroke-width="2"/>
  <text x="448" y="90" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="16">×</text>
  <circle cx="592" cy="84" r="13" fill="#171d1a" stroke="#a4c8ea" stroke-width="2"/>
  <text x="592" y="90" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="16">+</text>
  <circle cx="592" cy="134" r="12" fill="#171d1a" stroke="#f3d67c" stroke-width="1.5"/>
  <text x="592" y="139" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="15">×</text>
  <line x1="428" y1="172" x2="444" y2="97" stroke="#909c94" stroke-width="1.5"/>
  <text x="424" y="135" text-anchor="end" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="15">1−zₜ</text>
  <polyline points="452,172 452,134 580,134" fill="none" stroke="#f3d67c" stroke-width="1.5" stroke-dasharray="4 3"/>
  <text x="516" y="124" text-anchor="middle" fill="#f3d67c" font-family="system-ui, -apple-system, sans-serif" font-size="15">zₜ</text>
  <line x1="592" y1="122" x2="592" y2="97" stroke="#909c94" stroke-width="1.5"/>
  <line x1="612" y1="172" x2="597" y2="144" stroke="#909c94" stroke-width="1.5"/>
  <line x1="556" y1="198" x2="578" y2="198" stroke="#909c94" stroke-width="1.5"/>
  <rect x="386" y="172" width="76" height="52" rx="7" fill="#171d1a" stroke="#f3d67c" stroke-width="1.5"/>
  <text x="424" y="194" text-anchor="middle" fill="#f3d67c" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">zₜ</text>
  <text x="424" y="214" text-anchor="middle" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="15">σ</text>
  <rect x="480" y="172" width="76" height="52" rx="7" fill="#171d1a" stroke="#f3d67c" stroke-width="1.5"/>
  <text x="518" y="194" text-anchor="middle" fill="#f3d67c" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">rₜ</text>
  <text x="518" y="214" text-anchor="middle" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="15">σ</text>
  <rect x="578" y="172" width="76" height="52" rx="7" fill="#171d1a" stroke="#909c94" stroke-width="1.5"/>
  <text x="616" y="194" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="16" font-weight="600">h̃ₜ</text>
  <text x="616" y="214" text-anchor="middle" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="15">tanh</text>
  <text x="521" y="254" text-anchor="middle" fill="#ecefe9" font-family="system-ui, -apple-system, sans-serif" font-size="15">zₜ merges forget and input gates</text>
  <text x="521" y="280" text-anchor="middle" fill="#b9c3bb" font-family="system-ui, -apple-system, sans-serif" font-size="15">6 weight matrices (U, W per block)</text>
</svg><figcaption>LSTM keeps a separate cell state $c_t$ updated additively, which lets gradients flow when $f_t$ is close to $1$. GRU merges cell and hidden states into $h_t$ and replaces the forget and input gates with $z_t$.</figcaption></figure>

In the LSTM update $c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$, the derivative $\frac{\partial c_t}{\partial c_{t-1}} = f_t$ passes backward cleanly whenever $f_t \approx 1$. In the GRU update $h_t = (1 - z_t) \odot h_{t-1} + z_t \odot \tilde{h}_t$, the single update gate $z_t$ plays both roles ($i_t$ and $1 - f_t$), and the reset gate $r_t$ scales $h_{t-1}$ inside the candidate $\tilde{h}_t$. Gates mainly mitigate **vanishing** gradients; both LSTMs and GRUs still need gradient clipping to prevent exploding gradients.

| Property | Vanilla RNN | GRU | LSTM |
| :--- | :--- | :--- | :--- |
| State vectors | $h_t$ (1) | $h_t$ (1) | $c_t, h_t$ (2) |
| Gates | None | Update $z_t$, reset $r_t$ (2) | Forget $f_t$, input $i_t$, output $o_t$ (3) |
| Learned blocks ($Wx_t + Uh_{t-1} + b$) | 1 | 3 | 4 (3 gates + candidate $\tilde{c}_t$) |
| Separate weight matrices ($W, U$) | 2 | 6 | 8 |
| Recurrent parameters | $d(n + d + b)$ | $3d(n + d + b)$ | $4d(n + d + b)$ |

Here $n$ is input size, $d$ is state size, and $b = 1$ if biases are included ($0$ otherwise). Add the output layer $k(d + b)$ separately when one exists. Because an LSTM has 4 blocks instead of 1, it always has more trainable parameters than a vanilla RNN of the same dimensions. Because a GRU has 3 blocks instead of 4, it typically converges faster than an LSTM.

**Worked example.** Let $n = 5$, $d = 3$, $k = 4$, biases included, and $T = 9$.
- One block $= 3 \times 5 + 3 \times 3 + 3 = 15 + 9 + 3 = 27$.
- Output layer $= 4 \times 3 + 4 = 16$.
- Vanilla RNN $= 1 \times 27 + 16 = 43$.
- GRU $= 3 \times 27 + 16 = 97$.
- LSTM $= 4 \times 27 + 16 = 124$.
Ignore $T = 9$ for all three.

:::key Weight matrix count phrasing
If an exam asks how many weight matrices an LSTM and GRU learn, the standard separate-matrix notation ($W x_t + U h_{t-1} + b$) gives **8 and 6** respectively (two matrices per block). Concatenating $[h_{t-1}, x_t]$ writes the same scalar parameters as 4 and 3 combined matrices.
:::

{{pyq:6406531862731}}

{{pyq:6406531859440}}

{{widget:recurrent}}

## Do not lose marks here

- **Multiplying parameters by $T$**: wrong is $T \times 33$; right is $33$ (weights are shared).
- **Counting $s_0$ or an unasked EOS**: 5-char password with no EOS takes 5 updates, not 6.
- **Counting BPTT updates per token**: 200 iterations on a 10-word sentence updates $W$ 200 times, not 2000.
- **Adding vocab layers to an encoder RNN**: given embeddings and no output layer means count only $U$ and $W$.
- **Mixing up zero values**: $\sigma(0) = 0.5$, $\tanh(0) = 0$, $k$-class softmax of zeros is $1/k$.
- **Using $\log_2$ or early rounding**: cross-entropy uses $\ln$; $6 \ln 4 = 8.32$, not $8.34$ and not $12$.
- **Dropping the SGD minus sign**: $w_{\text{new}} = w - \eta g$.
- **Counting $T$ Jacobians from $s_1$ to $s_T$**: there are $T - 1$ steps ($s_1 \to s_5$ is 4, not 5).
- **Checking $\sigma' < 1$ alone**: judge vanishing vs exploding by $|g W_{ii}|$.
- **Claiming clipping fixes vanishing gradients**: clipping fixes exploding only; gates fight vanishing.
- **Swapping GRU's combined gates**: GRU combines **forget + input = update**, not output + forget.
- **Forgetting LSTM's candidate state**: 4 blocks (input, forget, output, candidate $\tilde{c}_t$), not 3.

## Two-minute recap

- Unrolling repeats one shared cell $T$ times; $s_0$ is fixed and does not count as a step.
- Vanilla RNN parameters: $d(n + d + b) + k(d + b)$. Never multiply by $T$.
- Encoder-only RNN with pre-given embeddings and no bias: $d_h d_e + d_h^2$; ignore vocabulary size.
- Forward pass carries $s_t$ into $s_{t+1}$; softmax turns logits $Vs_t + c$ into probabilities; cross-entropy is $-\ln(\hat{y}_{\text{true}})$.
- All-zero weights and biases give $s_t = 0.5$ (sigmoid), zero logits, uniform softmax $1/k$, and total loss $T \ln k$ over $T$ steps.
- BPTT adds direct and indirect paths through $w$ and updates $W$ once per training iteration with $W \leftarrow W - \eta g$.
- Between $s_1$ and $s_T$ there are $T - 1$ Jacobians $J = \operatorname{diag}(\sigma'(a)) W$; gradients vanish if $|g\lambda| < 1$ and explode if $|g\lambda| > 1$.
- LSTM has 2 states, 3 gates, 4 blocks (8 separate matrices); GRU has 1 state, 2 gates (update merges forget and input), 3 blocks (6 separate matrices).

## Key terms

- **Hidden state**: The running vector $s_t$ (or $h_t$) that carries memory from earlier time steps into step $t$.
- **Parameter sharing**: Reusing the exact same weight matrices $U, W, V$ and biases at every time step of an RNN.
- **Unrolling**: Drawing an RNN as a chain of $T$ step-by-step copies of the same cell to trace forward and backward flow.
- **One-hot vector**: A binary vector with a single $1$ at the active symbol's index and $0$ everywhere else.
- **Cross-entropy loss**: The negative natural log of the predicted probability assigned to the true class, $-\ln(\hat{y}_{\text{true}})$.
- **Logit**: A raw unnormalized score vector (such as $Vs_t + c$) produced right before softmax converts it into probabilities.
- **Backpropagation through time (BPTT)**: Applying the chain rule backward across all unrolled time steps and summing gradient contributions for each shared weight.
- **Jacobian**: The matrix of partial derivatives $\partial s_j / \partial s_{j-1} = \operatorname{diag}(\sigma'(a_j)) W$ linking consecutive hidden states.
- **Vanishing gradient**: Exponential shrinking of gradients toward $0$ across many steps when repeated Jacobian factors stay below $1$.
- **Exploding gradient**: Exponential growth of gradients across many steps when repeated Jacobian factors exceed $1$, causing unstable updates.
- **Gradient clipping**: Capping gradient magnitude above a threshold to control exploding gradients without fixing vanishing gradients.
- **LSTM**: A gated recurrent cell with separate cell state $c_t$ and hidden state $h_t$, three gates (forget, input, output), and four learned blocks.
- **GRU**: A simplified gated cell that merges cell and hidden states into $h_t$ and combines forget and input gates into one update gate $z_t$.
- **Update gate**: The single sigmoid gate $z_t$ in a GRU that balances keeping $h_{t-1}$ (via $1 - z_t$) against adding the candidate $\tilde{h}_t$ (via $z_t$).
- **Reset gate**: The sigmoid gate $r_t$ in a GRU that controls how much of the previous hidden state enters the candidate state $\tilde{h}_t$.
