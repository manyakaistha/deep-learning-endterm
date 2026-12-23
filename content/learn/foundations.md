This page covers the maths that every deep learning exam paper builds on, from multiplying two tables of numbers to taking one gradient descent step. Read it once if you remember basic Python and have forgotten most school maths, or open only the section you need while studying a topic page. Each section builds strictly on earlier ones and ends with the exact place the end term uses it.

:::pre You need
You only need school arithmetic (add, subtract, multiply, divide, powers) and basic Python lists and loops. Everything else is defined here at first use.
:::

## Vectors, dot product and shapes

A vector is an ordered list of numbers, like a Python list. Deep learning usually writes a vector as a vertical column of $n$ numbers, called a column vector. A matrix is a rectangular grid of numbers, like a list of lists in Python. The **shape** of a matrix is always written as $\text{rows} \times \text{columns}$.

For two vectors $u$ and $v$ of the same length $n$, the **dot product** multiplies matching entries and adds the results into one number:

$$u \cdot v = u^T v = \sum_{i=1}^{n} u_i v_i = u_1 v_1 + u_2 v_2 + \cdots + u_n v_n$$

The **transpose** $A^T$ flips a matrix across its main diagonal, turning every row into a column. If $A$ has shape $m \times n$, then $A^T$ has shape $n \times m$. Writing $u^T$ turns a column vector of shape $n \times 1$ into a row vector of shape $1 \times n$.

Two matrices $A$ and $B$ can multiply in the order $A B$ only when their **inner sizes match**. If $A$ is $m \times k$ and $B$ is $k \times p$, the product $A B$ is valid and has shape $m \times p$. Order matters: $A B$ can be valid while $B A$ is not.

**Worked example.** Let

$$u = \begin{bmatrix} 2 \\ -1 \\ 3 \end{bmatrix}, \qquad v = \begin{bmatrix} 4 \\ 0 \\ -2 \end{bmatrix}, \qquad A = \begin{bmatrix} 1 & 4 & -2 \\ 0 & 3 & 5 \end{bmatrix}.$$

The dot product is:

$$u \cdot v = (2)(4) + (-1)(0) + (3)(-2) = 8 + 0 - 6 = 2.$$

Matrix $A$ has 2 rows and 3 columns, so its shape is $2 \times 3$. Its transpose flips rows into columns and has shape $3 \times 2$:

$$A^T = \begin{bmatrix} 1 & 0 \\ 4 & 3 \\ -2 & 5 \end{bmatrix}.$$

Now check shapes for multiplying $A$ with another matrix. If $C$ has shape $3 \times 4$, then $A C$ is $(2 \times 3)(3 \times 4)$, so the inner sizes both equal $3$ and the output has shape $2 \times 4$. Computing $A A$ as $(2 \times 3)(2 \times 3)$ fails because $3 \neq 2$. Computing $A A^T$ as $(2 \times 3)(3 \times 2)$ succeeds and gives shape $2 \times 2$.

**Where the exam uses it:** Word similarity and attention scores are dot products, and checking $Q K^T$ shapes appears in [Self-attention and Transformers](learn-transformers.html) and [Word embeddings](learn-embeddings.html).

## Matrix multiplication by hand

Matrix multiplication repeats the dot product from the previous section. To multiply $W$ (shape $m \times k$) by a column vector $x$ (shape $k \times 1$), take the dot product of each row of $W$ with $x$. The result is a column vector of length $m$.

To multiply two matrices $A$ (shape $m \times k$) and $B$ (shape $k \times p$), entry $(i, j)$ of the output is the dot product of row $i$ of $A$ with column $j$ of $B$.

<figure><svg viewBox="0 0 700 185" role="img" aria-label="Matrix multiplication shape rule: (2 by 3) times (3 by 4) equals (2 by 4), where inner dimensions match and outer dimensions form the output shape"><rect x="30" y="34" width="160" height="72" rx="8" fill="#212925" stroke="#46534c" stroke-width="2"/><text x="110" y="64" text-anchor="middle" fill="#ecefe9" font-size="18" font-weight="600">Matrix A</text><text x="110" y="90" text-anchor="middle" font-size="18"><tspan fill="#a4c8ea" font-weight="700">2</tspan><tspan fill="#b9c3bb"> &#215; </tspan><tspan fill="#f3d67c" font-weight="700">3</tspan></text><text x="218" y="76" text-anchor="middle" fill="#909c94" font-size="22" font-weight="600">&#215;</text><rect x="246" y="34" width="160" height="72" rx="8" fill="#212925" stroke="#46534c" stroke-width="2"/><text x="326" y="64" text-anchor="middle" fill="#ecefe9" font-size="18" font-weight="600">Matrix B</text><text x="326" y="90" text-anchor="middle" font-size="18"><tspan fill="#f3d67c" font-weight="700">3</tspan><tspan fill="#b9c3bb"> &#215; </tspan><tspan fill="#a4c8ea" font-weight="700">4</tspan></text><text x="440" y="76" text-anchor="middle" fill="#909c94" font-size="22" font-weight="600">=</text><rect x="474" y="34" width="196" height="72" rx="8" fill="#212925" stroke="#a4c8ea" stroke-width="2"/><text x="572" y="64" text-anchor="middle" fill="#ecefe9" font-size="18" font-weight="600">Output A &#215; B</text><text x="572" y="90" text-anchor="middle" font-size="18"><tspan fill="#a4c8ea" font-weight="700">2</tspan><tspan fill="#b9c3bb"> &#215; </tspan><tspan fill="#a4c8ea" font-weight="700">4</tspan></text><path d="M 129 106 L 129 130 L 307 130 L 307 106" fill="none" stroke="#f3d67c" stroke-width="2"/><text x="218" y="152" text-anchor="middle" fill="#f3d67c" font-size="15">Inner sizes must match (3 = 3)</text><text x="572" y="152" text-anchor="middle" fill="#a4c8ea" font-size="15">Outer sizes give the output</text></svg><figcaption>Matrix multiplication checks the inner numbers first, then keeps the outer numbers as the output shape.</figcaption></figure>

Think of `A @ B` in NumPy as a double loop: for each row of `A`, walk across every column of `B` and compute one dot product.

**Worked example (matrix times vector).** Let

$$W = \begin{bmatrix} 1 & -2 & 3 \\ 0 & 4 & -1 \end{bmatrix}, \qquad x = \begin{bmatrix} 2 \\ 1 \\ 3 \end{bmatrix}.$$

Shapes are $(2 \times 3)(3 \times 1) = (2 \times 1)$. Compute one dot product per row:

- Row 1: $(1)(2) + (-2)(1) + (3)(3) = 2 - 2 + 9 = 9$.
- Row 2: $(0)(2) + (4)(1) + (-1)(3) = 0 + 4 - 3 = 1$.

So $W x = \begin{bmatrix} 9 \\ 1 \end{bmatrix}$.

**Worked example (matrix times matrix).** Let

$$A = \begin{bmatrix} 1 & 2 \\ 3 & -1 \end{bmatrix}, \qquad B = \begin{bmatrix} 4 & 0 & -2 \\ 1 & 5 & 3 \end{bmatrix}.$$

Shapes are $(2 \times 2)(2 \times 3) = (2 \times 3)$. Compute all six entries row by column:

- Entry $(1,1)$: $(1)(4) + (2)(1) = 4 + 2 = 6$.
- Entry $(1,2)$: $(1)(0) + (2)(5) = 0 + 10 = 10$.
- Entry $(1,3)$: $(1)(-2) + (2)(3) = -2 + 6 = 4$.
- Entry $(2,1)$: $(3)(4) + (-1)(1) = 12 - 1 = 11$.
- Entry $(2,2)$: $(3)(0) + (-1)(5) = 0 - 5 = -5$.
- Entry $(2,3)$: $(3)(-2) + (-1)(3) = -6 - 3 = -9$.

The result is:

$$A B = \begin{bmatrix} 6 & 10 & 4 \\ 11 & -5 & -9 \end{bmatrix}.$$

**Where the exam uses it:** Forward passes in neural layers, recurrent hidden-state updates, and self-attention calculations in [Self-attention and Transformers](learn-transformers.html) and [RNNs and LSTMs](learn-rnn.html) all require multiplying small matrices by hand.

## Neurons, layers and parameter counts

A single **neuron** takes an input vector $x$ of length $n_{\text{in}}$, computes a weighted sum plus an offset, and passes that number through a nonlinear function:

$$z = w^T x + b, \qquad a = f(z).$$

Here $w$ is the **weight** vector (one number per input, controlling how strongly each input matters), $b$ is the **bias** (a single shift added after the dot product), $z$ is the **pre-activation** (raw score), $f$ is the **activation function** (a curved or bent rule applied to $z$, covered after exponentials and derivatives), and $a$ is the neuron's output.

A **fully connected layer** (also called a **dense layer**) stacks $n_{\text{out}}$ neurons side by side, each receiving the same $n_{\text{in}}$ inputs. Stacking all neurons' weight vectors as rows of a matrix $W$ gives one matrix-vector product:

$$z = W x + b, \qquad a = f(z),$$

where $W$ has shape $n_{\text{out}} \times n_{\text{in}}$, $x$ is $n_{\text{in}} \times 1$, and $b$ is $n_{\text{out}} \times 1$.

A **parameter** (or trainable weight) is any number inside $W$ or $b$ that the model learns from data. Count entries in $W$ and $b$ directly:

- **With bias:** $n_{\text{in}} \times n_{\text{out}} + n_{\text{out}} = (n_{\text{in}} + 1) \times n_{\text{out}}$.
- **Without bias:** $n_{\text{in}} \times n_{\text{out}}$.

**Worked example.** First, evaluate one neuron with $x = [3, -1]^T$, $w = [0.5, 2]^T$, and $b = -0.5$:

$$z = (0.5)(3) + (2)(-1) + (-0.5) = 1.5 - 2 - 0.5 = -1.0.$$

Next, count parameters in a fully connected layer taking $8$ inputs to $5$ neurons:

- With bias: $8 \times 5 + 5 = 40 + 5 = 45$ parameters.
- Without bias: $8 \times 5 = 40$ parameters.

For a two-layer network $8 \to 5 \to 2$ with biases in both layers, add each layer separately: $(8 \times 5 + 5) + (5 \times 2 + 2) = 45 + 12 = 57$ parameters.

:::trap Watch the bias wording
Read each question carefully for "with bias", "without bias", or "ignore bias terms". Leaving out or adding $n_{\text{out}}$ is one of the fastest ways to miss a 2-mark parameter-count question.
:::

**Where the exam uses it:** Parameter-counting questions appear across [Neurons, activations and backpropagation](learn-backprop.html), [CNN calculations](learn-cnn.html), [RNNs and LSTMs](learn-rnn.html), and [Self-attention and Transformers](learn-transformers.html).

## Exponentials and natural log

The number $e \approx 2.71828$ is the base of the **exponential** function $e^x$ (also written $\exp(x)$). Every value of $e^x$ is strictly positive, even when $x$ is negative:

$$e^{-2} \approx 0.13534, \quad e^{-1} \approx 0.36788, \quad e^0 = 1, \quad e^1 \approx 2.71828, \quad e^2 \approx 7.38906.$$

The **natural logarithm** $\ln(y)$ is the inverse of $e^x$: it asks "what power of $e$ produces $y$?" So $\ln(y) = x$ means $e^x = y$. It is defined only for $y > 0$. Because $e^0 = 1$ and $e^1 = e$, you know $\ln(1) = 0$ and $\ln(e) = 1$. For any fraction between $0$ and $1$, $\ln(y)$ is negative.

Four rules handle almost every log question in the exam:

$$\ln(a b) = \ln a + \ln b, \qquad \ln\!\left(\frac{a}{b}\right) = \ln a - \ln b, \qquad \ln\!\left(\frac{1}{k}\right) = -\ln k, \qquad \ln(a^p) = p \ln a.$$

In deep learning papers, "log" usually means **natural log** ($\ln$, base $e$). If a question specifically wants **log base 2** ($\log_2$) or **log base 10** ($\log_{10}$), convert with the change-of-base rule:

$$\log_2(x) = \frac{\ln x}{\ln 2}, \qquad \log_{10}(x) = \frac{\ln x}{\ln 10}.$$

**Worked example.** Compute $\ln(0.25)$:

$$\ln(0.25) = \ln\!\left(\frac{1}{4}\right) = -\ln(4) = -\ln(2^2) = -2 \ln(2) \approx -2(0.69315) = -1.38629.$$

Compare the three bases at $x = 8$:

- $\ln(8) = 3 \ln(2) \approx 2.07944$.
- $\log_2(8) = \frac{\ln 8}{\ln 2} = \frac{2.07944}{0.69315} = 3$ (because $2^3 = 8$).
- $\log_{10}(8) \approx 0.90309$.

Also watch rounding when you multiply a log: $12 \times \ln(4) = 12 \times 1.386294 \approx 16.63553$, which rounds to $16.64$. If you round $\ln(4)$ to $1.39$ too early, $12 \times 1.39 = 16.68$, which is wrong.

**Where the exam uses it:** Exponentials drive softmax, sigmoid, and learning-rate decay in [Gradient descent and optimisers](learn-optimizers.html); natural log drives cross-entropy and PMI scores in [Word embeddings](learn-embeddings.html) and [RNNs and LSTMs](learn-rnn.html).

## Derivatives and partial derivatives

The **derivative** $f'(x) = \frac{df}{dx}$ measures the slope of $f$ at $x$: how much the output changes per tiny unit step forward in $x$. A positive derivative means $f$ is rising; a negative derivative means $f$ is falling; zero means flat.

For example, take $f(x) = x^2$ at $x = 3$. Stepping forward by $h = 0.001$ gives:

$$\frac{f(3.001) - f(3)}{0.001} = \frac{9.006001 - 9}{0.001} = 6.001 \approx 6.$$

Rules give the exact slope without taking tiny steps:

| Function $g(x)$ | Derivative $g'(x)$ | Note |
| :--- | :--- | :--- |
| Constant $c$ | $0$ | Flat line has zero slope |
| Power $x^n$ | $n x^{n-1}$ | Bring exponent down, subtract $1$ |
| Constant multiple $c \cdot h(x)$ | $c \cdot h'(x)$ | Pull constant outside |
| Sum $h(x) + k(x)$ | $h'(x) + k'(x)$ | Differentiate each term separately |
| Exponential $e^x$ | $e^x$ | Equals itself |
| Natural log $\ln x$ | $1/x$ | Valid for $x > 0$ |

The sigmoid derivative $\sigma'(z) = \sigma(z)(1 - \sigma(z))$ is derived in the next section using these rules.

A **partial derivative**, written $\frac{\partial g}{\partial u}$, is the derivative with respect to one variable while treating every other variable as a constant.

**Worked example (single variable).** Let $f(x) = 3x^2 + 2e^x - 4\ln x$. Differentiate term by term:

$$f'(x) = 3(2x) + 2e^x - 4\left(\frac{1}{x}\right) = 6x + 2e^x - \frac{4}{x}.$$

At $x = 1$:

$$f'(1) = 6(1) + 2(2.71828) - 4 = 6 + 5.43656 - 4 = 7.43656.$$

**Worked example (partial derivatives).** Let $g(u, v) = 3u^2 v + 2v - 5$.

- For $\frac{\partial g}{\partial u}$, treat $v$ as a constant: $2v$ and $-5$ have derivative $0$, leaving $\frac{\partial g}{\partial u} = 6uv$.
- For $\frac{\partial g}{\partial v}$, treat $u$ as a constant: $3u^2$ acts like a constant multiple on $v$, leaving $\frac{\partial g}{\partial v} = 3u^2 + 2$.

At $(u, v) = (2, -1)$:

$$\frac{\partial g}{\partial u} = 6(2)(-1) = -12, \qquad \frac{\partial g}{\partial v} = 3(2^2) + 2 = 14.$$

**Where the exam uses it:** Partial derivatives of loss with respect to weights drive backpropagation in [Neurons, activations and backpropagation](learn-backprop.html) and every update step in [Gradient descent and optimisers](learn-optimizers.html).

## Sigmoid, tanh and ReLU: values and slopes

Without a nonlinear activation function, stacking ten linear layers collapses into one linear layer. Deep networks mainly use three activations:

- **Sigmoid** squashes any real number into $(0, 1)$, making it useful for binary probabilities:
  $$\sigma(z) = \frac{1}{1 + e^{-z}}, \qquad \sigma'(z) = \sigma(z)\bigl(1 - \sigma(z)\bigr).$$
  The slope formula comes from rewriting $\sigma(z) = (1 + e^{-z})^{-1}$: differentiating gives $-(1 + e^{-z})^{-2}(-e^{-z}) = \frac{1}{1+e^{-z}} \cdot \frac{e^{-z}}{1+e^{-z}} = \sigma(z)(1 - \sigma(z))$. Notice the slope peaks at $z = 0$, where $\sigma(0) = 0.5$ and $\sigma'(0) = 0.5 \times 0.5 = 0.25$.
- **Tanh** (hyperbolic tangent) squashes any real number into $(-1, 1)$, centered at zero:
  $$\tanh(z) = \frac{e^z - e^{-z}}{e^z + e^{-z}}, \qquad \tanh'(z) = 1 - \tanh^2(z).$$
  At $z = 0$, $\tanh(0) = 0$ and its slope peaks at $\tanh'(0) = 1$.
- **ReLU** (Rectified Linear Unit) keeps positive numbers and zeroes out negatives:
  $$\text{ReLU}(z) = \max(0, z), \qquad \text{ReLU}'(z) = \begin{cases} 1 & z > 0, \\ 0 & z < 0. \end{cases}$$
  At $z = 0$ the corner has no true slope, so training code assigns $0$ by convention.

| $z$ | $\sigma(z)$ | $\sigma'(z)$ | $\tanh(z)$ | $\tanh'(z)$ | $\text{ReLU}(z)$ | $\text{ReLU}'(z)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| $-2$ | $0.1192$ | $0.1050$ | $-0.9640$ | $0.0707$ | $0.0$ | $0$ |
| $-1$ | $0.2689$ | $0.1966$ | $-0.7616$ | $0.4200$ | $0.0$ | $0$ |
| $0$ | $0.5000$ | $0.2500$ | $0.0000$ | $1.0000$ | $0.0$ | $0$ (by convention) |
| $1$ | $0.7311$ | $0.1966$ | $0.7616$ | $0.4200$ | $1.0$ | $1$ |
| $2$ | $0.8808$ | $0.1050$ | $0.9640$ | $0.0707$ | $2.0$ | $1$ |

**Worked example.** Verify all three at $z = 1$ using $e^1 \approx 2.71828$ and $e^{-1} \approx 0.36788$:

- Sigmoid: $\sigma(1) = \frac{1}{1 + 0.36788} \approx 0.73106$. Slope: $0.73106 \times (1 - 0.73106) = 0.73106 \times 0.26894 \approx 0.19661$.
- Tanh: $\tanh(1) = \frac{2.71828 - 0.36788}{2.71828 + 0.36788} = \frac{2.35040}{3.08616} \approx 0.76159$. Slope: $1 - (0.76159)^2 \approx 0.41998$.
- ReLU: since $1 > 0$, $\text{ReLU}(1) = 1$ and $\text{ReLU}'(1) = 1$.

Notice that far from zero (say $z = 2$ or $z = -2$), sigmoid and tanh flatten out and their slopes drop close to $0$. That flattening causes vanishing gradients during backpropagation.

**Where the exam uses it:** Sigmoid, tanh, and ReLU values and slopes appear in [Neurons, activations and backpropagation](learn-backprop.html) and inside LSTM and vanilla RNN equations in [RNNs and LSTMs](learn-rnn.html).

## Softmax

A classifier layer produces one raw score (called a **logit**) per class. Logits can be negative or larger than $1$. **Softmax** converts a vector of $k$ logits $z = [z_1, \ldots, z_k]^T$ into probabilities that are all positive and sum to $1$:

$$\text{softmax}(z)_i = \frac{e^{z_i}}{\sum_{j=1}^{k} e^{z_j}}.$$

Three properties matter on exams:

1. Outputs are strictly between $0$ and $1$, and sum to $1$.
2. Because $e^x$ is strictly increasing, the largest logit always gets the largest probability.
3. Adding or subtracting the same constant $c$ from every logit leaves softmax unchanged, because $e^c$ cancels between numerator and denominator. Subtracting $\max(z)$ keeps exponents small and easy to calculate.

**Worked example.** Compute softmax for $z = [1.0, 2.0, 0.0]^T$:

1. Exponentiate each entry: $e^{1.0} \approx 2.71828$, $e^{2.0} \approx 7.38906$, $e^{0.0} = 1.00000$.
2. Sum them: $2.71828 + 7.38906 + 1.00000 = 11.10734$.
3. Divide each entry by the sum:
   - $p_1 = 2.71828 / 11.10734 \approx 0.24473$.
   - $p_2 = 7.38906 / 11.10734 \approx 0.66524$.
   - $p_3 = 1.00000 / 11.10734 \approx 0.09003$.
4. Check the sum: $0.24473 + 0.66524 + 0.09003 = 1.00000$.

Check the shift trick by subtracting $\max(z) = 2.0$: shifted logits are $[-1.0, 0.0, -2.0]^T$, giving exponentials $0.36788$, $1.00000$, and $0.13534$ (unrounded sum $1.50321$). Dividing gives the same probabilities: $0.24473$, $0.66524$, and $0.09003$.

**Where the exam uses it:** Softmax converts scores into probabilities in [Word embeddings](learn-embeddings.html), [RNNs and LSTMs](learn-rnn.html), [Sequence-to-sequence and attention](learn-seq2seq.html), and [Self-attention and Transformers](learn-transformers.html).

{{widget:softmax}}

## Cross-entropy loss

To measure how wrong a predicted probability vector $\hat{y}$ is, represent the true class $c$ (out of $k$ classes) as a **one-hot vector** $y$: put $1$ at position $c$ and $0$ everywhere else. For example, if $k = 4$ and the true class is class 3, then $y = [0, 0, 1, 0]^T$.

**Cross-entropy loss** compares $y$ and $\hat{y}$:

$$L = -\sum_{i=1}^{k} y_i \ln(\hat{y}_i) = -\ln(\hat{y}_c).$$

Because every $y_i$ except $y_c$ equals $0$, the whole sum collapses to minus the natural log of the probability assigned to the true class. A confident right answer ($\hat{y}_c \approx 1$) gives loss near $0$. A confident wrong answer ($\hat{y}_c$ near $0$) gives a huge positive loss.

When a network outputs **uniform** probabilities across $k$ classes (for instance, when all weights and biases are zero so every logit is $0$), every class gets probability $\hat{y}_i = \frac{1}{k}$. Using the log rule from earlier:

$$L = -\ln\!\left(\frac{1}{k}\right) = \ln k.$$

**Worked example.** Using the softmax output $\hat{y} = [0.24473, 0.66524, 0.09003]^T$ from the previous section:

- If class 2 is true ($y = [0, 1, 0]^T$), then $L = -\ln(0.66524) \approx 0.40761$.
- If class 3 is true ($y = [0, 0, 1]^T$), then $L = -\ln(0.09003) \approx 2.40761$ (much worse because the model put low probability on class 3).

Now suppose a model predicts uniformly over $k = 4$ classes, so $\hat{y} = [0.25, 0.25, 0.25, 0.25]^T$. For any true class, the single-step loss is:

$$L = -\ln(0.25) = \ln(4) \approx 1.38629.$$

If a sequence sums that same loss across $6$ time steps, the total loss is $6 \times \ln(4) \approx 8.31777$.

**Where the exam uses it:** Computing cross-entropy from one probability, and total loss when all weights are initialized to zero, appear in [Word embeddings](learn-embeddings.html) and [RNNs and LSTMs](learn-rnn.html).

## The chain rule on a two-step computation

Neural networks feed one function into the next: a weight affects a score $z$, the score affects an activation $a$, and the activation affects the loss $L$. The **chain rule** says that when $x$ drives $z$ and $z$ drives $L$, the overall slope multiplies the step-by-step slopes:

$$\frac{dL}{dx} = \frac{dL}{dz} \cdot \frac{dz}{dx}.$$

For three steps ($w \to z \to a \to L$), multiply all three local slopes from right to left.

<figure><svg viewBox="0 0 700 205" role="img" aria-label="Two-step computation graph showing forward pass from w to z to a to L and backward derivatives multiplying back to w"><defs><marker id="arr-f" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#a4c8ea"/></marker><marker id="arr-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M 0 1 L 10 5 L 0 9 z" fill="#f3d67c"/></marker></defs><text x="350" y="26" text-anchor="middle" fill="#a4c8ea" font-size="15" font-weight="600">Forward pass (compute values left to right)</text><rect x="24" y="48" width="96" height="62" rx="8" fill="#212925" stroke="#46534c" stroke-width="2"/><text x="72" y="76" text-anchor="middle" fill="#ecefe9" font-size="17" font-weight="600">w</text><text x="72" y="98" text-anchor="middle" fill="#b9c3bb" font-size="15">0.00000</text><line x1="120" y1="79" x2="174" y2="79" stroke="#a4c8ea" stroke-width="2" marker-end="url(#arr-f)"/><text x="148" y="68" text-anchor="middle" fill="#b9c3bb" font-size="15">2w+1</text><rect x="180" y="48" width="112" height="62" rx="8" fill="#212925" stroke="#46534c" stroke-width="2"/><text x="236" y="76" text-anchor="middle" fill="#ecefe9" font-size="17" font-weight="600">z</text><text x="236" y="98" text-anchor="middle" fill="#b9c3bb" font-size="15">1.00000</text><line x1="292" y1="79" x2="348" y2="79" stroke="#a4c8ea" stroke-width="2" marker-end="url(#arr-f)"/><text x="320" y="68" text-anchor="middle" fill="#b9c3bb" font-size="15">&#963;(z)</text><rect x="354" y="48" width="112" height="62" rx="8" fill="#212925" stroke="#46534c" stroke-width="2"/><text x="410" y="76" text-anchor="middle" fill="#ecefe9" font-size="17" font-weight="600">a</text><text x="410" y="98" text-anchor="middle" fill="#b9c3bb" font-size="15">0.73106</text><line x1="466" y1="79" x2="538" y2="79" stroke="#a4c8ea" stroke-width="2" marker-end="url(#arr-f)"/><text x="502" y="68" text-anchor="middle" fill="#b9c3bb" font-size="15">&#189;(a&#8722;1)&#178;</text><rect x="544" y="48" width="132" height="62" rx="8" fill="#212925" stroke="#46534c" stroke-width="2"/><text x="610" y="76" text-anchor="middle" fill="#ecefe9" font-size="17" font-weight="600">L</text><text x="610" y="98" text-anchor="middle" fill="#b9c3bb" font-size="15">0.03616</text><line x1="610" y1="126" x2="416" y2="126" stroke="#f3d67c" stroke-width="2" marker-end="url(#arr-b)"/><text x="513" y="148" text-anchor="middle" fill="#f3d67c" font-size="15">dL/da = &#8722;0.26894</text><line x1="410" y1="126" x2="242" y2="126" stroke="#f3d67c" stroke-width="2" marker-end="url(#arr-b)"/><text x="326" y="148" text-anchor="middle" fill="#f3d67c" font-size="15">da/dz = 0.19661</text><line x1="236" y1="126" x2="78" y2="126" stroke="#f3d67c" stroke-width="2" marker-end="url(#arr-b)"/><text x="157" y="148" text-anchor="middle" fill="#f3d67c" font-size="15">dz/dw = 2</text><text x="350" y="182" text-anchor="middle" fill="#f3d67c" font-size="15" font-weight="600">Backward pass: multiply local slopes = &#8722;0.10575</text></svg><figcaption>The chain rule computes values left to right, then multiplies local slopes right to left.</figcaption></figure>

**Worked example.** Let $z = 2w + 1$, $a = \sigma(z)$, and squared loss $L = \frac{1}{2}(a - 1)^2$, evaluated at $w = 0$.

1. **Forward pass (left to right):**
   - $z = 2(0) + 1 = 1$.
   - $a = \sigma(1) \approx 0.73106$.
   - $L = \frac{1}{2}(0.73106 - 1)^2 = \frac{1}{2}(-0.26894)^2 \approx 0.03616$.
2. **Local slopes (backward pass, right to left):**
   - $\frac{dL}{da} = a - 1 = 0.73106 - 1 = -0.26894$.
   - $\frac{da}{dz} = \sigma'(1) = a(1 - a) = 0.73106 \times 0.26894 \approx 0.19661$.
   - $\frac{dz}{dw} = 2$.
3. **Multiply all local slopes:**
   $$\frac{dL}{dw} = \frac{dL}{da} \cdot \frac{da}{dz} \cdot \frac{dz}{dw} = (-0.26894)(0.19661)(2) \approx -0.10575.$$

The negative value tells you that increasing $w$ slightly makes the loss go down. This also explains why deep sigmoid networks lose gradients: multiplying many factors of at most $0.25$ shrinks the product toward zero very fast.

**Where the exam uses it:** Writing out backpropagation gradients and diagnosing vanishing gradients in deep networks or RNNs appear in [Neurons, activations and backpropagation](learn-backprop.html) and [RNNs and LSTMs](learn-rnn.html).

## One gradient descent step

Training reduces the loss $L$ by moving every weight slightly **opposite** to its derivative:

$$w_{\text{new}} = w - \eta \frac{\partial L}{\partial w}.$$

Here $\eta > 0$ is the **learning rate** (step size). Check the sign logic:

- If $\frac{\partial L}{\partial w} > 0$, raising $w$ raises the loss, so subtracting moves $w$ down to lower the loss.
- If $\frac{\partial L}{\partial w} < 0$, raising $w$ lowers the loss, and subtracting a negative number adds to $w$, again lowering the loss.

When a model has multiple weights, collect all partial derivatives into one vector called the **gradient** $\nabla L$, and apply the same rule to every coordinate.

**Worked example.** Continue from the chain-rule example above: at $w = 0$, the loss is $L = 0.03616$ and the slope is $\frac{dL}{dw} = -0.10575$. Take one gradient descent step with learning rate $\eta = 0.5$:

$$w_{\text{new}} = 0 - (0.5)(-0.10575) = 0.05288.$$

Re-run the forward pass at $w_{\text{new}} = 0.05288$ to confirm the loss dropped:

- $z_{\text{new}} = 2(0.05288) + 1 = 1.10576$.
- $a_{\text{new}} = \sigma(1.10576) \approx 0.75134$.
- $L_{\text{new}} = \frac{1}{2}(0.75134 - 1)^2 \approx 0.03092$.

Loss fell from $0.03616$ to $0.03092$, confirming the step moved downhill.

**Where the exam uses it:** Numerical weight-update and optimiser steps (vanilla GD, AdaGrad, RMSProp, Adam, and momentum) appear throughout [Gradient descent and optimisers](learn-optimizers.html) and [MP neuron and perceptron](learn-perceptron.html).

## Calculator routine for number questions

Numeric questions on the exam lose marks mostly from early rounding and wrong log bases. Follow this five-step routine on every calculation:

1. Write the exact formula with symbols before touching the calculator.
2. Confirm the base of every logarithm: use $\ln$ unless the question writes $\log_2$ or $\log_{10}$.
3. Keep at least **5 decimal places** for every intermediate value (or store exact values in calculator memory).
4. Run a quick sanity check: probabilities lie in $(0, 1)$ and sum to $1$; sigmoid lies in $(0, 1)$; tanh lies in $(-1, 1)$; cross-entropy loss is never negative.
5. Round **only the final answer** to the exact decimal count requested.

**Worked example.** Evaluate $12 \times \ln(4)$ rounded to 2 decimal places.

- **Wrong (early rounding):** $\ln(4) \approx 1.39 \implies 12 \times 1.39 = 16.68$.
- **Right (keep 5 decimals, round last):** $\ln(4) \approx 1.38629 \implies 12 \times 1.38629 = 16.63548$, which rounds to $16.64$.

The unrounded value is $16.63553$, which also rounds to $16.64$. Keeping 5 decimals protects the last digit even when you multiply by $10$ or $100$.

**Where the exam uses it:** Every numerical-entry question across all papers, especially multi-step softmax, cross-entropy, PMI, and learning-rate decay calculations in [Word embeddings](learn-embeddings.html), [RNNs and LSTMs](learn-rnn.html), and [Gradient descent and optimisers](learn-optimizers.html).

## Two-minute recap

- Matrix multiplication $(m \times k)(k \times p) = (m \times p)$ requires matching inner sizes; entry $(i, j)$ is the dot product of row $i$ and column $j$.
- A dense layer mapping $n_{\text{in}}$ inputs to $n_{\text{out}}$ neurons has $n_{\text{in}} n_{\text{out}} + n_{\text{out}}$ parameters with bias, and $n_{\text{in}} n_{\text{out}}$ without bias.
- Deep learning defaults to natural log ($\ln$, base $e$); $\ln(1/k) = -\ln k$, and $\log_2 x = \ln x / \ln 2$.
- Sigmoid maps to $(0, 1)$ with max slope $0.25$; tanh maps to $(-1, 1)$ with max slope $1$; ReLU has slope $1$ above $0$ and $0$ below $0$.
- Softmax turns logits into positive probabilities summing to $1$; subtracting $\max(z)$ from every logit keeps results identical.
- Cross-entropy for a one-hot target reduces to $-\ln(\hat{y}_c)$; uniform predictions over $k$ classes always give loss $\ln k$.
- The chain rule computes values left to right, then multiplies local slopes right to left.
- Gradient descent steps opposite the slope via $w_{\text{new}} = w - \eta \frac{\partial L}{\partial w}$; keep 5 decimals in intermediate steps and round only at the end.

## Key terms

- **Vector**: An ordered list of numbers, usually written as a column of shape $n \times 1$.
- **Matrix**: A rectangular grid of numbers with shape written as rows times columns.
- **Dot product**: The sum of element-by-element products of two equal-length vectors, returning one scalar number.
- **Transpose**: Flipping a matrix across its diagonal so row $i$ becomes column $i$, written $A^T$.
- **Weight**: A learnable multiplier attached to an input inside a neuron or layer.
- **Bias**: A learnable constant added to a neuron's weighted sum before the activation function.
- **Activation function**: A nonlinear rule such as sigmoid, tanh, or ReLU applied to a neuron's pre-activation score.
- **Pre-activation**: The raw linear score $z = W x + b$ computed before applying an activation function.
- **Parameter**: Any learnable number in a layer's weights or biases adjusted during training.
- **Natural logarithm**: The inverse of $e^x$, written $\ln(y)$, measuring the power of $e$ needed to produce $y$.
- **Derivative**: The instantaneous slope of a function at a point, written $f'(x)$ or $df/dx$.
- **Partial derivative**: The slope of a multivariable function with respect to one variable while holding all others fixed.
- **Softmax**: A function that exponentiates and normalizes a vector of logits into positive probabilities summing to $1$.
- **One-hot vector**: A target vector with $1$ at the true class index and $0$ at every other index.
- **Cross-entropy loss**: The negative natural log of the predicted probability assigned to the true class.
- **Chain rule**: The calculus rule that multiplies local derivatives along a sequence of composed functions.
- **Gradient descent**: An update rule that moves each parameter opposite its loss derivative, scaled by learning rate $\eta$.
