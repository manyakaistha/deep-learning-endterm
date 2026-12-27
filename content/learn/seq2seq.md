An encoder-decoder model turns one sequence (such as a sentence or an image) into another sequence (such as a translation or a caption). An attention mechanism lets the decoder look back at every encoder state at each output step instead of relying on one fixed summary vector. The end-term exam tests why the fixed vector fails, how attention scores and weights are computed by hand, how image feature maps become encoder states, and how many trainable parameters a captioning model holds.

:::pre You need
- Vectors, matrix multiplication, exponents ($e^x$), softmax, and dot products: review [the maths page](learn-foundations.html).
- Basic RNN recurrence ($s_t = \sigma(U x_t + W s_{t-1} + b)$): review [the RNN page](learn-rnn.html).
- Convolution filter counts ($K \times k_h \times k_w \times C_{\text{in}}$): review [the CNN page](learn-cnn.html).
- Hyperbolic tangent ($\tanh(x)$) and vector weighted sums: both are taught below before you need them.
:::

## What gets asked

These counts cover the 10 end-term papers from May 2024 to May 2026.

| Pattern | Papers | Marks in window | Typical marks per part |
| :--- | :--- | :--- | :--- |
| Additive (Bahdanau) attention | 3 of 10 | 24 | 2 to 4 |
| Fixed-vector bottleneck and context role | 2 of 10 | 5 | 2 to 3 |
| Weighted-sum context vector | 2 of 10 | 5 | 2 to 3 |
| Image-captioning feature map states | 1 of 10 | 4 | 2 |
| Captioning parameter count | 1 of 10 | 4 | 4 |
| Batched encoder and decoder steps | 1 of 10 | 2 | 2 |

Additive attention accounts for more than half of the marks in this window. Learn the three-step attention calculation first, then cover the conceptual and captioning patterns around it.

## Why a single context vector breaks

A vanilla encoder-decoder (seq2seq) model splits a task into two networks. The **encoder** reads an input sequence $x_1, x_2, \ldots, x_T$ one token at a time and computes a hidden state vector $h_j$ at each position $j$. The **decoder** generates the output sequence one token at a time.

Without attention, the encoder passes only its final hidden state $h_T$ to the decoder as the initial state $s_0 = h_T$. That single vector is the **context vector** in a plain encoder-decoder: it summarizes the entire input sequence for the decoder.

Think of copying a long chapter onto one small index card. Five words fit easily. Fifty words force you to drop or overwrite earlier details. The hidden state $h_T$ has a fixed length (a fixed number of floating-point values) regardless of how long the source sentence is. As source length grows, early tokens fade or get overwritten, creating an **information bottleneck**. Translation quality drops as sentences get longer.

<figure><svg viewBox="0 0 700 296" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Comparison of vanilla encoder-decoder bottleneck and attention mechanism"><defs><marker id="arr-m" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#909c94"/></marker><marker id="arr-y" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#f3d67c"/></marker><marker id="arr-b" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#a4c8ea"/></marker></defs><rect x="8" y="8" width="684" height="114" rx="10" fill="none" stroke="#46534c" stroke-width="1" stroke-dasharray="5 5"/><text x="24" y="31" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600" fill="#ecefe9">Vanilla encoder-decoder (one fixed bottleneck)</text><rect x="28" y="50" width="68" height="44" rx="7" fill="#212925" stroke="#46534c" stroke-width="1.5"/><text x="62" y="77" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="16" fill="#b9c3bb">h&#8321;</text><rect x="120" y="50" width="68" height="44" rx="7" fill="#212925" stroke="#46534c" stroke-width="1.5"/><text x="154" y="77" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="16" fill="#b9c3bb">h&#8322;</text><rect x="212" y="50" width="68" height="44" rx="7" fill="#212925" stroke="#f3d67c" stroke-width="1.8"/><text x="246" y="77" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="16" fill="#ecefe9">h&#8323;</text><line x1="96" y1="72" x2="118" y2="72" stroke="#909c94" stroke-width="1.6" marker-end="url(#arr-m)"/><line x1="188" y1="72" x2="210" y2="72" stroke="#909c94" stroke-width="1.6" marker-end="url(#arr-m)"/><line x1="280" y1="72" x2="454" y2="72" stroke="#f3d67c" stroke-width="2.2" marker-end="url(#arr-y)"/><text x="368" y="61" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" fill="#f3d67c">s&#8320; = h&#8323; (fixed)</text><text x="108" y="112" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" fill="#b9c3bb">h&#8321;, h&#8322; discarded</text><rect x="458" y="50" width="90" height="44" rx="7" fill="#212925" stroke="#a4c8ea" stroke-width="1.5"/><text x="503" y="77" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="16" fill="#ecefe9">dec s&#8321;</text><rect x="576" y="50" width="90" height="44" rx="7" fill="#212925" stroke="#a4c8ea" stroke-width="1.5"/><text x="621" y="77" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="16" fill="#ecefe9">dec s&#8322;</text><line x1="548" y1="72" x2="574" y2="72" stroke="#909c94" stroke-width="1.6" marker-end="url(#arr-m)"/><rect x="8" y="138" width="684" height="150" rx="10" fill="none" stroke="#46534c" stroke-width="1" stroke-dasharray="5 5"/><text x="24" y="162" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600" fill="#ecefe9">With attention (new context c&#8348; at every decoder step)</text><rect x="28" y="190" width="68" height="44" rx="7" fill="#212925" stroke="#a4c8ea" stroke-width="1.5"/><text x="62" y="217" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="16" fill="#ecefe9">h&#8321;</text><rect x="120" y="190" width="68" height="44" rx="7" fill="#212925" stroke="#a4c8ea" stroke-width="1.5"/><text x="154" y="217" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="16" fill="#ecefe9">h&#8322;</text><rect x="212" y="190" width="68" height="44" rx="7" fill="#212925" stroke="#a4c8ea" stroke-width="1.5"/><text x="246" y="217" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="16" fill="#ecefe9">h&#8323;</text><line x1="96" y1="212" x2="118" y2="212" stroke="#909c94" stroke-width="1.6" marker-end="url(#arr-m)"/><line x1="188" y1="212" x2="210" y2="212" stroke="#909c94" stroke-width="1.6" marker-end="url(#arr-m)"/><path d="M 62 234 L 62 254 L 385 254 L 385 240" fill="none" stroke="#a4c8ea" stroke-width="1.6" marker-end="url(#arr-b)"/><path d="M 154 234 L 154 246 L 372 246 L 372 240" fill="none" stroke="#a4c8ea" stroke-width="1.6" marker-end="url(#arr-b)"/><line x1="280" y1="212" x2="316" y2="212" stroke="#a4c8ea" stroke-width="1.6" marker-end="url(#arr-b)"/><rect x="320" y="182" width="134" height="54" rx="7" fill="#212925" stroke="#f3d67c" stroke-width="1.8"/><text x="387" y="205" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600" fill="#f3d67c">Attention</text><text x="387" y="226" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" fill="#ecefe9">score + softmax</text><text x="208" y="276" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" fill="#a4c8ea">all encoder states read</text><line x1="454" y1="210" x2="546" y2="210" stroke="#f3d67c" stroke-width="2.2" marker-end="url(#arr-y)"/><text x="500" y="199" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" fill="#f3d67c">c&#8348;</text><rect x="550" y="188" width="116" height="44" rx="7" fill="#212925" stroke="#a4c8ea" stroke-width="1.5"/><text x="608" y="215" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="16" fill="#ecefe9">dec step t</text><path d="M 608 232 L 608 258 L 420 258 L 420 240" fill="none" stroke="#909c94" stroke-width="1.5" stroke-dasharray="4 3" marker-end="url(#arr-m)"/><text x="518" y="278" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" fill="#b9c3bb">prev state s&#8348;&#8331;&#8321;</text></svg><figcaption>In a vanilla model, earlier encoder states are dropped before decoding starts. With attention, the decoder builds a fresh context vector $c_t$ from every encoder state at each output step.</figcaption></figure>

Separate three things that distractors often mix up:
- **Vocabulary size** controls how many distinct words the softmax output layer chooses from, not how many output steps the decoder can generate. It keeps running until it predicts an end-of-sequence token.
- **One-hot vector size** also equals the vocabulary size, not the sentence length.
- **Teacher forcing** feeds the true previous target token into the decoder during training. It is unrelated to the bottleneck.

Attention removes the bottleneck by letting the decoder inspect all encoder states $h_1, \ldots, h_T$ and compute a new set of **attention weights** $\alpha_{tj}$ at every decoder time step $t$. The scoring weights ($U_{\text{att}}, W_{\text{att}}, V_{\text{att}}$) are shared across steps, but the resulting coefficients $\alpha_{tj}$ depend on $s_{t-1}$ and are recomputed at every step.

### Counting steps per batch

When you train an RNN encoder-decoder with a batch of $B$ sequences, all $B$ sequences are stacked into a matrix and processed in parallel at each time step. The number of sequential steps per batch equals the sequence length, not the batch size times the sequence length:
- Encoder steps per batch: $T_{\text{in}}$.
- Decoder steps per batch: $T_{\text{out}}$.

**Worked example.** Suppose batch size $B = 32$, input length $T_{\text{in}} = 9$, and output length $T_{\text{out}} = 15$. At encoder step 1, all 32 sequences feed their first token together in one batched operation. So the encoder takes **9** steps and the decoder takes **15** steps per batch. Multiplying by the batch size gives $32 \times 9 = 288$ and $32 \times 15 = 480$, which counts total token positions across the batch rather than sequential steps.

:::note Check the disputed May 2024 key
One May 2024 question asked for batched steps per batch and its official key multiplied by the batch size. The usual definition gives $(T_{\text{in}}, T_{\text{out}})$, so read the wording carefully if this comes up again.
:::

{{pyq:6406532266911}}

## Building a context vector from weights

In an attention model, the **context vector** $c_t$ at decoder step $t$ is a weighted sum (weighted average) of all encoder hidden states:

$$c_t = \sum_{j=1}^{n} \alpha_{tj} h_j = \alpha_{t1} h_1 + \alpha_{t2} h_2 + \cdots + \alpha_{tn} h_n$$

Here:
- $n$ is the number of encoder states.
- $h_j \in \mathbb{R}^d$ is the $j$-th encoder hidden state vector (dimension $d$).
- $\alpha_{tj}$ is the scalar attention weight given to encoder state $h_j$ at decoder step $t$. Attention weights are positive and sum to $1$: $\sum_{j=1}^{n} \alpha_{tj} = 1$.
- $c_t \in \mathbb{R}^d$ is the resulting context vector, with the same dimension $d$ as each $h_j$.

Think of blending three paints using fixed fractions that add up to 1. A state with weight $0.5$ contributes half of the final mixture. A state with weight $0.1$ contributes one tenth.

### Scaling and adding vectors

To multiply a vector by a scalar, multiply every entry by that scalar. To add vectors of the same length, add matching positions (first with first, second with second). For example:

$$0.4 \begin{bmatrix} 2 \\ -1 \end{bmatrix} + 0.6 \begin{bmatrix} 5 \\ 3 \end{bmatrix} = \begin{bmatrix} 0.8 \\ -0.4 \end{bmatrix} + \begin{bmatrix} 3.0 \\ 1.8 \end{bmatrix} = \begin{bmatrix} 3.8 \\ 1.4 \end{bmatrix}$$

### Worked example

Given attention weights $\alpha_{t1} = 0.5$, $\alpha_{t2} = 0.1$, $\alpha_{t3} = 0.4$ and encoder states $h_1 = [2, 0, -1]$, $h_2 = [1, 3, 2]$, $h_3 = [0, 2, 1]$, find $c_t$.

First check that the weights sum to $1$: $0.5 + 0.1 + 0.4 = 1.0$. Next scale each vector by its matching weight:
- $0.5 \cdot [2, 0, -1] = [1.0, 0.0, -0.5]$
- $0.1 \cdot [1, 3, 2] = [0.1, 0.3, 0.2]$
- $0.4 \cdot [0, 2, 1] = [0.0, 0.8, 0.4]$

Now add each coordinate across the three vectors:
- First entry: $1.0 + 0.1 + 0.0 = 1.1$
- Second entry: $0.0 + 0.3 + 0.8 = 1.1$
- Third entry: $-0.5 + 0.2 + 0.4 = 0.1$

The context vector is $c_t = [1.1, 1.1, 0.1]$. Always keep the sign on negative coordinates such as $-0.5$.

{{pyq:6406531045520}}

## Computing additive (Bahdanau) attention

**Additive attention** (also called **Bahdanau attention**) is the main numerical calculation on the exam. At decoder step $t$, it measures how well each encoder state $h_j$ matches the previous decoder hidden state $s_{t-1}$, turns those scores into probability weights, and builds $c_t$.

### Dot products and hyperbolic tangent

Two small tools appear in every additive attention question:

1. **Dot product** ($u^\top v$): multiply matching entries and add them to get one number. For example, $[1, 2]^\top [3, -1] = (1)(3) + (2)(-1) = 3 - 2 = 1$. Multiplying any vector by the identity matrix $I_2 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}$ leaves the vector unchanged. When $V_{\text{att}} = [1, 1]^\top$, $V_{\text{att}}^\top z$ adds the entries of $z$.
2. **Hyperbolic tangent** ($\tanh$): squashes any real number into $(-1, 1)$ using

$$\tanh(x) = \frac{e^x - e^{-x}}{e^x + e^{-x}} = \frac{e^{2x} - 1}{e^{2x} + 1}$$

It is symmetric about zero: $\tanh(0) = 0$ and $\tanh(-x) = -\tanh(x)$. For example, at $x = 0.5$:

$$\tanh(0.5) = \frac{e^{2(0.5)} - 1}{e^{2(0.5)} + 1} = \frac{2.7183 - 1}{2.7183 + 1} = 0.4621$$

So $\tanh(-0.5) = -0.4621$. When $\tanh$ is applied to a vector, you apply it **element-wise** (to each coordinate separately).

### The three-step formula

For encoder states $h_1, \ldots, h_n \in \mathbb{R}^d$ and previous decoder state $s_{t-1} \in \mathbb{R}^d$, with learned parameters $U_{\text{att}}, W_{\text{att}} \in \mathbb{R}^{d \times d}$ and $V_{\text{att}} \in \mathbb{R}^d$:

1. **Alignment score** (one scalar per encoder state):
   $$e_{jt} = \operatorname{score}(s_{t-1}, h_j) = V_{\text{att}}^\top \tanh(U_{\text{att}} s_{t-1} + W_{\text{att}} h_j)$$
2. **Attention weight** (softmax over all $n$ scores):
   $$\alpha_{tj} = \frac{\exp(e_{jt})}{\sum_{j'=1}^{n} \exp(e_{j't})}$$
3. **Context vector** (weighted sum of encoder states):
   $$c_t = \sum_{j=1}^{n} \alpha_{tj} h_j$$

Because $\exp(x)$ is strictly increasing, the encoder state with the **highest raw score** $e_{jt}$ always receives the **highest attention weight** $\alpha_{tj}$. If a question only asks which state gets the most attention, you can stop after step 1.

:::note Notation across papers
Some exam papers write encoder states as $h_j$ and weights as $\alpha_{tj}$. Others write encoder states as $c_j$ and weights as $\alpha_{jt}$ (keeping $c_t$ for the context vector). Both represent the exact same equations.
:::

### Worked example

Suppose $d = 2$, $n = 3$, $U_{\text{att}} = W_{\text{att}} = I_2$, and $V_{\text{att}} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$. Let $s_{t-1} = \begin{bmatrix} 0.5 \\ 0.5 \end{bmatrix}$ and:

$$h_1 = \begin{bmatrix} 0.0 \\ 1.0 \end{bmatrix}, \qquad h_2 = \begin{bmatrix} 2.5 \\ -0.5 \end{bmatrix}, \qquad h_3 = \begin{bmatrix} -1.0 \\ 0.0 \end{bmatrix}$$

Use $\tanh(-0.5) = -0.462117$, $\tanh(0) = 0$, $\tanh(0.5) = 0.462117$, $\tanh(1.5) = 0.905148$, and $\tanh(3.0) = 0.995055$.

**Step 1: Compute the scores.** Since $U_{\text{att}} = W_{\text{att}} = I_2$, compute $z_j = s_{t-1} + h_j$, apply $\tanh$ to each coordinate, and add the two entries (since $V_{\text{att}} = [1, 1]^\top$):

- For $h_1$: $z_1 = [0.5, 1.5]^\top$.
  $$e_{1t} = \tanh(0.5) + \tanh(1.5) = 0.462117 + 0.905148 = 1.367265$$
- For $h_2$: $z_2 = [3.0, 0.0]^\top$.
  $$e_{2t} = \tanh(3.0) + \tanh(0.0) = 0.995055 + 0 = 0.995055$$
- For $h_3$: $z_3 = [-0.5, 0.5]^\top$.
  $$e_{3t} = \tanh(-0.5) + \tanh(0.5) = -0.462117 + 0.462117 = 0.000000$$

Notice why element-wise $\tanh$ matters. If you summed the raw entries of $z_j$ first, $h_2$ would look bigger ($3.0 > 2.0 > 0.0$). Because $\tanh$ saturates near $1$, $h_1$ actually wins ($1.367265 > 0.995055 > 0$). So $h_1$ receives the highest attention weight.

**Step 2: Apply softmax.** Exponentiate each score (keeping full precision in intermediate steps):
- $\exp(1.367265) \approx 3.924604$
- $\exp(0.995055) \approx 2.704872$
- $\exp(0.000000) = 1.000000$

Sum the denominator: $3.924604 + 2.704872 + 1.000000 = 7.629476$. Divide each exponential by the sum:
- $\alpha_{t1} = 3.924604 / 7.629476 \approx 0.514400$
- $\alpha_{t2} = 2.704872 / 7.629476 \approx 0.354529$
- $\alpha_{t3} = 1.000000 / 7.629476 \approx 0.131071$

Check that they add to $1$: $0.514400 + 0.354529 + 0.131071 = 1.000000$.

**Step 3: Compute the context vector.** Multiply each weight by its matching encoder state and sum component by component:
- First entry: $(0.514400)(0.0) + (0.354529)(2.5) + (0.131071)(-1.0) = 0 + 0.886323 - 0.131071 \approx 0.7553$
- Second entry: $(0.514400)(1.0) + (0.354529)(-0.5) + (0.131071)(0.0) = 0.514400 - 0.177265 + 0 \approx 0.3371$

The sum of the elements of $c_t$ is $0.7553 + 0.3371 = 1.0924 \approx 1.09$. Rounding the weights to two decimals early ($[0.51, 0.35, 0.13]$, sum $0.99$) would give $[0.745, 0.335]$ and a sum of $1.08$, off by $0.01$.

Try adjusting three raw scores in the softmax widget below to see how exponentiation turns them into positive weights that always sum to $1$.

{{widget:softmax}}

{{pyq:6406531425042}}

## Attending over image regions

Attention works on images too. In a basic **image-captioning** model, a CNN reduces the whole image to one global vector before handing it to an RNN decoder. That creates the same fixed-vector bottleneck as in translation.

An attention-based captioning model instead stops at the last convolutional feature map of shape $H \times W \times C$:
- $H$ is the grid height (number of rows).
- $W$ is the grid width (number of columns).
- $C$ is the channel depth (number of filter responses stored at every grid cell).

### Reshaping a feature map into encoder states

Reshape $(H, W, C)$ into $(H \cdot W, C)$. Each spatial cell becomes one encoder state vector $h_j$, analogous to one word in a sentence:
- **Number of encoder states:** $n = H \times W$.
- **Dimension of each encoder state:** $\dim(h_j) = C$.

The decoder can then focus on one image region while predicting "dog" and another region while predicting "ball".

<figure><svg viewBox="0 0 700 218" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="Reshaping a 4 by 6 by 512 CNN feature map into 24 encoder state vectors of dimension 512"><defs><marker id="arr2-m" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#909c94"/></marker><marker id="arr2-y" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#f3d67c"/></marker></defs><text x="120" y="24" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600" fill="#ecefe9">CNN feature map</text><rect x="64" y="36" width="168" height="96" rx="2" fill="#18201c" stroke="#46534c" stroke-width="1.2"/><rect x="50" y="46" width="168" height="96" rx="2" fill="#1c2420" stroke="#46534c" stroke-width="1.2"/><rect x="36" y="56" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="64" y="56" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="92" y="56" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="120" y="56" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="148" y="56" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="176" y="56" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="36" y="80" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="64" y="80" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="120" y="80" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="148" y="80" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="176" y="80" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="36" y="104" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="64" y="104" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="92" y="104" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="120" y="104" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="148" y="104" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="176" y="104" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="36" y="128" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="64" y="128" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="92" y="128" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="120" y="128" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="148" y="128" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="176" y="128" width="28" height="24" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="92" y="80" width="28" height="24" fill="#f3d67c" fill-opacity="0.32" stroke="#f3d67c" stroke-width="2.2"/><text x="20" y="108" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" fill="#b9c3bb">4</text><text x="120" y="176" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" fill="#ecefe9">4 &#215; 6 &#215; 512</text><text x="120" y="198" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" fill="#b9c3bb">H=4, W=6, C=512</text><line x1="242" y1="104" x2="316" y2="104" stroke="#f3d67c" stroke-width="2" marker-end="url(#arr2-y)"/><text x="279" y="92" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" fill="#f3d67c">reshape</text><text x="415" y="24" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600" fill="#ecefe9">Encoder states (24 &#215; 512)</text><rect x="330" y="44" width="170" height="26" rx="4" fill="#212925" stroke="#a4c8ea" stroke-width="1.4"/><text x="415" y="62" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" fill="#ecefe9">h&#8321;  (512 values)</text><rect x="330" y="76" width="170" height="26" rx="4" fill="#f3d67c" fill-opacity="0.18" stroke="#f3d67c" stroke-width="1.8"/><text x="415" y="94" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" fill="#f3d67c">h&#11388; (512 values)</text><text x="415" y="124" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="16" fill="#b9c3bb">&#8942;</text><rect x="330" y="132" width="170" height="26" rx="4" fill="#212925" stroke="#a4c8ea" stroke-width="1.4"/><text x="415" y="150" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" fill="#ecefe9">h&#8322;&#8324;  (512 values)</text><text x="415" y="181" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" fill="#a4c8ea">n = 4 &#215; 6 = 24 vectors</text><text x="415" y="201" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" fill="#b9c3bb">each of length C = 512</text><line x1="506" y1="101" x2="554" y2="101" stroke="#909c94" stroke-width="1.8" marker-end="url(#arr2-m)"/><rect x="558" y="72" width="122" height="58" rx="8" fill="#212925" stroke="#f3d67c" stroke-width="1.6"/><text x="619" y="96" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" font-weight="600" fill="#f3d67c">Attention</text><text x="619" y="117" text-anchor="middle" font-family="system-ui, -apple-system, sans-serif" font-size="15" fill="#ecefe9">decoder</text></svg><figcaption>Each cell in the 4 by 6 spatial grid keeps all 512 channel values and becomes one encoder state vector $h_j$.</figcaption></figure>

**Worked example.** Suppose the final convolutional block outputs a feature map of shape $4 \times 6 \times 512$.
- Number of encoder states: $n = 4 \times 6 = 24$ (do not add $4 + 6 = 10$, and do not answer $512$).
- Dimension of each encoder state: $C = 512$ (do not answer $24$, and do not flatten the whole map to $4 \times 6 \times 512 = 12288$).

## Counting parameters in a captioning model

Some questions connect a CNN encoder directly to a Vanilla RNN decoder via **Global Average Pooling (GAP)** and ask for the total number of trainable parameters. Break the model into four parts and sum them.

### How CNN filters, GAP, and RNN shapes connect

1. **Convolution layer:** $K$ filters of size $k_h \times k_w$ on an input with $C_{\text{in}}$ channels hold $K \times (k_h \times k_w \times C_{\text{in}})$ weights. Add $K$ only if the prompt says bias is included.
2. **Global Average Pooling (GAP):** averages each feature map into one number. It has **0** trainable parameters and outputs a vector of length $K$. When that vector initializes the RNN state $s_0$, it fixes the RNN hidden size to $d_h = K$.
3. **Vanilla RNN decoder** with input size $d_x$, hidden size $d_h$, and recurrence $s_t = \sigma(U x_t + W s_{t-1} + b)$:
   - Input-to-hidden matrix $U \in \mathbb{R}^{d_h \times d_x}$: $d_h \times d_x$ parameters.
   - Hidden-to-hidden matrix $W \in \mathbb{R}^{d_h \times d_h}$: $d_h \times d_h$ parameters.
   - Bias $b \in \mathbb{R}^{d_h}$: $d_h$ parameters (when enabled).
4. **Output softmax layer** mapping $\mathbb{R}^{d_h} \to \mathbb{R}^{V}$ (vocabulary size $V$): $V \times d_h$ weights, plus $V$ biases (when enabled).

### Worked example

Consider an RGB image ($C_{\text{in}} = 3$) passed through a CNN with $K = 4$ filters of size $3 \times 3$ (no bias), then GAP, feeding $s_0$ into a Vanilla RNN with input $x_t \in \mathbb{R}^5$ (bias enabled), and an output softmax layer of vocabulary size $V = 6$ (bias enabled).

- CNN encoder (no bias): $4 \times (3 \times 3 \times 3) = 4 \times 27 = 108$.
- GAP: $0$ trainable parameters. It outputs $s_0 \in \mathbb{R}^4$, so $d_h = 4$.
- Vanilla RNN decoder ($d_x = 5$, $d_h = 4$, with bias): $U = 4 \times 5 = 20$, $W = 4 \times 4 = 16$, $b = 4$. Subtotal: $20 + 16 + 4 = 40$.
- Output layer ($d_h = 4 \to V = 6$, with bias): weights $= 6 \times 4 = 24$, bias $= 6$. Subtotal: $24 + 6 = 30$.
- Grand total: $108 + 0 + 40 + 30 = 178$.

Check the prompt's bias note carefully for each layer. Adding CNN biases here would wrongly add $4$ and give $182$.

{{pyq:6406531862735}}

## Do not lose marks here

- **Applying $\tanh$ after summing instead of element-wise:** For $z = [1.5, 1.5]^\top$, $\tanh(1.5) + \tanh(1.5) = 1.8103$ is right; $\tanh(1.5 + 1.5) = \tanh(3.0) = 0.9951$ is wrong.
- **Dividing raw scores instead of exponentiated scores:** For scores $[1.3673, 0.9951, 0]$, softmax gives $\alpha_{t1} = 3.9246 / 7.6295 = 0.5144$, not $1.3673 / 2.3623 = 0.5788$.
- **Rounding attention weights too early:** Rounding $[0.5144, 0.3545, 0.1311]$ to $[0.51, 0.35, 0.13]$ before computing $c_t$ shifts the element sum from $1.09$ to $1.08$. Keep four or more decimal places until the final answer.
- **Forgetting to sum all entries of $c_t$:** Read whether the question asks for one coordinate (such as $c_{t,1}$) or the sum of all coordinates of $c_t$.
- **Mixing up feature map count and vector length:** For an $H \times W \times C$ map ($4 \times 6 \times 512$), there are $H \times W = 24$ encoder states (not $H + W = 10$ and not $512$), each of dimension $C = 512$ (not $12288$).
- **Forgetting the recurrent matrix $W$ or misreading bias rules:** In a Vanilla RNN, $W$ adds $d_h \times d_h$ parameters. Follow the prompt on which layers include bias, and always count $0$ parameters for GAP.
- **Blaming vocabulary size for long-sentence degradation:** Fixed vocabulary size limits which words exist, not how many tokens the decoder can output. Long-sentence degradation comes from the fixed-size bottleneck vector $s_0$.

## Two-minute recap

- A vanilla encoder-decoder passes only $s_0 = h_T$ to the decoder, creating an information bottleneck on long inputs.
- Attention avoids that bottleneck by computing a fresh weighted sum $c_t = \sum_j \alpha_{tj} h_j$ from all encoder states at every decoder step $t$.
- In additive attention, compute $e_{jt} = V_{\text{att}}^\top \tanh(U_{\text{att}} s_{t-1} + W_{\text{att}} h_j)$ with $\tanh$ applied element-wise, then apply softmax to get $\alpha_{tj}$, then form $c_t$.
- Because $\exp(\cdot)$ is strictly increasing, the highest score $e_{jt}$ always gets the highest weight $\alpha_{tj}$.
- In batched RNN encoder-decoder training, one batch takes $T_{\text{in}}$ encoder steps and $T_{\text{out}}$ decoder steps, not $B \cdot T_{\text{in}}$ and $B \cdot T_{\text{out}}$. (One May 2024 key did multiply by $B$, so check how the question defines a step.)
- An $H \times W \times C$ convolutional feature map gives $H \times W$ spatial encoder states, each of dimension $C$.
- In a CNN-GAP-RNN captioning model, GAP has $0$ parameters and sets the RNN hidden size $d_h$ to the number of CNN filters $K$.

## Key terms

- **Encoder-decoder (seq2seq)**: A neural architecture that reads an input sequence into hidden states and generates an output sequence one token at a time.
- **Encoder**: The part of a seq2seq model that processes the input sequence or image into hidden state vectors.
- **Decoder**: The part of a seq2seq model that generates output tokens one step at a time using its own state and context from the encoder.
- **Context vector**: A vector summarizing input information for the decoder, fixed as $h_T$ without attention or computed dynamically as $c_t = \sum_j \alpha_{tj} h_j$ with attention.
- **Information bottleneck**: Quality loss on long inputs caused by compressing an entire variable-length sequence into one fixed-size vector.
- **Attention mechanism**: A module that lets the decoder assign dynamic weights to every encoder state at each output step.
- **Additive (Bahdanau) attention**: Attention that scores a decoder state against an encoder state with $V_{\text{att}}^\top \tanh(U_{\text{att}} s_{t-1} + W_{\text{att}} h_j)$.
- **Alignment score**: The unnormalized scalar $e_{jt}$ measuring how relevant encoder state $h_j$ is at decoder step $t$.
- **Attention weights**: Positive scalars $\alpha_{tj}$ summing to $1$, produced by applying softmax to the alignment scores at step $t$.
- **Hyperbolic tangent ($\tanh$)**: An element-wise activation mapping real numbers into $(-1, 1)$ with $\tanh(x) = (e^{2x} - 1)/(e^{2x} + 1)$.
- **Feature map**: A 3D convolutional output of shape $H \times W \times C$ holding $C$ filter responses at each cell of an $H \times W$ spatial grid.
- **Global Average Pooling (GAP)**: A parameter-free operation that averages each spatial feature map into one number, producing a vector of length equal to the number of filters.
- **Teacher forcing**: A training method that feeds the true previous target token into the decoder instead of its own previous prediction.
