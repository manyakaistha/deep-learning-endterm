A Transformer processes every token in a sequence at the same time using attention, which lets each token compare itself directly against every other token without reading them one by one. In the end term, this topic is worth heavy marks and tests four concrete skills: tracking matrix shapes in both row and column layouts, computing scaled dot-product attention by hand, counting weights and scores accurately, and knowing how encoder, decoder, causal masking, and multi-head attention work.

:::pre You need
- Matrix multiplication shapes, transpose, dot products, exponentials, and softmax: see [the maths page](learn-foundations.html) if any feel rusty.
- Word embeddings as numeric vectors of length $d_{\text{model}}$: see [the embeddings page](learn-embeddings.html) if needed.
- How an RNN steps through time sequentially: see [the RNN page](learn-rnn.html) for the comparison questions.
- A linear layer from $m$ inputs to $n$ outputs has $m \times n$ weights and, when biases are included, $n$ biases.
:::

## What gets asked

Counts below cover the 10 end-term papers from May 2024 to May 2026.

| Question pattern | Papers (of 10) | Total marks | Typical marks |
| :--- | :--- | :--- | :--- |
| Self-attention computed by hand | 2 | 16 | 2 to 3 per part |
| Multi-head attention parameter count | 3 | 7 | 2 to 3 |
| Multi-head attention concepts | 3 | 7 | 2 to 3 |
| Matching attention types (encoder, masked, cross, FFN) | 2 | 6 | 3 |
| Total attention scores computed | 2 | 5 | 2 to 3 |
| Transformer versus RNN | 2 | 5 | 2 to 3 |
| Encoder-decoder concepts | 2 | 5 | 2 to 3 |
| Input, $Q$, $K$, and $V$ matrix shapes | 1 | 4 | 2 |
| Scaled dot-product output shape or element count | 2 | 4 | 2 |
| Full decoder parameter count | 2 | 4 | 2 |
| $Q, K, V$ projection parameters | 1 | 3 | 3 |
| Feed-forward network (FFN) parameters | 2 | 3 | 1 to 2 |
| Causal mask matrix properties | 1 | 3 | 3 |
| How self-attention weights are formed | 1 | 3 | 3 |
| Self-attention versus a dense layer | 1 | 2 | 2 |

## Reading matrix shapes and telling the two layouts apart

Before you multiply a single number, check how the question stores tokens inside the input matrix $X$ (sometimes written $H$). Exam papers switch between two valid conventions: tokens as rows, and tokens as columns. Mixing them up ruins shape questions and hand calculations alike.

### Prerequisite: matrix multiplication shapes and transpose

For a matrix product $AB$ to exist, the inner dimensions must match: $(m \times n)(n \times p) \to (m \times p)$. The transpose $A^T$ flips rows and columns, so an $(m \times n)$ matrix becomes $(n \times m)$. A dot product between two vectors $u$ and $v$ of equal length multiplies matching entries and adds them up: for $u = [2, -1, 3]$ and $v = [4, 2, 1]$, we get $u \cdot v = 2(4) + (-1)(2) + 3(1) = 8 - 2 + 3 = 9$.

For a matrix product example, take $A$ of shape $3 \times 2$ and $B$ of shape $2 \times 3$:

$$A = \begin{bmatrix} 1 & 2 \\ 3 & 0 \\ 1 & -1 \end{bmatrix}, \quad B = \begin{bmatrix} 2 & 0 & 1 \\ 1 & 3 & -1 \end{bmatrix} \implies AB = \begin{bmatrix} 4 & 6 & -1 \\ 6 & 0 & 3 \\ 1 & -3 & 2 \end{bmatrix}.$$

Entry $(1, 1)$ is row 1 of $A$ dotted with column 1 of $B$: $1(2) + 2(1) = 4$. The result has shape $3 \times 3$.

### How to spot which layout a paper uses

Let $T$ (or $t$ or $N$) be the number of tokens, $d_{\text{model}}$ be the embedding dimension, $d_k = d_q$ be the query and key width, and $d_v$ be the value width. Look at the first clue the question gives you:

| Clue in the question | Row layout (tokens as rows) | Column layout (tokens as columns) |
| :--- | :--- | :--- |
| Shape of input $X$ (or $H$) | $T \times d_{\text{model}}$ | $d_{\text{model}} \times T$ |
| Projection equation | $Q = X W_Q$ (right-multiply) | $Q = W_Q X$ (left-multiply) |
| Shape of $W_Q, W_K$ | $d_{\text{model}} \times d_k$ | $d_k \times d_{\text{model}}$ |
| Shape of $W_V$ | $d_{\text{model}} \times d_v$ | $d_v \times d_{\text{model}}$ |
| Score matrix | $Q K^T$ | $Q^T K$ |
| Value matrix at the end | $\operatorname{softmax}(\cdot) V$ | $\operatorname{softmax}(\cdot) V^T$ |

Every single clue locks together. If $W_Q$ has $d_{\text{model}}$ rows, then $X$ must sit on the left with $d_{\text{model}}$ columns ($X \in \mathbb{R}^{T \times d_{\text{model}}}$), and scores are $Q K^T$. If the formula prints $Q^T K$ and $V^T$, then tokens are columns ($X \in \mathbb{R}^{d_{\text{model}} \times T}$), and $W_Q$ sits on the left ($Q = W_Q X$). Notice that $Q$ and $K$ must share the same width $d_k$ so their dot product works, while $V$ is free to have a different width $d_v$.

<figure>
<svg viewBox="0 0 700 320" role="img" aria-label="Comparison of row-vector and column-vector attention matrix layouts">
  <defs>
    <marker id="arr1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#909c94"/>
    </marker>
  </defs>
  <text x="20" y="34" fill="#f3d67c" font-size="16" font-weight="600">Row layout (tokens as rows): right-multiply X W, scores Q Kᵀ</text>
  <rect x="20" y="54" width="88" height="68" rx="6" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="64" y="83" fill="#ecefe9" font-size="16" font-weight="600" text-anchor="middle">X</text>
  <text x="64" y="106" fill="#b9c3bb" font-size="15" text-anchor="middle">T × d</text>
  <line x1="108" y1="88" x2="168" y2="88" stroke="#909c94" stroke-width="1.8" marker-end="url(#arr1)"/>
  <text x="138" y="76" fill="#f3d67c" font-size="15" text-anchor="middle">X W</text>
  <rect x="172" y="54" width="136" height="68" rx="6" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="240" y="83" fill="#ecefe9" font-size="15" text-anchor="middle">Q, K: T × dₖ</text>
  <text x="240" y="106" fill="#b9c3bb" font-size="15" text-anchor="middle">V: T × dᵥ</text>
  <line x1="308" y1="88" x2="344" y2="88" stroke="#909c94" stroke-width="1.8" marker-end="url(#arr1)"/>
  <rect x="348" y="54" width="110" height="68" rx="6" fill="#212925" stroke="#f3d67c" stroke-width="1.8"/>
  <text x="403" y="83" fill="#f3d67c" font-size="16" font-weight="600" text-anchor="middle">Q Kᵀ</text>
  <text x="403" y="106" fill="#b9c3bb" font-size="15" text-anchor="middle">T × T</text>
  <line x1="458" y1="88" x2="554" y2="88" stroke="#909c94" stroke-width="1.8" marker-end="url(#arr1)"/>
  <text x="506" y="76" fill="#ecefe9" font-size="15" text-anchor="middle">softmax</text>
  <text x="506" y="110" fill="#b9c3bb" font-size="15" text-anchor="middle">× V</text>
  <rect x="558" y="54" width="122" height="68" rx="6" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="619" y="83" fill="#ecefe9" font-size="16" font-weight="600" text-anchor="middle">Output</text>
  <text x="619" y="106" fill="#b9c3bb" font-size="15" text-anchor="middle">T × dᵥ</text>
  <line x1="20" y1="146" x2="680" y2="146" stroke="#46534c" stroke-width="1" stroke-dasharray="4 4"/>
  <text x="20" y="180" fill="#a4c8ea" font-size="16" font-weight="600">Column layout (tokens as columns): left-multiply W X, scores Qᵀ K</text>
  <rect x="20" y="200" width="88" height="68" rx="6" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="64" y="229" fill="#ecefe9" font-size="16" font-weight="600" text-anchor="middle">X</text>
  <text x="64" y="252" fill="#b9c3bb" font-size="15" text-anchor="middle">d × T</text>
  <line x1="108" y1="234" x2="168" y2="234" stroke="#909c94" stroke-width="1.8" marker-end="url(#arr1)"/>
  <text x="138" y="222" fill="#a4c8ea" font-size="15" text-anchor="middle">W X</text>
  <rect x="172" y="200" width="136" height="68" rx="6" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="240" y="229" fill="#ecefe9" font-size="15" text-anchor="middle">Q, K: dₖ × T</text>
  <text x="240" y="252" fill="#b9c3bb" font-size="15" text-anchor="middle">V: dᵥ × T</text>
  <line x1="308" y1="234" x2="344" y2="234" stroke="#909c94" stroke-width="1.8" marker-end="url(#arr1)"/>
  <rect x="348" y="200" width="110" height="68" rx="6" fill="#212925" stroke="#a4c8ea" stroke-width="1.8"/>
  <text x="403" y="229" fill="#a4c8ea" font-size="16" font-weight="600" text-anchor="middle">Qᵀ K</text>
  <text x="403" y="252" fill="#b9c3bb" font-size="15" text-anchor="middle">T × T</text>
  <line x1="458" y1="234" x2="554" y2="234" stroke="#909c94" stroke-width="1.8" marker-end="url(#arr1)"/>
  <text x="506" y="222" fill="#ecefe9" font-size="15" text-anchor="middle">softmax</text>
  <text x="506" y="256" fill="#b9c3bb" font-size="15" text-anchor="middle">× Vᵀ</text>
  <rect x="558" y="200" width="122" height="68" rx="6" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="619" y="229" fill="#ecefe9" font-size="16" font-weight="600" text-anchor="middle">Output</text>
  <text x="619" y="252" fill="#b9c3bb" font-size="15" text-anchor="middle">T × dᵥ</text>
  <text x="350" y="302" fill="#b9c3bb" font-size="15" text-anchor="middle">Both layouts produce a T × T score matrix and the same T × dᵥ attention output.</text>
</svg>
<figcaption>Row layout (yellow) and column layout (blue) differ in how matrices are oriented, yet produce the same score matrix and output shape.</figcaption>
</figure>

**Worked example.** Suppose $T = 4$ tokens, $d_{\text{model}} = 6$, $h = 2$ heads, $d_k = d_{\text{model}} / h = 3$, and $d_v = 5$.

- In row layout: $X$ is $4 \times 6$, $W_Q$ is $6 \times 3$, and $W_V$ is $6 \times 5$. Then $Q = X W_Q$ is $4 \times 3$, $V = X W_V$ is $4 \times 5$, $Q K^T$ is $(4 \times 3)(3 \times 4) = 4 \times 4$, and $\operatorname{softmax}(\cdot) V$ is $(4 \times 4)(4 \times 5) = 4 \times 5$ ($20$ elements).
- In column layout: $X$ is $6 \times 4$, $W_Q$ is $3 \times 6$, and $W_V$ is $5 \times 6$. Then $Q = W_Q X$ is $3 \times 4$, $V = W_V X$ is $5 \times 4$, $Q^T K$ is $(4 \times 3)(3 \times 4) = 4 \times 4$, and $\operatorname{softmax}(\cdot) V^T$ is $(4 \times 4)(4 \times 5) = 4 \times 5$ ($20$ elements).

{{pyq:6406532135789}}

## Computing scaled dot-product self-attention by hand

Think of self-attention as a soft dictionary lookup. Each token makes three vectors from its embedding: a **query** $q_i$ (what this token is looking for), a **key** $k_j$ (what token $j$ offers to match against), and a **value** $v_j$ (the content token $j$ passes forward). You score every pair $(q_i, k_j)$ with a dot product, never by sending a single token's raw embedding straight into softmax.

$$\operatorname{Attention}(Q, K, V) = \operatorname{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V \qquad \text{(row layout)}$$

In column layout, replace $Q K^T$ with $Q^T K$ and $V$ with $V^T$. In both layouts, softmax runs across each **row**, so each query's attention weights $\alpha_{ij}$ are positive and sum to $1$:

$$\alpha_{ij} = \frac{\exp(q_i \cdot k_j / \sqrt{d_k})}{\sum_{m=1}^{T} \exp(q_i \cdot k_m / \sqrt{d_k})}, \qquad z_i = \sum_{j=1}^{T} \alpha_{ij} v_j.$$

**Why scaling by $\sqrt{d_k}$ matters.** If entries of $q$ and $k$ have mean $0$ and variance $1$, their dot product sums $d_k$ products, so its variance is $d_k$ and its standard deviation is $\sqrt{d_k}$. For $d_k = 64$, the standard deviation is $8$. Large dot products push softmax toward $0$ and $1$, where gradients vanish. Dividing by $\sqrt{d_k}$ restores variance $1$.

**Worked example.** Let $T = 2$, $d_{\text{model}} = 2$, $d_k = 2$ (row layout):

$$X = \begin{bmatrix} 1 & 0 \\ 0 & 2 \end{bmatrix}, \quad W_Q = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}, \quad W_K = \begin{bmatrix} 2 & 0 \\ 1 & 1 \end{bmatrix}, \quad W_V = \begin{bmatrix} 1 & 2 \\ 3 & 0 \end{bmatrix}.$$

1. Project $Q = X W_Q$, $K = X W_K$, and $V = X W_V$:
   $$Q = \begin{bmatrix} 1 & 1 \\ 0 & 2 \end{bmatrix}, \quad K = \begin{bmatrix} 2 & 0 \\ 2 & 2 \end{bmatrix}, \quad V = \begin{bmatrix} 1 & 2 \\ 6 & 0 \end{bmatrix}.$$
2. Compute raw dot-product scores $Q K^T$:
   $$Q K^T = \begin{bmatrix} 1 & 1 \\ 0 & 2 \end{bmatrix} \begin{bmatrix} 2 & 2 \\ 0 & 2 \end{bmatrix} = \begin{bmatrix} 2 & 4 \\ 0 & 4 \end{bmatrix}.$$
   Query 1 scores $2$ with token 1 and $4$ with token 2.
3. Divide every score by $\sqrt{d_k} = \sqrt{2} \approx 1.4142$:
   $$\frac{Q K^T}{\sqrt{2}} \approx \begin{bmatrix} 1.4142 & 2.8284 \\ 0.0000 & 2.8284 \end{bmatrix}.$$
4. Apply row-wise softmax. For row 1: $e^{1.4142} \approx 4.1133$ and $e^{2.8284} \approx 16.9188$; sum $\approx 21.0321$. So $\alpha_{11} = 4.1133 / 21.0321 \approx 0.1956$ and $\alpha_{12} \approx 0.8044$. For row 2: $e^0 = 1$ and $e^{2.8284} \approx 16.9188$; sum $\approx 17.9188$. So $\alpha_{21} \approx 0.0558$ and $\alpha_{22} \approx 0.9442$. (Without dividing by $\sqrt{2}$, row 1 would be $[0.1192, 0.8808]$, noticeably sharper.)
5. Multiply weights by $V$ to get outputs:
   $$z_1 \approx 0.1956\,[1, 2] + 0.8044\,[6, 0] = [5.0220,\; 0.3912].$$
   With unrounded intermediate weights, $z_1 \approx [5.022, 0.391]$ (component sum $5.4133$) and $z_2 \approx [5.721, 0.112]$ (component sum $5.8326$).

:::key Check column layout gives the same numbers
Transpose every matrix in the example above to switch to column layout: $X_{\text{col}} = X^T$, $W_{Q,\text{col}} = W_Q^T$, and so on. Then $Q_{\text{col}} = W_{Q,\text{col}} X_{\text{col}}$ is $Q^T$, so $Q_{\text{col}}^T K_{\text{col}}$ equals the exact same $\begin{bmatrix} 2 & 4 \\ 0 & 4 \end{bmatrix}$, and $\operatorname{softmax}(\cdot) V_{\text{col}}^T$ produces the exact same $z_1$ and $z_2$.
:::

{{pyq:6406532266909}}

{{widget:attention}}

## Counting attention scores, QKV weights, and dense baselines

Exams often give you extra variables such as embedding dimension $D$ to test whether you know which quantities actually depend on sequence length $N$ (or $T$).

- **Attention scores (or weights) in one forward pass:** Each head compares every query token against every key token, forming a $T \times T$ grid of scalars. For batch size $B$, heads $h$, and sequence length $T$:
  $$\text{Total scores} = B \times h \times T^2.$$
  For a single sequence and single head, that is $N^2$. The embedding dimension $D$ changes the cost of computing each dot product, not the count of weights.
- **Single-head $Q, K, V$ projection parameters:** Three separate linear maps from $\mathbb{R}^D \to \mathbb{R}^D$ each store $D^2$ weights and $D$ biases (if biases are included):
  $$\text{QKV params} = 3(D^2 + D) = 3D^2 + 3D.$$
  Sequence length $N$ does not appear because the same three weight matrices are reused at every token position.
- **Shallow fully connected (dense) baseline:** A single dense layer mapping all $DN$ input numbers to all $DN$ output numbers connects every input to every output, giving $(DN)(DN) = D^2 N^2$ weights plus $DN$ biases:
  $$\text{Dense params} = D^2 N^2 + DN.$$

**Worked example.** Set $B = 3$, $h = 4$, $T = 5$, and $D = 16$. One head on one sequence produces $5^2 = 25$ attention scores. Across $4$ heads that is $4 \times 25 = 100$. Across batch size $3$ that is $3 \times 100 = 300$ scores. Now compare parameter counts with $D = 4$ and $N = 5$ (including biases): the $Q, K, V$ maps hold $3(4^2) + 3(4) = 48 + 12 = 60$ parameters, whereas a shallow dense network from $20$ inputs to $20$ outputs holds $20^2 + 20 = 420$ parameters.

{{pyq:6406531859439}}

## Multi-head attention concepts

A single attention head produces one weight matrix per token, which forces it to average together different kinds of relationships. **Multi-head attention (MHA)** runs $h$ independent heads in parallel inside the **same** layer. Each head $i$ has its own learned matrices $W_i^Q, W_i^K, W_i^V$, so different heads attend to different representation subspaces (for example, syntax in one head and pronoun links in another).

Their outputs are **concatenated** side by side (not averaged) and passed through one output projection $W_O$:

$$\operatorname{MHA}(Q, K, V) = \operatorname{Concat}(\text{head}_1, \dots, \text{head}_h)\, W_O.$$

Keep four facts straight for MCQ and MSQ questions:

1. **No shared projections.** If all heads shared the same $W^Q, W^K, W^V$, every head would compute identical weights and outputs, collapsing multi-head attention into single-head attention.
2. **Sequence length never shrinks.** If the input has $T$ tokens, each head returns $T$ vectors, and the concatenated output still has $T$ vectors. Standard MHA shrinks the **feature width** per head ($d_k = d_{\text{model}} / h$), not the token count $T$.
3. **Heads run inside one layer, not across layers.** Stacked Transformer layers execute sequentially from bottom to top; multiple heads run side by side inside a single layer.
4. **Fixed $d_{\text{model}}$ keeps $Q, K, V$ parameters constant.** When $d_k = d_v = d_{\text{model}} / h$, total $Q, K, V$ weights equal $h \times 3 \times (d_{\text{model}} \cdot d_{\text{model}}/h) = 3 d_{\text{model}}^2$, regardless of $h$.

{{pyq:6406532135781}}

## Counting parameters in multi-head attention, FFN, and decoders

Parameter questions become automatic once you list every weight matrix and check three words in the prompt: whether **biases** are included, whether **$d_v$ equals $d_k$**, and whether **$W_O$** is included.

- **Multi-head attention (ignoring bias):** Each of the $h$ heads has $W_i^Q$ ($d_{\text{model}} d_k$), $W_i^K$ ($d_{\text{model}} d_k$), and $W_i^V$ ($d_{\text{model}} d_v$). One output matrix $W_O$ maps the concatenated width $h d_v$ back to $d_{\text{model}}$:
  $$\text{MHA params} = h\,(2 d_{\text{model}} d_k + d_{\text{model}} d_v) + d_{\text{model}} (h d_v).$$
  In the standard case where $d_k = d_v = d_{\text{model}} / h$, this simplifies to $3 d_{\text{model}}^2 + d_{\text{model}}^2 = 4 d_{\text{model}}^2$.
- **Position-wise feed-forward network (FFN):** Applies $\max(0, x W_1 + b_1) W_2 + b_2$ to each token separately. ReLU has zero parameters.
  $$\text{FFN params} = \underbrace{d_{\text{model}} d_{\text{ff}} + d_{\text{ff}}}_{W_1,\; b_1} + \underbrace{d_{\text{ff}} d_{\text{model}} + d_{\text{model}}}_{W_2,\; b_2}.$$
  Without biases, that is $2 d_{\text{model}} d_{\text{ff}}$.
- **Full decoder stack ($L$ layers):** Each decoder layer contains **two** MHA sublayers (masked self-attention plus cross-attention) and **one** FFN:
  $$\text{Decoder params} = L \times \bigl(2 \times \text{MHA} + \text{FFN}\bigr).$$

**Worked example (all three blocks).**

1. **MHA with $d_v \neq d_k$ (no bias):** Let $d_{\text{model}} = 32$, $h = 4$, $d_k = 8$, and $d_v = 6$. One head has $W_Q$ ($32 \times 8 = 256$), $W_K$ ($256$), and $W_V$ ($32 \times 6 = 192$), totalling $704$. Four heads give $4 \times 704 = 2{,}816$. Add $W_O$ of shape $32 \times (4 \times 6) = 32 \times 24 = 768$. Total: $2{,}816 + 768 = 3{,}584$. (By contrast, if $d_v = d_k = 8$ with $d_{\text{model}} = 64$ and $h = 8$, the shortcut gives $4 \times 64^2 = 16{,}384$.)
2. **FFN (with bias):** Let $d_{\text{model}} = 8$ and $d_{\text{ff}} = 32$. Then $W_1 = 256$, $b_1 = 32$, $W_2 = 256$, $b_2 = 8$. Total: $256 + 32 + 256 + 8 = 552$ (or $512$ without biases).
3. **Full decoder (no bias):** Let $L = 2$, $d_{\text{model}} = 12$, $h = 3$, $d_k = d_v = 4$, and $d_{\text{ff}} = 24$. One MHA block has $3(3 \times 12 \times 4) = 432$ for $Q, K, V$ plus $12 \times 12 = 144$ for $W_O$, giving $576$. Two MHA blocks give $1{,}152$. One FFN gives $2 \times 12 \times 24 = 576$. One layer totals $1{,}728$, so $2$ layers total $3{,}456$. If a question explicitly states that head concatenation uses no extra $W_O$ matrix, drop $144$ per MHA block: one MHA is $432$, one layer is $2(432) + 576 = 1{,}440$, and $2$ layers total $2{,}880$.

{{pyq:6406532266902}}

{{pyq:6406532135791}}

## Encoder, decoder, causal masking, and cross-attention

A standard Transformer stacks two halves (see [the seq2seq page](learn-seq2seq.html) for the broader encoder-decoder setup). The **encoder** reads the full source sequence at once and builds continuous representations. The **decoder** generates target tokens one step at a time while consulting those encoder representations.

Three attention sublayers appear across the two halves:

1. **Encoder self-attention (unmasked):** Every source token attends to every source token. There are no future tokens to hide.
2. **Decoder masked self-attention (causal):** Position $i$ may attend only to positions $j \le i$ (earlier tokens and itself). To enforce this, add a mask matrix $M \in \mathbb{R}^{t \times t}$ to the scaled scores **before** softmax:
   $$M_{ij} = \begin{cases} 0 & \text{if } j \le i \quad \text{(allowed)}, \\ -\infty & \text{if } j > i \quad \text{(forbidden)}. \end{cases}$$
   Because $e^{-\infty} = 0$, future positions get zero weight after softmax. Every diagonal entry has $j = i$, so $M_{ii} = 0$, and the sum of the diagonal is $\sum_{i=1}^{t} M_{ii} = 0$.
3. **Encoder-decoder cross-attention:** Bridges the two halves. **Queries ($Q$)** come from the decoder; **keys ($K$) and values ($V$)** come from the encoder output. Each head still keeps its own separate projection matrices.

<figure>
<svg viewBox="0 0 700 374" role="img" aria-label="Transformer encoder and decoder layer connections including masked self-attention and cross-attention">
  <defs>
    <marker id="arr2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#909c94"/>
    </marker>
    <marker id="arr2a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#a4c8ea"/>
    </marker>
  </defs>
  <text x="159" y="28" fill="#a4c8ea" font-size="16" font-weight="600" text-anchor="middle">Encoder layer</text>
  <rect x="22" y="42" width="274" height="276" rx="10" fill="none" stroke="#46534c" stroke-width="1.5" stroke-dasharray="6 5"/>
  <rect x="38" y="106" width="242" height="60" rx="6" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="159" y="132" fill="#ecefe9" font-size="15" font-weight="600" text-anchor="middle">Position-wise FFN</text>
  <text x="159" y="153" fill="#b9c3bb" font-size="15" text-anchor="middle">same MLP per token</text>
  <line x1="159" y1="214" x2="159" y2="170" stroke="#909c94" stroke-width="1.8" marker-end="url(#arr2)"/>
  <rect x="38" y="216" width="242" height="62" rx="6" fill="#212925" stroke="#a4c8ea" stroke-width="1.8"/>
  <text x="159" y="242" fill="#ecefe9" font-size="15" font-weight="600" text-anchor="middle">Self-attention</text>
  <text x="159" y="264" fill="#b9c3bb" font-size="15" text-anchor="middle">unmasked: all source tokens</text>
  <line x1="159" y1="336" x2="159" y2="282" stroke="#909c94" stroke-width="1.8" marker-end="url(#arr2)"/>
  <text x="159" y="358" fill="#ecefe9" font-size="15" text-anchor="middle">Source tokens</text>
  <text x="528" y="28" fill="#f3d67c" font-size="16" font-weight="600" text-anchor="middle">Decoder layer</text>
  <rect x="378" y="42" width="300" height="276" rx="10" fill="none" stroke="#46534c" stroke-width="1.5" stroke-dasharray="6 5"/>
  <rect x="394" y="64" width="268" height="58" rx="6" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="528" y="89" fill="#ecefe9" font-size="15" font-weight="600" text-anchor="middle">Position-wise FFN</text>
  <text x="528" y="110" fill="#b9c3bb" font-size="15" text-anchor="middle">same MLP per token</text>
  <line x1="528" y1="150" x2="528" y2="126" stroke="#909c94" stroke-width="1.8" marker-end="url(#arr2)"/>
  <rect x="394" y="152" width="268" height="60" rx="6" fill="#212925" stroke="#f3d67c" stroke-width="1.8"/>
  <text x="528" y="177" fill="#ecefe9" font-size="15" font-weight="600" text-anchor="middle">Cross-attention</text>
  <text x="528" y="199" fill="#b9c3bb" font-size="15" text-anchor="middle">Q: decoder · K, V: encoder</text>
  <line x1="528" y1="238" x2="528" y2="216" stroke="#909c94" stroke-width="1.8" marker-end="url(#arr2)"/>
  <text x="542" y="232" fill="#f3d67c" font-size="15">Q</text>
  <rect x="394" y="240" width="268" height="60" rx="6" fill="#212925" stroke="#f3d67c" stroke-width="1.8"/>
  <text x="528" y="265" fill="#ecefe9" font-size="15" font-weight="600" text-anchor="middle">Masked self-attention</text>
  <text x="528" y="287" fill="#b9c3bb" font-size="15" text-anchor="middle">future logits = −∞</text>
  <line x1="528" y1="336" x2="528" y2="304" stroke="#909c94" stroke-width="1.8" marker-end="url(#arr2)"/>
  <text x="528" y="358" fill="#ecefe9" font-size="15" text-anchor="middle">Target tokens so far</text>
  <path d="M 159 106 L 159 74 L 318 74 L 318 182 L 390 182" fill="none" stroke="#a4c8ea" stroke-width="2" marker-end="url(#arr2a)"/>
  <text x="328" y="132" fill="#a4c8ea" font-size="15" font-weight="600">K, V</text>
</svg>
<figcaption>Encoder self-attention sees all source tokens, decoder self-attention blocks future tokens, and cross-attention pulls $K$ and $V$ from the encoder using decoder $Q$.</figcaption>
</figure>

**Worked example (causal mask, $t = 3$).** Start with scaled scores $S = \begin{bmatrix} 1.0 & 2.0 & 3.0 \\ 0.5 & 1.5 & 2.5 \\ 1.0 & 1.0 & 1.0 \end{bmatrix}$ and add $M = \begin{bmatrix} 0 & -\infty & -\infty \\ 0 & 0 & -\infty \\ 0 & 0 & 0 \end{bmatrix}$. After row-wise softmax, row 1 becomes $[1.0000, 0, 0]$. Row 2 keeps $e^{0.5} \approx 1.6487$ and $e^{1.5} \approx 4.4817$ (sum $\approx 6.1304$), becoming $[0.2689, 0.7311, 0]$. Row 3 sees all three tokens equally: $[0.3333, 0.3333, 0.3333]$. The diagonal sum of $M$ is $0 + 0 + 0 = 0$.

{{pyq:6406532135782}}

{{pyq:6406531862729}}

{{widget:transformer}}

## Why Transformers replace RNNs for training

An RNN must finish hidden state $h_{t-1}$ before it can compute $h_t$, forcing $O(T)$ sequential steps during training. A Transformer replaces recurrence with self-attention matrix multiplies, so all $T$ token positions are computed in parallel ($O(1)$ sequential steps) during training when the whole sequence is available. On modern GPUs, that parallelism is the direct reason Transformers train much faster on long sequences.

Do not confuse speed with lower memory. Storing the $T \times T$ score matrix requires $O(T^2)$ memory and arithmetic in sequence length $T$, which is heavier than an RNN's sequential state memory.

{{pyq:6406532124753}}

## Do not lose marks here

- **Mixing row and column layouts.** With $Q = H W^Q$ and $W^Q$ of shape $64 \times 32$, $H$ is $T \times 64$ (not $64 \times T$) and scores are $Q K^T$. With $Q = W_Q X$ and $Q^T K$, $X$ is $d_{\text{model}} \times T$ and the final factor is $V^T$ (not $V$).
- **Forgetting $\sqrt{d_k}$ or running softmax down columns.** Dividing scores by $\sqrt{d_k}$ is required before row-wise softmax. Rows must sum to $1$; column sums can exceed $1$.
- **Rounding intermediate weights too early.** Keep at least 4 decimal places for $\alpha_{ij}$ before multiplying by $v_j$.
- **Dropping $W_O$ or assuming $d_v = d_k$.** Classic MHA is $4 d_{\text{model}}^2$, not $3 d_{\text{model}}^2$. If a prompt states $d_v \neq d_k$, use $d_v$ for $W_V$ and $W_O$. Only omit $W_O$ when a note explicitly says concatenation adds no parameters.
- **Dropping FFN biases or forgetting $d_{\text{ff}}$.** Bias vector $b_1$ has length $d_{\text{ff}}$ and $b_2$ has length $d_{\text{model}}$; ReLU adds $0$ parameters.
- **Multiplying weights by $N$, or multiplying scores by $D$.** $Q, K, V$ parameters depend on $D$ (not $N$). Attention score count is $B \times h \times T^2$ (not $D$).
- **Using $-\infty$ or $1$ on the causal mask diagonal.** A token always attends to itself, so additive mask entries $M_{ii}$ equal $0$ (not $-\infty$), and $\sum_i M_{ii} = 0$.
- **Swapping cross-attention inputs.** In the decoder, $Q$ comes from the decoder and $K, V$ come from the encoder, never the other way around.
- **Forgetting decoder self-attention.** Every decoder layer has masked self-attention **and** cross-attention, so count two MHA blocks per decoder layer.
- **Saying Transformers use less memory than RNNs.** Transformers win on **parallel training**, not memory ($O(T^2)$ vs RNN state).

## Two-minute recap

- Always spot the layout first: $X W_Q$ means tokens are rows ($Q K^T$, multiply by $V$); $W_Q X$ means tokens are columns ($Q^T K$, multiply by $V^T$).
- Scaled dot-product attention scores pairs with $q_i \cdot k_j / \sqrt{d_k}$, runs softmax across each row, and takes a weighted sum of value vectors $v_j$.
- Total attention scores equal $B \times h \times T^2$; embedding size $D$ does not change this count.
- $Q, K, V$ projections take $3D^2 + 3D$ parameters (with bias), while a shallow dense network from $DN$ to $DN$ takes $D^2 N^2 + DN$.
- MHA uses separate projections per head in parallel inside one layer, concatenates outputs, and projects with $W_O$: $4 d_{\text{model}}^2$ (no bias) when $d_k = d_v = d_{\text{model}}/h$.
- FFN with bias takes $2 d_{\text{model}} d_{\text{ff}} + d_{\text{ff}} + d_{\text{model}}$; each decoder layer has two MHA blocks and one FFN.
- Encoder self-attention is unmasked, decoder self-attention adds $0$ for $j \le i$ and $-\infty$ for $j > i$ (diagonal sum $0$), and cross-attention uses decoder $Q$ with encoder $K, V$.
- Transformers beat RNNs on long-sequence training speed because self-attention parallelizes across all $T$ tokens, even though it uses $O(T^2)$ memory.

## Key terms

- **Self-attention**: Mechanism that updates each token representation as a weighted average of all tokens in the same sequence using query-key similarity.
- **Query ($Q$)**: Vector representing what a token looks for when scoring other tokens.
- **Key ($K$)**: Vector representing what a token advertises so queries can score how relevant it is.
- **Value ($V$)**: Vector carrying the content averaged together using the attention weights.
- **Scaled dot-product attention**: Attention formula that divides $q_i \cdot k_j$ by $\sqrt{d_k}$ before applying row-wise softmax and multiplying by values.
- **Multi-head attention (MHA)**: Layer running $h$ independent attention heads in parallel with separate projections, then concatenating outputs and projecting with $W_O$.
- **Output projection ($W_O$)**: Weight matrix mapping concatenated multi-head outputs of width $h d_v$ back to $d_{\text{model}}$.
- **Row layout**: Matrix convention storing each token as a row ($T \times d_{\text{model}}$), using $Q = X W_Q$ and score matrix $Q K^T$.
- **Column layout**: Matrix convention storing each token as a column ($d_{\text{model}} \times T$), using $Q = W_Q X$ and score matrix $Q^T K$.
- **Causal mask**: Upper-triangular additive matrix setting future positions ($j > i$) to $-\infty$ and allowed positions ($j \le i$) to $0$ before softmax.
- **Cross-attention**: Decoder attention sublayer that takes queries from the decoder and keys and values from the encoder output.
- **Position-wise FFN**: Two-layer neural network with ReLU applied independently to each token vector after attention.
- **Encoder**: Transformer stack that reads the entire source sequence in parallel with unmasked self-attention.
- **Decoder**: Transformer stack that generates target tokens step by step using masked self-attention and cross-attention.
