Word embeddings turn each word in a text into a short vector of learned real numbers so words used in similar contexts land near each other. End-term papers treat this as the highest-mark topic: they ask you to build count tables, compute PMI and SVD sizes, count Skip-gram pairs and model parameters, run forward passes with small matrices, and take one gradient step for cross-entropy or negative sampling.

:::pre You need
- Reading basic Python lists, sets, and indices starting from `0` when a question defines a 0-based vocabulary.
- Vectors, matrix shapes, dot products, matrix multiplication, exponentials, natural and base-10 logs, derivatives, softmax, and cross-entropy: see [the maths page](learn-foundations.html).
- Cosine similarity: $\cos(a, b) = \frac{a \cdot b}{\lVert a \rVert_2 \lVert b \rVert_2}$, where $\lVert a \rVert_2 = \sqrt{\sum_i a_i^2}$ is vector length.
- Sigmoid function: $\sigma(u) = \frac{1}{1 + e^{-u}}$, which maps any real number into $(0, 1)$.
:::

## What gets asked

Counts below cover the 10 end-term papers from May 2024 to May 2026.

| Pattern | Papers (of 10) | Total marks | Typical marks per part |
| :--- | :--- | :--- | :--- |
| CBOW on a small vocabulary, several linked parts | 2 | 14 | 2 to 3 |
| Skip-gram forward pass by hand | 2 | 11 | 1 to 3 |
| Truncated SVD: shapes and storage | 3 | 10 | 2 to 3 |
| Co-occurrence counts | 3 | 9 | 3 |
| PMI and PPMI | 3 | 9 | 1 to 3 |
| Counting Skip-gram training pairs | 3 | 8 | 2 to 3 |
| Cross-entropy loss and its gradient | 2 | 5 | 2 to 3 |
| How many weights one step updates | 2 | 4 | 2 |
| Parameters with bigram inputs | 1 | 4 | 4 |
| CBOW forward pass by hand | 1 | 4 | 2 |
| Negative sampling loss | 1 | 3 | 3 |
| Negative sampling update | 1 | 3 | 3 |
| CBOW parameter count | 1 | 3 | 3 |
| Vocabulary size | 1 | 2 | 2 |
| Skip-gram parameter count | 1 | 2 | 2 |
| Embeddings compared with one-hot vectors | 1 | 2 | 2 |
| Hierarchical softmax | 1 | 2 | 2 |

Older papers (2022 to early 2024) also asked for one-hot cosine similarity sums, total negative-sampling samples, symbolic softmax gradients, and static CBOW vectors. All are covered below.

## Vocabulary, one-hot vectors, and co-occurrence

A **vocabulary** $V$ is the set of unique word types in a corpus after removing punctuation and normalizing case. Its size $\lvert V \rvert$ never counts repeated tokens. **Stop words** are common filler words removed before sliding a window when asked.

### Prerequisite: one-hot vectors and cosine similarity

A **one-hot vector** puts a single `1` at a word's index and `0` elsewhere (length $\lvert V \rvert$). Every one-hot vector has length $1$, and any two distinct words have dot product $0$.

For $\lvert V \rvert = 3$, the Cartesian product $V \times V$ has $9$ ordered pairs: $3$ self-pairs with $\cos = 1$ and $6$ distinct pairs with $\cos = 0$. The sum is $3 = \lvert V \rvert$.

One-hot vectors are sparse and treat every distinct pair as equally unrelated. **Word embeddings** are short, dense vectors learned from context so related words sit close together (they do not fix spelling or make implementation simpler).

A **co-occurrence matrix** $X$ has $m = \lvert V \rvert$ rows and $n \le \lvert V \rvert$ context columns (rectangular tables are valid when keeping a subset of contexts). Cell $X[i, j]$ counts how often context word $j$ appears within window $w$ left or right of target word $i$. Remove stop words first.

**Worked example.** Sentences: `dogs chase cats near park` and `cats chase mice near trees`; drop stop word `near`.
1. Cleaned: `['dogs', 'chase', 'cats', 'park']` and `['cats', 'chase', 'mice', 'trees']`, so $\lvert V \rvert = 6$.
2. For $w = 1$, neighbors of `chase` are (`dogs`, `cats`) and (`cats`, `mice`), giving $X[\text{chase}, \text{cats}] = 2$ and $X[\text{chase}, \text{mice}] = 1$.
3. Total directed pairs: $2(4 - 1) + 2(4 - 1) = 12$.

{{pyq:6406532135784}}

## PMI, PPMI, and truncated SVD

Raw counts reward frequent words. **Pointwise Mutual Information (PMI)** fixes this by comparing how often two words appear together against how often they would appear together if they were independent:

$$\operatorname{PMI}(w, c) = \log\!\left(\frac{P(w, c)}{P(w)P(c)}\right) = \log\!\left(\frac{\text{count}(w, c) \cdot N}{\text{count}(w)\,\text{count}(c)}\right)$$

Here $N$ is corpus size (or total directed pairs $T$ when computing from a co-occurrence matrix, using the row sum for $w$ and column sum for $c$). **Positive PMI (PPMI)** clips negative values to zero because negative ratios are noisy in finite text:

$$\operatorname{PPMI}(w, c) = \max(0,\; \operatorname{PMI}(w, c))$$

### Prerequisite: logarithms and matrix shape

Check which logarithm base the prompt specifies. If $r$ is the ratio $\frac{P(w, c)}{P(w)P(c)}$:
- $\ln(r)$ (natural log, base $e$) and $\log_{10}(r)$ (base 10) give different numbers: $\ln(20) \approx 2.9957$, while $\log_{10}(20) \approx 1.3010$.
- For any base $> 1$, $\log(r) > 0$ when $r > 1$, $\log(1) = 0$, and $\log(r) < 0$ when $0 < r < 1$.

A matrix of shape $m \times n$ has $m$ rows and $n$ columns. When you multiply $(m \times k)(k \times n)$, inner dimensions ($k$) must match and the result has outer shape $m \times n$.

**Worked example (PMI and PPMI).** Corpus size $N = 5000$. Pair $(w, c)$ has $\text{count}(w) = 40$, $\text{count}(c) = 25$, $\text{count}(w, c) = 5$.
1. Probabilities: $P(w) = 40/5000 = 0.008$, $P(c) = 25/5000 = 0.005$, $P(w, c) = 5/5000 = 0.001$.
2. Ratio: $\frac{0.001}{0.008 \times 0.005} = 25$. Shortcut check: $\frac{5 \times 5000}{40 \times 25} = 25$.
3. Natural log: $\operatorname{PMI}(w, c) = \ln(25) \approx 3.2189$. Base-10 log: $\log_{10}(25) \approx 1.3979$.
4. A second pair with $\text{count}(w') = 100$, $\text{count}(c') = 100$, $\text{count}(w', c') = 1$ has ratio $\frac{1 \times 5000}{100 \times 100} = 0.5$, $\operatorname{PMI} = \ln(0.5) \approx -0.6931$, and $\operatorname{PPMI} = \max(0, -0.6931) = 0$.

{{pyq:6406532266916}}

A co-occurrence or PPMI matrix $X \in \mathbb{R}^{m \times n}$ is huge and mostly zeros. **Truncated Singular Value Decomposition (SVD)** keeps the top $k$ singular values to build a rank-$k$ approximation using direct linear algebra (not iterative gradient descent):

$$X \approx \hat{X} = U_k \Sigma_k V_k^T$$

- $U_k \in \mathbb{R}^{m \times k}$ holds $k$ orthonormal left singular vectors ($U_k^T U_k = I_k$).
- $\Sigma_k \in \mathbb{R}^{k \times k}$ is diagonal with singular values $\sigma_1 \ge \sigma_2 \ge \cdots \ge \sigma_k \ge 0$.
- $V_k \in \mathbb{R}^{n \times k}$ holds $k$ orthonormal right singular vectors ($V_k^T V_k = I_k$).
- $\hat{X}$ still has shape $m \times n$. Only $\Sigma_k$ is $k \times k$.
- Reducing rank to $k$ shrinks embedding length from $n$ to $k$ and captures shared latent patterns, while leaving vocabulary size $\lvert V \rvert$ unchanged.

From $\hat{X}$, you can take $W_{\text{word}} = U_k \Sigma_k \in \mathbb{R}^{m \times k}$ for the $m$ row words and $W_{\text{context}} = V_k \in \mathbb{R}^{n \times k}$ for the $n$ context words, so $\hat{X} = W_{\text{word}} W_{\text{context}}^T$. Because $V_k^T V_k = I_k$:

$$\hat{X}\hat{X}^T = (U_k \Sigma_k V_k^T)(V_k \Sigma_k U_k^T) = U_k \Sigma_k^2 U_k^T = W_{\text{word}} W_{\text{word}}^T \in \mathbb{R}^{m \times m}$$

Always check dimensions: $\hat{X}\hat{X}^T$ is $m \times m$, so it cannot equal $W_{\text{context}} W_{\text{context}}^T \in \mathbb{R}^{n \times n}$ when $m \neq n$.

To store the factored rank-$k$ approximation without multiplying it back out, you store $k$ singular values, $k$ columns of length $m$, and $k$ columns of length $n$: $k(m + n + 1)$ numbers.

**Worked example (SVD storage).** Let $X \in \mathbb{R}^{600 \times 400}$.
- Full matrix: $600 \times 400 = 240{,}000$ numbers.
- Rank $k = 1$ ($\sigma_1 u_1 v_1^T$): $1 \times (600 + 400 + 1) = 1{,}001$ numbers ($0.42\%$ of full size).
- Rank $k = 20$: $20 \times (600 + 400 + 1) = 20{,}020$ numbers ($8.34\%$ of full size).

{{pyq:640653904152}}

## Skip-gram pairs and parameter counts

**Skip-gram** takes one center word and predicts each context word within window size $w$ on either side (excluding the center position itself). Pairs `(target, context)` are **ordered**: `(cats, chase)` and `(chase, cats)` are two distinct training pairs. Never divide by $2$.

For a sentence of $n$ **distinct** words and window $w$ on each side (assuming $n > w$):

$$\text{Total ordered pairs} = 2wn - w(w + 1)$$

When a word repeats inside the sentence, different positions can produce identical `(target, context)` pairs. Subtract duplicates to get **unique pairs**. If the same word appears at two positions within distance $w$, a self-pair `(word, word)` also appears twice and collapses to once.

**Worked example (unique pairs).**
- Sentence A: `cats chase mice and cats sleep` ($n = 6$, $w = 2$). Total pairs: $2(2)(6) - 2(3) = 24 - 6 = 18$. Check by position: $2 + 3 + 4 + 4 + 3 + 2 = 18$. `cats` appears at positions 0 and 4 (distance 4). Both see `mice` at position 2, duplicating `(cats, mice)` and `(mice, cats)`. Unique pairs: $18 - 2 = 16$.
- Sentence B: `go fast go home now` ($n = 5$, $w = 2$). Total pairs: $2(2)(5) - 2(3) = 14$. `go` appears at positions 0 and 2 (distance $2 \le w$). Duplicates: `(go, fast)`, `(fast, go)`, and `(go, go)`. Unique pairs: $14 - 3 = 11$.

{{pyq:6406532135793}}

{{widget:skipgram}}

Both Skip-gram and **CBOW (Continuous Bag-of-Words)** are shallow linear networks with **no bias terms** and **no non-linear activation in the hidden layer** (softmax sits only at the output layer). Both are **static embedding** models: after training, every unique word type owns one fixed vector, so a word with two meanings (like "bank") returns the same vector in both sentences.

Count parameters carefully by reading what the prompt asks for (let vocabulary size be $V$ and embedding dimension be $d$):
- **Embedding layer only (CBOW or Skip-gram):** $V \times d$. All context positions share one lookup matrix, so window size does not multiply this count.
- **Entire unigram model (two matrices, no bias):** $2Vd$ (one $V \times d$ input matrix and one $d \times V$ output matrix). Window size and negative sampling rate $k_{\text{neg}}$ do not change stored parameters.
- **Bigram-input, unigram-context Skip-gram:** $(B + V)d$, where $B$ is the number of unique input bigrams and $V$ is the unigram output vocabulary.
- **Total training samples with negative sampling:** each positive pair adds $k_{\text{neg}}$ fake noise samples, giving $P(1 + k_{\text{neg}})$ total samples for $P$ positive pairs. Vocabulary size does not affect this count.

**Worked example (counts).** Let $V = 2{,}000$, $B = 15{,}000$, $d = 40$, and $k_{\text{neg}} = 4$.
- Shared embedding layer only: $2{,}000 \times 40 = 80{,}000$.
- Full unigram Skip-gram or CBOW: $2 \times 2{,}000 \times 40 = 160{,}000$.
- Bigram-to-unigram Skip-gram: $(15{,}000 + 2{,}000) \times 40 = 680{,}000$.
- Total samples for Sentence B ($11$ positive pairs, $k_{\text{neg}} = 4$): $11 \times (1 + 4) = 55$.

## Forward pass for Skip-gram and CBOW

Exam questions use two matrix-shape conventions. Always check the prompt before reading a row or column.

### Prerequisite: dot products and one-hot lookup

A **dot product** multiplies matching entries and adds them: $[2, -1] \cdot [3, 4] = (2)(3) + (-1)(4) = 6 - 4 = 2$.

Multiplying a matrix by a one-hot vector selects one slice:
- If $h = W_{\text{in}} x$ with $W_{\text{in}} \in \mathbb{R}^{k \times V}$, $h$ is the **column** of $W_{\text{in}}$ matching the `1` in $x$.
- If $h = W_{\text{in}}^T x$ with $W_{\text{in}} \in \mathbb{R}^{V \times k}$, $h$ is the **row** of $W_{\text{in}}$ matching the `1` in $x$, written as a column vector.

<figure>
<svg viewBox="0 0 700 220" role="img" aria-label="Skip-gram forward pass showing matrix shapes and which weights update">
  <defs>
    <marker id="ar1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
      <path d="M0,1 L9,5 L0,9 z" fill="#909c94"/>
    </marker>
  </defs>
  <rect x="12" y="42" width="100" height="78" rx="8" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="62" y="70" text-anchor="middle" fill="#ecefe9" font-size="16" font-weight="600">One-hot x</text>
  <text x="62" y="96" text-anchor="middle" fill="#b9c3bb" font-size="15">V × 1</text>
  <line x1="112" y1="81" x2="200" y2="81" stroke="#909c94" stroke-width="2" marker-end="url(#ar1)"/>
  <text x="156" y="64" text-anchor="middle" fill="#f3d67c" font-size="15" font-weight="600">W_in</text>
  <text x="156" y="106" text-anchor="middle" fill="#b9c3bb" font-size="15">k × V</text>
  <rect x="204" y="42" width="116" height="78" rx="8" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="262" y="70" text-anchor="middle" fill="#ecefe9" font-size="16" font-weight="600">Hidden h</text>
  <text x="262" y="96" text-anchor="middle" fill="#b9c3bb" font-size="15">k × 1 (linear)</text>
  <line x1="320" y1="81" x2="406" y2="81" stroke="#909c94" stroke-width="2" marker-end="url(#ar1)"/>
  <text x="363" y="64" text-anchor="middle" fill="#a4c8ea" font-size="15" font-weight="600">W_outᵀ</text>
  <text x="363" y="106" text-anchor="middle" fill="#b9c3bb" font-size="15">V × k</text>
  <rect x="410" y="42" width="96" height="78" rx="8" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="458" y="70" text-anchor="middle" fill="#ecefe9" font-size="16" font-weight="600">Scores z</text>
  <text x="458" y="96" text-anchor="middle" fill="#b9c3bb" font-size="15">V × 1</text>
  <line x1="506" y1="81" x2="580" y2="81" stroke="#909c94" stroke-width="2" marker-end="url(#ar1)"/>
  <text x="543" y="64" text-anchor="middle" fill="#ecefe9" font-size="15">softmax</text>
  <rect x="584" y="42" width="104" height="78" rx="8" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="636" y="70" text-anchor="middle" fill="#ecefe9" font-size="16" font-weight="600">Probs ŷ</text>
  <text x="636" y="96" text-anchor="middle" fill="#b9c3bb" font-size="15">V × 1</text>
  <text x="156" y="150" text-anchor="middle" fill="#f3d67c" font-size="15">1 column updates</text>
  <text x="156" y="170" text-anchor="middle" fill="#f3d67c" font-size="15">(k weights)</text>
  <text x="363" y="150" text-anchor="middle" fill="#a4c8ea" font-size="15">all V rows update</text>
  <text x="363" y="170" text-anchor="middle" fill="#a4c8ea" font-size="15">(k × V weights)</text>
  <text x="350" y="204" text-anchor="middle" fill="#b9c3bb" font-size="15">No bias terms. Full-softmax step updates k(V + 1) weights in Skip-gram.</text>
</svg>
<figcaption>Skip-gram forward pass with column vectors. Check each exam question for whether matrices are stored as $k \times V$ or $V \times k$.</figcaption>
</figure>

Once you have $h$, compute raw scores (**logits**) $z = W_{\text{out}}^T h$ (or $W_{\text{word}} h$ if target vectors are stored as rows), then apply softmax:

$$P(w_j \mid w_{\text{in}}) = \frac{e^{z_j}}{\sum_{m=1}^{V} e^{z_m}}$$

Because $e^z$ strictly increases, you can skip softmax when finding the highest-probability word: pick the index with the largest raw score $z_j$ (including words not in the sample sentence).

In **CBOW**, several context words feed into $h$. Read whether the question defines $h$ as their **sum** ($h = \sum u_{c_i}$) or their **average** ($\frac{1}{m}\sum u_{c_i}$). When a CBOW question runs greedy generation for 3 steps, feed each predicted argmax word back as the next input and exclude the initial seed word from `word_1 word_2 word_3`.

**Worked example.** Vocabulary `V = ['dog', 'ran', 'to', 'park']` (indices 0 to 3), $k = 2$:

$$W_{\text{context}} = \begin{bmatrix} 1 & 1 & 0 & -1 \\ 0 & -1 & 1 & 1 \end{bmatrix}, \qquad W_{\text{word}} = \begin{bmatrix} 1 & 0 & 2 & -1 \\ 1 & -1 & 0 & 2 \end{bmatrix}$$

*Skip-gram* with input `ran` ($x = [0, 1, 0, 0]^T$), $h = W_{\text{context}} x$, and $z = W_{\text{word}}^T h$:
1. $h$ is column 1 of $W_{\text{context}}$: $[1, -1]^T$.
2. Scores $z_j = W_{\text{word}, :, j}^T h$:
   - `dog` (0): $(1)(1) + (1)(-1) = 0$
   - `ran` (1): $(0)(1) + (-1)(-1) = 1$
   - `to` (2): $(2)(1) + (0)(-1) = 2$
   - `park` (3): $(-1)(1) + (2)(-1) = -3$
   Sum of $z$: $0 + 1 + 2 - 3 = 0$. Highest-probability word: `to` (index `2`).
3. Softmax denominator: $e^0 + e^1 + e^2 + e^{-3} \approx 1 + 2.71828 + 7.38906 + 0.04979 = 11.15712$.
   Remember $e^0 = 1$, not $0$.
4. $P(\text{to} \mid \text{ran}) = \frac{7.38906}{11.15712} \approx 0.662$.

*CBOW (sum)* with context `['dog', 'park']`:
1. $h = u_{\text{dog}} + u_{\text{park}} = [1, 0]^T + [-1, 1]^T = [0, 1]^T$ (sum of entries in $h$ is $1.0$).
2. $z = W_{\text{word}}^T [0, 1]^T = [1, -1, 0, 2]^T$. Highest-probability word: `park` (index `3`, probability $\approx 0.6439$).

{{pyq:6406531859445}}

## Cross-entropy loss, gradient updates, and updated weights

For a one-hot target label $y$ (where $y_w = 1$ for the true word $w$ and $0$ everywhere else), multi-class **cross-entropy loss** collapses to one term:

$$L = -\sum_{i=1}^{V} y_i \ln(\hat{y}_i) = -\ln(\hat{y}_w) = -v_w u_c + \ln\!\left(\sum_{w' \in V} \exp(v_{w'} u_c)\right)$$

Here $u_c$ is the column context vector ($k \times 1$) and $v_w$ is the row target vector ($1 \times k$), so $v_w u_c$ is a valid scalar dot product. Neither the vocabulary size $V$ nor the target word's index enters the loss number once $\hat{y}_w$ is given.

Differentiating with respect to each output word vector gives:
- True target word $w$: $\frac{\partial L}{\partial v_w} = (\hat{y}_w - 1) u_c^T$, so gradient descent updates $v_w \leftarrow v_w + \eta (1 - \hat{y}_w) u_c^T$ (pulling $v_w$ toward $u_c$).
- Every other word $w' \neq w$: $\frac{\partial L}{\partial v_{w'}} = \hat{y}_{w'} u_c^T$, so gradient descent updates $v_{w'} \leftarrow v_{w'} - \eta \hat{y}_{w'} u_c^T$ (pushing $v_{w'}$ away).
- If $\hat{y}_w = 1$, all other $\hat{y}_{w'} = 0$, so **no** output word vector changes.

**Which weights update in one full-softmax step:**
- Every softmax probability lies strictly between $0$ and $1$, so all $V$ entries of $\hat{y} - y$ are nonzero. All $kV$ weights in the output matrix update (assuming $h$ has no zero entries).
- In the input matrix, only the words actually looked up receive a nonzero gradient:
  - Skip-gram (1 center word): $k + kV = k(V + 1)$ weights.
  - CBOW ($m$ distinct context words in the window): $mk + kV = k(V + m)$ weights.

**Worked example.** Let $\hat{y}_w = 0.25$, $\eta = 0.5$, context vector $u_c = [2, -1]$, true target vector $v_w = [1, 1]$, and wrong word vector $v_{w'} = [0, 2]$ with $\hat{y}_{w'} = 0.50$.
1. Loss: $L = -\ln(0.25) = \ln(4) \approx 1.3863$ ($1.39$ to 2 d.p.).
2. Gradient on $v_w$: $(0.25 - 1)[2, -1] = [-1.5, 0.75]$.
   Update: $v_w^{\text{new}} = [1, 1] - 0.5[-1.5, 0.75] = [1.75, 0.625]$.
3. Gradient on $v_{w'}$: $(0.50)[2, -1] = [1.0, -0.5]$.
   Update: $v_{w'}^{\text{new}} = [0, 2] - 0.5[1.0, -0.5] = [-0.5, 2.25]$.
4. Updated weight count for $V = 6$, $k = 3$ (out of $2 \times 6 \times 3 = 36$ total): Skip-gram updates $3 + 18 = 21$; CBOW with 2 distinct context words updates $6 + 18 = 24$.

{{pyq:6406531425484}}

{{pyq:6406532135792}}

{{pyq:6406531859447}}

{{widget:softmax}}

## Negative sampling loss and update

Full softmax sums over all $V$ words on every step. **Negative sampling** replaces that with binary logistic decisions: push real pair $(w, c)$ toward high dot product and push each sampled noise pair $(w_{\text{neg}}, c)$ toward low dot product. For one positive pair and one negative sample:

$$L = -\ln \sigma(w^T c) - \ln \sigma(-w_{\text{neg}}^T c)$$

### Prerequisite: sigmoid and its derivative

The logistic sigmoid is $\sigma(u) = \frac{1}{1 + e^{-u}}$, with $\sigma(0) = 0.5$ and $\sigma(-u) = 1 - \sigma(u)$. The derivative of $-\ln \sigma(u)$ simplifies cleanly to $\sigma(u) - 1$.

Notice that the second term $-\ln \sigma(-w_{\text{neg}}^T c)$ does not contain $w$, so its gradient with respect to $w$ is $0$. Therefore:

$$\nabla_w L = (\sigma(w^T c) - 1)\,c, \qquad w_{\text{new}} = w - \eta \nabla_w L = w + \eta(1 - \sigma(w^T c))\,c$$

**Worked example.** Let $w = [0, 1]^T$, $c = [1, 1]^T$, $w_{\text{neg}} = [1, -1]^T$, and $\eta = 0.4$.
1. Dot products: $w^T c = 1$ and $w_{\text{neg}}^T c = 1 - 1 = 0$.
2. Sigmoids: $\sigma(1) = \frac{1}{1 + e^{-1}} \approx 0.731059$, and $\sigma(-0) = 0.5$.
3. Loss: $-\ln(0.731059) - \ln(0.5) \approx 0.313262 + 0.693147 = 1.006409$.
4. Gradient on $w$: $(0.731059 - 1)[1, 1]^T \approx [-0.268941, -0.268941]^T$.
5. Updated $w$: $[0, 1]^T - 0.4[-0.268941, -0.268941]^T \approx [0.107577, 1.107577]^T$.
6. Cosine similarity check:
   - Before: $\frac{1}{\sqrt{1}\sqrt{2}} \approx 0.707107$.
   - After: $w_{\text{new}} \cdot c \approx 1.215153$, $\lVert w_{\text{new}} \rVert \approx 1.112789$, $\lVert c \rVert \approx 1.414214$, giving $\cos(w_{\text{new}}, c) \approx \frac{1.215153}{1.112789 \times 1.414214} \approx 0.772153$ (higher, as expected).

{{pyq:6406532266914}}

## Hierarchical softmax

**Hierarchical softmax** is a second speedup that avoids the full $V$-way softmax sum. Words sit at the $V$ **leaves** of a binary tree, and every **internal node** (branching node) holds one binary classifier deciding left or right.

<figure>
<svg viewBox="0 0 700 250" role="img" aria-label="Hierarchical softmax binary tree for 4 words showing 3 classifiers and path length 2">
  <line x1="350" y1="60" x2="180" y2="108" stroke="#f3d67c" stroke-width="2.5"/>
  <line x1="350" y1="60" x2="520" y2="108" stroke="#909c94" stroke-width="1.8"/>
  <line x1="180" y1="150" x2="96" y2="196" stroke="#909c94" stroke-width="1.8"/>
  <line x1="180" y1="150" x2="264" y2="196" stroke="#f3d67c" stroke-width="2.5"/>
  <line x1="520" y1="150" x2="436" y2="196" stroke="#909c94" stroke-width="1.8"/>
  <line x1="520" y1="150" x2="604" y2="196" stroke="#909c94" stroke-width="1.8"/>
  <text x="242" y="79" text-anchor="middle" fill="#f3d67c" font-size="15">left</text>
  <text x="458" y="79" text-anchor="middle" fill="#b9c3bb" font-size="15">right</text>
  <text x="114" y="172" text-anchor="middle" fill="#b9c3bb" font-size="15">left</text>
  <text x="246" y="172" text-anchor="middle" fill="#f3d67c" font-size="15">right</text>
  <text x="454" y="172" text-anchor="middle" fill="#b9c3bb" font-size="15">left</text>
  <text x="586" y="172" text-anchor="middle" fill="#b9c3bb" font-size="15">right</text>
  <rect x="275" y="18" width="150" height="42" rx="8" fill="#212925" stroke="#f3d67c" stroke-width="2"/>
  <text x="350" y="45" text-anchor="middle" fill="#ecefe9" font-size="16" font-weight="600">Classifier 1</text>
  <rect x="105" y="108" width="150" height="42" rx="8" fill="#212925" stroke="#f3d67c" stroke-width="2"/>
  <text x="180" y="135" text-anchor="middle" fill="#ecefe9" font-size="16" font-weight="600">Classifier 2</text>
  <rect x="445" y="108" width="150" height="42" rx="8" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="520" y="135" text-anchor="middle" fill="#ecefe9" font-size="16" font-weight="600">Classifier 3</text>
  <rect x="44" y="196" width="104" height="38" rx="8" fill="#212925" stroke="#a4c8ea" stroke-width="1.5"/>
  <text x="96" y="221" text-anchor="middle" fill="#a4c8ea" font-size="16">cat</text>
  <rect x="212" y="196" width="104" height="38" rx="8" fill="#212925" stroke="#f3d67c" stroke-width="2"/>
  <text x="264" y="221" text-anchor="middle" fill="#f3d67c" font-size="16" font-weight="600">dog</text>
  <rect x="384" y="196" width="104" height="38" rx="8" fill="#212925" stroke="#a4c8ea" stroke-width="1.5"/>
  <text x="436" y="221" text-anchor="middle" fill="#a4c8ea" font-size="16">bird</text>
  <rect x="552" y="196" width="104" height="38" rx="8" fill="#212925" stroke="#a4c8ea" stroke-width="1.5"/>
  <text x="604" y="221" text-anchor="middle" fill="#a4c8ea" font-size="16">fish</text>
</svg>
<figcaption>Hierarchical softmax for $V = 4$ words. The tree stores $V - 1 = 3$ binary classifiers, while scoring "dog" (highlighted path) runs only $\log_2(4) = 2$ of them.</figcaption>
</figure>

Keep the two counts distinct:
- **Total binary classifiers stored in any full binary tree:** $V - 1$ (check: $V = 2 \to 1$, $V = 4 \to 3$, $V = 8 \to 7$).
- **Classifiers evaluated to predict one word in a balanced tree:** about $\log_2 V$.

For $V = 1{,}000$, the tree stores $999$ binary classifiers total, while scoring one target word follows about $\log_2(1{,}000) \approx 10$ classifiers instead of summing over $1{,}000$ outputs.

## Do not lose marks here

- **Stop words before windows:** applying window size $1$ before removing `the` misses adjacent content words (`read` and `books` gives $0$ instead of $2$).
- **Vocabulary vs tokens:** count unique words after removing punctuation, not total word occurrences.
- **Rectangular co-occurrence matrices:** rows must equal $\lvert V \rvert$, while columns can be any context subset $n \le \lvert V \rvert$; do not reject valid $m \times n$ options with $n < m$.
- **PPMI clips, never flips sign:** $\operatorname{PPMI} = \max(0, -1.0986) = 0$, not $+1.0986$.
- **Log base:** use $\ln$ when asked for natural log (or in standard cross-entropy); $\ln(25) \approx 3.22$, whereas $\log_{10}(25) \approx 1.40$.
- **Rank-$k$ SVD shape:** $U_k \Sigma_k V_k^T$ stays $m \times n$, not $k \times k$. Rank-$k$ storage is $k(m + n + 1)$, not $mn$ and not $k(m + n)$ without $\sigma_i$.
- **Ordered Skip-gram pairs:** `(A, B)` and `(B, A)` are two pairs; do not divide by $2$, and subtract duplicates from repeated words.
- **Parameter distractors:** window size and $k_{\text{neg}}$ do not change parameter counts. Bigram-input Skip-gram has $(B + V)d$ parameters, not $2Bd$ or $2Vd$.
- **Zero-based indexing and matrix swaps:** start at row/column `0` when the vocabulary starts at `0`, and check which matrix holds context vectors versus target word vectors.
- **Softmax $e^0 = 1$:** never drop zero-scored words from the softmax denominator.
- **Cross-entropy gradient factor:** the gradient on the true target vector is $(p_t - 1)c$, not $p_t c$.
- **Full-softmax updated weights:** Skip-gram updates $k(V + 1)$ weights, not all $2kV$ and not $2k$.
- **Negative sampling minus sign:** use $\sigma(-w_{\text{neg}}^T c)$, not $\sigma(w_{\text{neg}}^T c)$; dropping the minus sign makes the loss too small by $w_{\text{neg}}^T c$.
- **Hierarchical softmax:** total classifiers stored is $V - 1$, not $\log_2 V$.

## Two-minute recap

- $\lvert V \rvert$ counts unique words; one-hot cosine similarities over $V \times V$ sum to $\lvert V \rvert$.
- Co-occurrence $X$ is $\lvert V \rvert \times n$ ($n \le \lvert V \rvert$); strip stop words before applying the window.
- $\operatorname{PMI} = \log\frac{P(w, c)}{P(w)P(c)}$, $\operatorname{PPMI} = \max(0, \operatorname{PMI})$.
- Rank-$k$ SVD keeps shape $m \times n$, stores $k(m + n + 1)$ numbers, with $W_{\text{word}} = U_k \Sigma_k$, $W_{\text{context}} = V_k$, and $\hat{X}\hat{X}^T = U_k\Sigma_k^2 U_k^T$.
- Skip-gram gives $2wn - w(w + 1)$ ordered pairs for $n$ distinct words (subtract duplicates); with $k_{\text{neg}}$ negatives, total samples are $P(1 + k_{\text{neg}})$.
- No bias, no hidden nonlinearity: embedding layer $Vd$, unigram model $2Vd$, bigram-input Skip-gram $(B + V)d$.
- Cross-entropy $-\ln\hat{y}_w$ moves $v_w$ toward $u_c$ by $\eta(1 - \hat{y}_w)u_c^T$; one step updates $k(V + 1)$ (Skip-gram) or $k(V + m)$ (CBOW) weights.
- Negative sampling loss $-\ln\sigma(w^T c) - \ln\sigma(-w_{\text{neg}}^T c)$ updates $w$ via the positive term only.
- Hierarchical softmax stores $V - 1$ classifiers and runs about $\log_2 V$ per word.

## Key terms

- **Vocabulary**: The set of unique word types in a corpus after removing punctuation and normalizing case.
- **Stop words**: High-frequency filler words removed from sentences before sliding a context window.
- **One-hot vector**: A sparse vector of length equal to vocabulary size with a single 1 at a word's index and 0 everywhere else.
- **Word embedding**: A short, dense, learned numeric vector representing a word so similar-context words sit close together.
- **Static embedding**: A learned vector that stays identical for a word type regardless of the surrounding sentence at inference time.
- **Co-occurrence matrix**: A table counting how often each context word appears inside a fixed window around each target word.
- **Pointwise Mutual Information (PMI)**: The log ratio comparing a pair's observed co-occurrence probability to the probability expected under independence.
- **Positive PMI (PPMI)**: Pointwise Mutual Information clipped below zero using $\max(0, \operatorname{PMI})$.
- **Truncated SVD**: A direct rank-$k$ matrix factorization approximating a co-occurrence matrix as $U_k \Sigma_k V_k^T$ with dense factors.
- **Skip-gram**: A Word2Vec model that takes a center word and predicts surrounding context words as ordered pairs.
- **CBOW**: Continuous Bag-of-Words, a Word2Vec model that combines surrounding context vectors to predict the missing center word.
- **Logit**: An unnormalized raw dot-product score for a vocabulary word before softmax is applied.
- **Cross-entropy loss**: For a one-hot target word, the negative natural logarithm of the model's predicted probability for that true word.
- **Negative sampling**: A training objective using sigmoid binary classification to raise positive-pair scores and lower noise-pair scores without summing over the full vocabulary.
- **Hierarchical softmax**: A binary-tree output layer storing $V - 1$ binary classifiers so each word probability uses roughly $\log_2 V$ decisions.
