An MP neuron and a perceptron add up binary or weighted inputs and compare the sum to a threshold. One neuron draws a single flat boundary, so it solves AND and OR but fails on XOR. The exam tests threshold inequalities, Boolean function counts, extreme weighted sums, and a two-layer ReLU network for XOR.

:::pre You need
- Binary inputs: each $x_i \in \{0, 1\}$.
- Dot product: multiply matching entries and add them up.
- Vectors and matrix multiplication: see [the maths page](learn-foundations.html) for vectors, matrix multiplication, exponents, logs, derivatives, softmax, and cross-entropy.
- Inequalities: separate strict ($>$) from non-strict ($\ge$).
:::

## What gets asked

Counts cover the 10 end-term papers from May 2024 to May 2026. The last row appeared only in earlier papers (2022 to 2023).

| Pattern | Papers | Total marks | Per part |
| :--- | :--- | :--- | :--- |
| MP threshold and NCC | 3 of 10 | 7 | 2 to 3 |
| Two-layer ReLU XOR | 2 of 10 | 6 | 3 |
| Function counts and max sum | 1 of 10 | 2 | 2 |
| Perceptron learning (2022 to 2023) | 0 of 10 (3 earlier) | 0 (7 earlier) | 2 to 3 |

## Linear threshold neurons and inequalities

Think of a committee vote where each member casts $0$ or $1$. The motion passes only if the total clears a fixed cutoff, the threshold $\theta$.

### Weighted sums and binary inputs

With $n$ binary inputs $x_i \in \{0, 1\}$ and no **inhibitory inputs** (inputs that force the output to $0$), the unweighted sum is $S = \sum_{i=1}^{n} x_i$. With real weights $w_i$, the **dot product** is $\mathbf{w}^T \mathbf{x} = \sum_{i=1}^{n} w_i x_i$. For $\mathbf{w} = [2, -3, 1]^T$ and $\mathbf{x} = [1, 0, 1]^T$, $\mathbf{w}^T \mathbf{x} = 2(1) - 3(0) + 1(1) = 3$.

A **McCulloch-Pitts (MP) neuron** applies a step rule to $S$. Papers use two different inequalities:

$$\text{Non-strict: } \hat{y} = \begin{cases} 1, & S \ge \theta \\ 0, & S < \theta \end{cases} \qquad \text{Strict: } \hat{y} = \begin{cases} 1, & S > \theta \\ 0, & S \le \theta \end{cases}$$

Since $S \in \{0, 1, \dots, n\}$, AND needs $S = n$ and OR needs $S \ge 1$:

| Function | Rule $S \ge \theta$ | Rule $S > \theta$ |
| :--- | :--- | :--- |
| $n$-input AND | $\theta = n$ | $\theta = n - 1$ |
| $n$-input OR | $\theta = 1$ | $\theta = 0$ |

**Worked example (3-input AND).** Here $S \in \{0,1,2,3\}$. Under strict $S > \theta$, setting $\theta = 2$ fires only on $(1,1,1)$ ($S = 3 > 2$), matching AND. Setting $\theta = 3$ never fires ($3 > 3$ is false). Under non-strict $S \ge \theta$, $\theta = 3$ gives AND while $\theta = 2$ fires on $4$ inputs.

The **Number of Correctly Classified (NCC)** points counts matches across all $2^n$ rows for a given $\theta$. Count $(0,0)$ whenever both target and prediction equal $0$.

**Worked example (2-input NCC, rule $S \ge \theta$).** Sums for $(0,0), (0,1), (1,0), (1,1)$ are $0, 1, 1, 2$:

| $\theta$ | Output $\hat{y}$ | AND $(0,0,0,1)$ | OR $(0,1,1,1)$ | NAND $(1,1,1,0)$ |
| :--- | :--- | :--- | :--- | :--- |
| $0$ | $(1,1,1,1)$ | $1$ | $3$ | $3$ |
| $1$ | $(0,1,1,1)$ | $2$ | $4$ | $2$ |
| $2$ | $(0,0,0,1)$ | $4$ | $2$ | $0$ |
| $3$ | $(0,0,0,0)$ | $3$ | $1$ | $1$ |

Always check that $\text{NCC}(0) + \text{NCC}(n+1) = 2^n$. At $\theta = 0$ the neuron counts true $1$s; at $\theta = n+1$ it counts true $0$s.

{{pyq:6406531859435}}

## Boolean function counts and extreme sums

A **Boolean function** on $n$ binary inputs has a truth table with $2^n$ rows. Each row outputs $0$ or $1$ independently, giving:

$$\text{Total Boolean functions} = 2^{2^n}.$$

For $n = 2$, there are $4$ rows and $2^4 = 16$ functions. For $n = 3$, $8$ rows and $2^8 = 256$. For $n = 4$, $16$ rows and $2^{16} = 65536$. For $n = 7$, $128$ rows and $2^{128}$ functions.

A function is **linearly separable** if one **hyperplane** $\mathbf{w}^T \mathbf{x} + b = 0$ separates all $1$-outputs from all $0$-outputs. One MP neuron represents only linearly separable functions:
- $y = \min(x_1, \dots, x_n)$ equals $n$-input AND, which is linearly separable (for $n = 3$, $\sum x_i = 2.5$ separates it).
- $y = \max(x_1, \dots, x_n)$ equals $n$-input OR, also linearly separable ($\sum x_i = 0.5$).
- Parity on a 3D unit cube (even count of $1$s gives $1$) puts XNOR on the face $x_3 = 0$, so no single plane separates it.

For signed weights $s(\mathbf{x}) = \sum w_i x_i$ on $\{0, 1\}^n$, find extremes directly:
- To maximize $s(\mathbf{x})$, set $x_i = 1$ only where $w_i > 0$.
- To minimize $s(\mathbf{x})$, set $x_i = 1$ only where $w_i < 0$.

**Worked example.** Let $s(\mathbf{x}) = 2x_1 - 3x_2 + x_3$, with $\hat{y} = 0$ when $s(\mathbf{x}) \le \theta$. Positive weights are $2$ and $1$, so maximize at $\mathbf{x} = (1, 0, 1)$: $s(1,0,1) = 2 - 0 + 1 = 3$. (Setting $x_2 = 1$ lowers it; the minimum is $s(0,1,0) = -3$.) For always outputting $0$ under $s \le \theta$, the minimum threshold is $\theta = 3$. Under strict $s < \theta$, you would need $\theta > 3$.

{{pyq:640653904138}}

## Solving XOR with a two-layer ReLU network

**XOR** outputs $0$ on $(0,0)$ and $(1,1)$, and $1$ on $(1,0)$ and $(0,1)$.

<figure><svg viewBox="0 0 700 280" role="img" aria-label="Unit squares comparing OR, which a single line separates, with XOR, which no single line can separate.">
  <rect x="16" y="14" width="322" height="252" rx="10" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="177" y="38" text-anchor="middle" fill="#ecefe9" font-size="16" font-weight="600">OR (linearly separable)</text>
  <line x1="92" y1="204" x2="274" y2="204" stroke="#909c94" stroke-width="1.5"/>
  <line x1="118" y1="226" x2="118" y2="69" stroke="#909c94" stroke-width="1.5"/>
  <rect x="118" y="92" width="126" height="112" fill="none" stroke="#46534c" stroke-width="1.5" stroke-dasharray="4 4"/>
  <text x="282" y="209" fill="#b9c3bb" font-size="15">x1</text>
  <text x="118" y="62" text-anchor="middle" fill="#b9c3bb" font-size="15">x2</text>
  <line x1="91" y1="124" x2="199" y2="220" stroke="#f3d67c" stroke-width="2.5"/>
  <text x="150" y="142" fill="#f3d67c" font-size="15" font-weight="600">x1 + x2 = 0.5</text>
  <circle cx="118" cy="204" r="15" fill="#212925" stroke="#a4c8ea" stroke-width="2.5"/>
  <text x="118" y="209" text-anchor="middle" fill="#a4c8ea" font-size="15" font-weight="700">0</text>
  <circle cx="244" cy="204" r="15" fill="#f3d67c"/>
  <text x="244" y="209" text-anchor="middle" fill="#181f1b" font-size="15" font-weight="700">1</text>
  <circle cx="118" cy="92" r="15" fill="#f3d67c"/>
  <text x="118" y="97" text-anchor="middle" fill="#181f1b" font-size="15" font-weight="700">1</text>
  <circle cx="244" cy="92" r="15" fill="#f3d67c"/>
  <text x="244" y="97" text-anchor="middle" fill="#181f1b" font-size="15" font-weight="700">1</text>
  <text x="118" y="242" text-anchor="middle" fill="#b9c3bb" font-size="15">(0,0)</text>
  <text x="244" y="242" text-anchor="middle" fill="#b9c3bb" font-size="15">(1,0)</text>
  <text x="72" y="97" text-anchor="middle" fill="#b9c3bb" font-size="15">(0,1)</text>
  <text x="290" y="97" text-anchor="middle" fill="#b9c3bb" font-size="15">(1,1)</text>
  <rect x="362" y="14" width="322" height="252" rx="10" fill="#212925" stroke="#46534c" stroke-width="1.5"/>
  <text x="523" y="38" text-anchor="middle" fill="#ecefe9" font-size="16" font-weight="600">XOR (no single line works)</text>
  <line x1="438" y1="204" x2="620" y2="204" stroke="#909c94" stroke-width="1.5"/>
  <line x1="464" y1="226" x2="464" y2="69" stroke="#909c94" stroke-width="1.5"/>
  <rect x="464" y="92" width="126" height="112" fill="none" stroke="#46534c" stroke-width="1.5" stroke-dasharray="4 4"/>
  <text x="628" y="209" fill="#b9c3bb" font-size="15">x1</text>
  <text x="464" y="62" text-anchor="middle" fill="#b9c3bb" font-size="15">x2</text>
  <line x1="464" y1="204" x2="590" y2="92" stroke="#a4c8ea" stroke-width="2" stroke-dasharray="6 5" opacity="0.65"/>
  <line x1="464" y1="92" x2="590" y2="204" stroke="#f3d67c" stroke-width="2" stroke-dasharray="6 5" opacity="0.65"/>
  <circle cx="464" cy="204" r="15" fill="#212925" stroke="#a4c8ea" stroke-width="2.5"/>
  <text x="464" y="209" text-anchor="middle" fill="#a4c8ea" font-size="15" font-weight="700">0</text>
  <circle cx="590" cy="204" r="15" fill="#f3d67c"/>
  <text x="590" y="209" text-anchor="middle" fill="#181f1b" font-size="15" font-weight="700">1</text>
  <circle cx="464" cy="92" r="15" fill="#f3d67c"/>
  <text x="464" y="97" text-anchor="middle" fill="#181f1b" font-size="15" font-weight="700">1</text>
  <circle cx="590" cy="92" r="15" fill="#212925" stroke="#a4c8ea" stroke-width="2.5"/>
  <text x="590" y="97" text-anchor="middle" fill="#a4c8ea" font-size="15" font-weight="700">0</text>
  <text x="464" y="242" text-anchor="middle" fill="#b9c3bb" font-size="15">(0,0)</text>
  <text x="590" y="242" text-anchor="middle" fill="#b9c3bb" font-size="15">(1,0)</text>
  <text x="418" y="97" text-anchor="middle" fill="#b9c3bb" font-size="15">(0,1)</text>
  <text x="636" y="97" text-anchor="middle" fill="#b9c3bb" font-size="15">(1,1)</text>
</svg><figcaption>OR separates class 0 with one line; XOR places equal labels on opposite diagonals.</figcaption></figure>

Suppose a single line satisfies $w_1 x_1 + w_2 x_2 \ge \theta$ for class $1$ and $< \theta$ for class $0$. Point $(0,0)$ forces $0 < \theta$. Points $(1,0)$ and $(0,1)$ give $w_1 \ge \theta$ and $w_2 \ge \theta$, so $w_1 + w_2 \ge 2\theta > \theta$, contradicting $(1,1)$ ($w_1 + w_2 < \theta$).

One hidden layer with **ReLU** activation ($\operatorname{ReLU}(z) = \max(0, z)$ elementwise) solves XOR with zero bias.

### Multiplying a $2 \times 2$ matrix by a vector

Compute each row's dot product with $\mathbf{x} = [x_1, x_2]^T$: $\begin{bmatrix} a & b \\ c & d \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \end{bmatrix} = \begin{bmatrix} a x_1 + b x_2 \\ c x_1 + d x_2 \end{bmatrix}$. Apply ReLU to each entry to get $\mathbf{h} = [h_1, h_2]^T$, then compute $\hat{y} = W^{(2)} \mathbf{h}$.

<figure><svg viewBox="0 0 700 220" role="img" aria-label="Two-layer bias-free ReLU network solving XOR with two hidden units and one linear output unit.">
  <text x="72" y="28" text-anchor="middle" fill="#b9c3bb" font-size="15">Input</text>
  <text x="158" y="28" text-anchor="middle" fill="#b9c3bb" font-size="15">W(1)</text>
  <text x="320" y="28" text-anchor="middle" fill="#b9c3bb" font-size="15">Hidden (ReLU)</text>
  <text x="468" y="28" text-anchor="middle" fill="#b9c3bb" font-size="15">W(2)</text>
  <text x="596" y="28" text-anchor="middle" fill="#b9c3bb" font-size="15">Output</text>
  <line x1="96" y1="78" x2="210" y2="78" stroke="#f3d67c" stroke-width="2"/>
  <line x1="96" y1="78" x2="210" y2="158" stroke="#909c94" stroke-width="1.8" stroke-dasharray="5 4"/>
  <line x1="96" y1="158" x2="210" y2="78" stroke="#909c94" stroke-width="1.8" stroke-dasharray="5 4"/>
  <line x1="96" y1="158" x2="210" y2="158" stroke="#f3d67c" stroke-width="2"/>
  <text x="154" y="68" text-anchor="middle" fill="#f3d67c" font-size="15" font-weight="600">+2</text>
  <text x="154" y="180" text-anchor="middle" fill="#f3d67c" font-size="15" font-weight="600">+2</text>
  <text x="122" y="124" text-anchor="middle" fill="#b9c3bb" font-size="15">-2</text>
  <text x="186" y="124" text-anchor="middle" fill="#b9c3bb" font-size="15">-2</text>
  <line x1="430" y1="78" x2="510" y2="112" stroke="#a4c8ea" stroke-width="2"/>
  <line x1="430" y1="158" x2="510" y2="124" stroke="#a4c8ea" stroke-width="2"/>
  <text x="476" y="84" text-anchor="middle" fill="#a4c8ea" font-size="15" font-weight="600">beta</text>
  <text x="476" y="162" text-anchor="middle" fill="#a4c8ea" font-size="15" font-weight="600">beta</text>
  <circle cx="72" cy="78" r="24" fill="#212925" stroke="#46534c" stroke-width="2"/>
  <text x="72" y="84" text-anchor="middle" fill="#ecefe9" font-size="16" font-weight="600">x1</text>
  <circle cx="72" cy="158" r="24" fill="#212925" stroke="#46534c" stroke-width="2"/>
  <text x="72" y="164" text-anchor="middle" fill="#ecefe9" font-size="16" font-weight="600">x2</text>
  <rect x="210" y="46" width="220" height="64" rx="10" fill="#212925" stroke="#46534c" stroke-width="2"/>
  <text x="320" y="73" text-anchor="middle" fill="#ecefe9" font-size="15" font-weight="600">h1 = ReLU(2x1 - 2x2)</text>
  <text x="320" y="96" text-anchor="middle" fill="#b9c3bb" font-size="15">equals 2 only at (1,0)</text>
  <rect x="210" y="126" width="220" height="64" rx="10" fill="#212925" stroke="#46534c" stroke-width="2"/>
  <text x="320" y="153" text-anchor="middle" fill="#ecefe9" font-size="15" font-weight="600">h2 = ReLU(2x2 - 2x1)</text>
  <text x="320" y="176" text-anchor="middle" fill="#b9c3bb" font-size="15">equals 2 only at (0,1)</text>
  <rect x="510" y="82" width="174" height="72" rx="10" fill="#212925" stroke="#f3d67c" stroke-width="2"/>
  <text x="597" y="112" text-anchor="middle" fill="#ecefe9" font-size="15" font-weight="600">y = beta(h1 + h2)</text>
  <text x="597" y="137" text-anchor="middle" fill="#f3d67c" font-size="15">class 1 if &gt;= 1.0</text>
</svg><figcaption>Two-layer bias-free ReLU network for our worked example.</figcaption></figure>

**Worked example.** Let $W^{(1)} = \begin{bmatrix} 2 & -2 \\ -2 & 2 \end{bmatrix}$ and $W^{(2)} = [\beta, \beta]$, classifying as $1$ when $\hat{y} \ge 1.0$:

| Input | $W^{(1)} \mathbf{x}$ | $\mathbf{h}$ | $\hat{y}$ | Class |
| :--- | :--- | :--- | :--- | :--- |
| $(0,0)$ | $[0, 0]^T$ | $[0, 0]^T$ | $0$ | $0$ |
| $(1,1)$ | $[0, 0]^T$ | $[0, 0]^T$ | $0$ | $0$ |
| $(1,0)$ | $[2, -2]^T$ | $[2, 0]^T$ | $2\beta$ | $1$ |
| $(0,1)$ | $[-2, 2]^T$ | $[0, 2]^T$ | $2\beta$ | $1$ |

Class $0$ gives $0 < 1.0$ for any $\beta$. Class $1$ requires $2\beta \ge 1.0$, so $\beta \ge 0.5$. Check: $\beta = 0.4$ gives $0.8$ (fails), $\beta = 0.5$ gives $1.0$ (passes), $\beta = 0.8$ gives $1.6$ (passes).

{{pyq:6406532124751}}

## Perceptron learning rule (older papers)

Older papers (2022 to 2023) tested the bias-free **perceptron learning algorithm** starting at $\mathbf{w}_0 = \mathbf{0}$, with $\hat{y} = 1$ if $\mathbf{w}^T \mathbf{x} \ge 0$ and $0$ otherwise. On a wrong positive point ($y=1$), set $\mathbf{w} \leftarrow \mathbf{w} + \mathbf{x}$. On a wrong negative point ($y=0$), set $\mathbf{w} \leftarrow \mathbf{w} - \mathbf{x}$.

**Worked example.** Given $\mathbf{x}_1 = [2, 1]^T$ (class $1$) and $\mathbf{x}_2 = [-1, -2]^T$ (class $0$):
1. Check $\mathbf{x}_1$: $\mathbf{w}_0^T \mathbf{x}_1 = 0 \ge 0$, predicting $1$. Correct, no update.
2. Check $\mathbf{x}_2$: $\mathbf{w}_0^T \mathbf{x}_2 = 0 \ge 0$, predicting $1$. Wrong, so $\mathbf{w}_1 = [0,0]^T - [-1,-2]^T = [1, 2]^T$.
3. Verify: $\mathbf{w}_1^T \mathbf{x}_1 = 4 \ge 0$ (class $1$) and $\mathbf{w}_1^T \mathbf{x}_2 = -5 < 0$ (class $0$). Done in $1$ update.

Any two points $\mathbf{p}_1, \mathbf{p}_2$ on the **decision boundary** $\mathbf{w}^T \mathbf{x} + b = 0$ satisfy $\mathbf{w}^T (\mathbf{p}_2 - \mathbf{p}_1) = 0$. For $\mathbf{w}_1 = [1,2]^T$, points $(0,0)$ and $(-2,1)$ give $1(-2)+2(1) = 0$. So $\mathbf{w}$ stays at $90^\circ$ to its updated boundary after every iteration.

{{pyq:640653699285}}

## Do not lose marks here

- **Strict $>$ vs $\ge$.** For $n$-input AND, use $\theta = n$ with $\ge$ but $\theta = n - 1$ with $>$ (not $n$). For $n$-input OR, use $\theta = 1$ with $\ge$ but $\theta = 0$ with $>$ (not $1$).
- **Zero outputs in NCC.** Matching $(0,0) \to 0$ counts as correct. For 2-input OR at $\theta = 2$, NCC is $2$, not $1$.
- **Rows vs functions.** For $n = 7$, there are $2^7 = 128$ input rows, not functions. There are $2^{2^7} = 2^{128}$ functions.
- **Negative weights when maximizing.** To maximize $2x_1 - 3x_2 + x_3$, set $x_2 = 0$ to get $3$, not $x_2 = 1$ (which gives $0$).
- **Bias in ReLU XOR.** Zero bias still solves XOR because ReLU zeroes negative differences.
- **Boundary equality.** Under $\hat{y} \ge 0.5$ for class $1$, the exact value $0.5$ passes, giving $\ge$ rather than $>$.
- **Step 1 at zero weights.** Under $\mathbf{w}^T \mathbf{x} \ge 0 \implies 1$, $\mathbf{w}_0 = \mathbf{0}$ classifies a positive point correctly with no update.

## Two-minute recap

- MP neurons sum binary inputs with no inhibitory inputs and test $S \ge \theta$ or $S > \theta$.
- AND uses $\theta = n$ ($\ge$) or $n - 1$ ($>$); OR uses $\theta = 1$ ($\ge$) or $0$ ($>$).
- NCC plots must satisfy $\text{NCC}(0) + \text{NCC}(n + 1) = 2^n$; count matching $0$ rows.
- There are $2^n$ binary inputs and $2^{2^n}$ Boolean functions; $\min$ (AND) and $\max$ (OR) are linearly separable, while parity (XOR, XNOR) is not.
- Maximize a weighted sum by setting only positive-weight inputs to $1$; minimize using only negative-weight inputs.
- A bias-free two-layer ReLU network computes $\max(0, x_1 - x_2) + \max(0, x_2 - x_1) = \lvert x_1 - x_2 \rvert$, separating XOR.
- From $\mathbf{w}_0 = \mathbf{0}$, the perceptron updates by adding wrong positives and subtracting wrong negatives, and $\mathbf{w}$ stays $90^\circ$ to its own boundary.

## Key terms

- **Boolean function**: A map from $n$ binary inputs in $\{0, 1\}$ to one output in $\{0, 1\}$.
- **McCulloch-Pitts (MP) neuron**: A threshold unit that sums binary inputs and outputs $1$ when the sum clears $\theta$.
- **Threshold ($\theta$)**: The cutoff dividing output $0$ from output $1$ in a step neuron.
- **Inhibitory input**: An input that forces an MP neuron to output $0$ regardless of other inputs.
- **Number of Correctly Classified (NCC)**: How many of the $2^n$ input rows a neuron matches for a target gate.
- **Linearly separable**: A dataset or Boolean function split cleanly by a single hyperplane.
- **Hyperplane**: The flat boundary $\mathbf{w}^T \mathbf{x} + b = 0$ separating input space into two sides.
- **XOR function**: The 2-input gate returning $1$ when inputs differ and $0$ when they match.
- **ReLU**: The activation $\operatorname{ReLU}(z) = \max(0, z)$ that sets negative values to zero.
- **Perceptron learning algorithm**: An update rule that adds wrong positive points and subtracts wrong negative points from $\mathbf{w}$.
