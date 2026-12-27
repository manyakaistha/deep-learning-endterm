Regularisation changes training so a model stops memorising noise and predicts well on unseen data. The end term tests overfitting diagnosis, valid fixes, $L_2$ weight updates, dropout conventions, and small bias, variance, and ensemble calculations.

:::pre You need
- Vectors, derivatives, expected value, and cross-entropy from [the maths page](learn-foundations.html).
- Weight matrices, biases, and gradient descent from [backpropagation](learn-backprop.html) and [optimisers](learn-optimizers.html).
- Binomial counting for coin flips, taught inside the ensemble section below.
:::

## What gets asked

Counts cover the 10 end-term papers from May 2024 to May 2026.

| Pattern | Papers | Marks | Per part |
| :--- | :--- | :--- | :--- |
| Picking fixes for overfitting | 3 of 10 | 5 | 1 to 2 |
| $L_2$ penalty and update | 1 of 10 | 3 | 3 |
| Generalisation | 1 of 10 | 2 | 2 |
| Dropout | 1 of 10 | 2 | 2 |
| Optimisation versus regularisation | 1 of 10 | 2 | 2 |
| Early stopping | 1 of 10 | 1 | 1 |

Two more patterns did not appear in those 10 papers. Ensembles came up in 2 older end terms (12 marks), and bias and variance calculations came up only in quizzes. Both are covered briefly at the end.

## Training error, test error, and generalisation

Training error scores examples the model already saw. Test (or validation) error scores unseen examples. Generalisation means keeping test error low.

$$\text{gap} = \text{test error} - \text{training error}$$

- **High bias (underfitting):** too simple to fit the pattern, so both errors stay high. Example: training $32\%$, test $34\%$ (gap $2\%$).
- **High variance (overfitting):** memorises training noise, so training error is low and test error is high. Example: training $4\%$, test $29\%$ (gap $25\%$).

For regression with random target noise $\varepsilon$ of variance $\sigma^2$, expected squared **test** error splits into three parts:

$$\mathbb{E}\!\left[(y - \hat{f}(x))^2\right] = \text{Bias}^2(\hat{f}(x)) + \text{Var}(\hat{f}(x)) + \sigma^2$$

Here $y$ is the noisy target, $\hat{f}(x)$ is the prediction, and $\sigma^2$ is irreducible noise. The lower bound $\sigma^2$ holds on unseen test data, never on training data. A flexible model can fit every noisy training point and hit training error $0$.

Two theory facts also recur. First, if the true distribution is known and $\sigma^2 = 0$, both bias and variance can be $0$. Second, adding more training samples lowers variance for a fixed model family while bias stays roughly fixed.

{{pyq:6406531425036}}

## Optimisation versus regularisation

Optimisation lowers training loss by adjusting weights; gradient descent and Adam are optimisers. Regularisation adds a penalty, constraint, or noise during training to lower test error, often by raising training error slightly.

:::key Contrast
Optimisation targets training error. Regularisation targets test error.
:::

If an unregularised model already has $0$ training error, adding regularisation cannot reduce training error below $0$. It can leave training error at $0$ or raise it while lowering test error.

{{pyq:6406531425470}}

## Choosing a fix for overfitting

Low training error with high test error means high variance. Pick options that limit complexity, add training variety, or halt memorisation.

Valid fixes:

- **$L_2$ regularisation:** adds $\frac{\lambda}{2}\sum w^2$ to shrink large weights.
- **Dropout:** randomly turns off hidden units during training.
- **Early stopping:** stops at the lowest validation loss.
- **Data augmentation:** creates modified training copies (flips, crops, rotations).
- **Input noise (or target noise):** adds small noise to training inputs so predictions stay smooth.

Common distractors that do **not** act as standalone regularisers:

- **Adam:** speeds up optimisation and does not prevent overfitting.
- **ReLU:** improves gradient flow, not generalisation.
- **Maxout:** a piecewise-linear activation function paired with dropout, not a standalone regulariser.
- **Increasing depth:** adds capacity and worsens overfitting.
- **Noise on predictions $\hat{y}$:** corrupts outputs without constraining weights.
- **Dropping whole hidden layers:** standard dropout removes units, not entire layers.

With training error $4\%$ and test error $29\%$ (gap $25\%$), $L_2$ regularisation or input noise fixes the gap; Adam does not.

{{pyq:6406532135779}}

## $L_2$ regularisation and the weight update

$L_2$ regularisation (weight decay) adds a squared-weight penalty to the data loss $L(w)$:

$$J(w) = L(w) + \frac{\lambda}{2} w^2$$

Here $w$ is a weight and $\lambda > 0$ sets penalty strength. For a network, replace $w^2$ with $\lVert w \rVert^2 = \sum w_{ij}^2$ over weights only, excluding biases.

The factor $\frac{1}{2}$ cancels the $2$ when differentiating $w^2$:

$$\frac{\partial J(w)}{\partial w} = \frac{\partial L(w)}{\partial w} + \lambda w$$

With learning rate $\eta > 0$, one gradient descent step is:

$$w_{t+1} = w_t - \eta \left(\frac{\partial L(w_t)}{\partial w} + \lambda w_t\right) = (1 - \eta\lambda)w_t - \eta \frac{\partial L(w_t)}{\partial w}$$

The factor $(1 - \eta\lambda)$ shrinks $w_t$ toward $0$ on every step, keeping less useful weights close to zero (not exact zero, which comes from $L_1$).

### Worked update

Take $w_t = 5$, $\frac{\partial L(w_t)}{\partial w} = 2$, $\lambda = 0.2$, and $\eta = 0.1$.

1. Penalty gradient: $0.2 \times 5 = 1.0$.
2. Total gradient: $2 + 1.0 = 3.0$.
3. Updated weight: $w_{t+1} = 5 - 0.1 \times 3.0 = 4.7$.

Without $L_2$, the step yields $5 - 0.1 \times 2 = 4.8$.

### Worked matrix penalty

For $W = \begin{bmatrix} 2 & -1 \\ 0 & 3 \end{bmatrix}$, $b = \begin{bmatrix} 4 \\ -2 \end{bmatrix}$, and $\lambda = 0.1$, sum only entries of $W$:

$$\frac{\lambda}{2}\lVert W \rVert^2 = \frac{0.1}{2}(4 + 1 + 0 + 9) = 0.05 \times 14 = 0.7$$

Pick $\lambda$ by lowest **validation** loss, never training loss.

{{pyq:640653564739}}

## Early stopping

During training, both losses drop at first. Later, training loss keeps falling while validation loss bottoms out and climbs. Early stopping saves weights at the lowest validation loss and stops once validation stops improving.

<figure><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 290" role="img" aria-label="Training loss and validation loss across epochs showing underfitting on the left, the early stopping point at minimum validation loss in the middle, and overfitting with a growing gap on the right."><rect x="0" y="0" width="700" height="290" rx="8" fill="#181f1b"/><line x1="70" y1="230" x2="670" y2="230" stroke="#909c94" stroke-width="2"/><line x1="70" y1="36" x2="70" y2="230" stroke="#909c94" stroke-width="2"/><line x1="360" y1="54" x2="360" y2="230" stroke="#f3d67c" stroke-width="2" stroke-dasharray="6,5"/><text x="26" y="135" fill="#ecefe9" font-family="sans-serif" font-size="16" transform="rotate(-90 26 135)" text-anchor="middle">Loss</text><text x="370" y="268" fill="#ecefe9" font-family="sans-serif" font-size="16" text-anchor="middle">Training epochs</text><path d="M 85 88 C 160 144, 250 184, 360 198 C 440 207, 520 212, 588 214" fill="none" stroke="#a4c8ea" stroke-width="3.5" stroke-linecap="round"/><path d="M 85 72 C 160 124, 250 156, 360 156 C 440 156, 515 128, 588 84" fill="none" stroke="#f3d67c" stroke-width="3.5" stroke-linecap="round"/><circle cx="360" cy="156" r="6" fill="#f3d67c" stroke="#181f1b" stroke-width="2"/><line x1="560" y1="100" x2="560" y2="213" stroke="#b9c3bb" stroke-width="2" stroke-dasharray="4,4"/><line x1="554" y1="100" x2="566" y2="100" stroke="#b9c3bb" stroke-width="2"/><line x1="554" y1="213" x2="566" y2="213" stroke="#b9c3bb" stroke-width="2"/><rect x="448" y="156" width="102" height="28" rx="4" fill="#212925" stroke="#46534c" stroke-width="1"/><text x="499" y="175" fill="#ecefe9" font-family="sans-serif" font-size="15" text-anchor="middle">Gap grows</text><rect x="302" y="20" width="116" height="30" rx="4" fill="#212925" stroke="#f3d67c" stroke-width="1.5"/><text x="360" y="40" fill="#f3d67c" font-family="sans-serif" font-size="15" text-anchor="middle">Stop here</text><text x="190" y="42" fill="#b9c3bb" font-family="sans-serif" font-size="15" text-anchor="middle">High bias (underfit)</text><text x="535" y="42" fill="#b9c3bb" font-family="sans-serif" font-size="15" text-anchor="middle">High variance (overfit)</text><text x="598" y="89" fill="#f3d67c" font-family="sans-serif" font-size="15" text-anchor="start">Validation</text><text x="598" y="219" fill="#a4c8ea" font-family="sans-serif" font-size="15" text-anchor="start">Training</text></svg><figcaption>Early stopping saves weights at the lowest validation loss, between high bias (left) and high variance (right).</figcaption></figure>

Never read variance from validation loss alone. Early epochs show high validation loss with a small gap (high bias, low variance). Late epochs can show equally high validation loss with a huge gap (low bias, high variance).

{{pyq:640653904143}}

## Dropout and the two meanings of $p$

On each training step, dropout independently keeps or zeroes each hidden neuron using a random coin flip. That breaks fragile co-adaptations.

- Dropout zeroes **activations**, not weights (so it does not create sparse weights).
- Each hidden layer can use its own probability $p_l$.
- A fresh mask is drawn every step: a neuron dropped at step $t$ skips its update at step $t$, not step $t + 1$.

For $n$ units kept with probability $p_{\text{keep}}$ (and dropped with $p_{\text{drop}} = 1 - p_{\text{keep}}$):

- Expected active units: $n \, p_{\text{keep}}$; expected dropped units: $n \, p_{\text{drop}}$. The exact count fluctuates per step.
- Possible thinned sub-networks: $2^n$.
- Standard (non-inverted) inference: all units stay active, so outgoing weights are multiplied by $p_{\text{keep}}$ to match the expected training output $p_{\text{keep}} h$.

Example: $n = 8$ units and $p_{\text{keep}} = 0.6$ ($p_{\text{drop}} = 0.4$) give expected active $8 \times 0.6 = 4.8$, expected dropped $8 \times 0.4 = 3.2$, and $2^8 = 256$ sub-networks. For output $h = 5.0$, expected training value is $0.6 \times 5.0 = 3.0$, so inference multiplies outgoing weights by $0.6$.

:::trap Two meanings of $p$ in dropout
The course and May 2026 Quiz 2 often use $p$ as **keep (retention) probability**. Other papers and phrases like "dropout rate $0.2$" use $p$ as **drop probability**.
:::

Tell which one is meant with three checks:

1. **Read the adjective.** "Retention probability" or "keep probability" means $p = p_{\text{keep}}$. "Dropout rate" or "dropped with probability $p$" means $p = p_{\text{drop}}$, so $p_{\text{keep}} = 1 - p$.
2. **Pair the options.** Check whether the dropped fraction and inference multiplier use $p$ and $1 - p$ consistently. A few older papers wrote "dropout probability $p = 0.75$" while their key still treated $p$ as keep probability.
3. **Check size last.** A value like $0.2$ is usually a drop rate; $0.7$ or $0.8$ is often a keep probability. Never rely on size alone.

{{pyq:640653904144}}

## Bias, variance, and ensembles

### Bias and variance from repeated fits

Given $M$ predictions $\hat{f}_1, \dots, \hat{f}_M$ at one input $x$ with true target $y$, compute the mean $\bar{f} = \frac{1}{M}\sum_{m=1}^{M}\hat{f}_m$. Then:

$$\text{Bias}[\hat{f}(x)] = \bar{f} - y, \qquad \text{Var}[\hat{f}(x)] = \frac{1}{M}\sum_{m=1}^{M}(\hat{f}_m - \bar{f})^2$$

Example: $y = 5$ and $\hat{f} = [4.2, 4.8, 4.5]$. Mean is $\frac{13.5}{3} = 4.5$. Bias is $4.5 - 5 = -0.5$ ($\text{Bias}^2 = 0.25$). Variance is $\frac{0.09 + 0.09 + 0}{3} = 0.06$. With noise $\sigma^2 = 0.10$, expected MSE is $0.25 + 0.06 + 0.10 = 0.41$.

{{pyq:6406532040019}}

### Binomial counting and ensemble voting

For $n$ independent models, each wrong with probability $q$, the chance that exactly $k$ err is:

$$P(K = k) = \binom{n}{k} q^k (1 - q)^{n - k}, \qquad \binom{n}{k} = \frac{n!}{k!(n - k)!}$$

Under majority voting with $3$ models and $q = 0.2$, the ensemble errs when $2$ or $3$ err: $3(0.2)^2(0.8) + (0.2)^3 = 0.096 + 0.008 = 0.104$. At $q = 0.5$, any odd number of independent models still has error $0.5$.

For a bagging ensemble of $k$ models with error variance $V$ and pairwise error covariance $C$ ($-V \le C \le V$):

$$\text{mse}_{\text{ensemble}} = \frac{1}{k}V + \frac{k - 1}{k}C$$

With $k = 4, V = 8, C = 2$: $\frac{8}{4} + \frac{3}{4}(2) = 3.5$. For $k = 2$, $C = -V$ gives $0$. As $k \to \infty$ with fixed $C_0 > 0$, error converges to $C_0$, not $0$.

{{pyq:640653820790}}

## Do not lose marks here

- **Zero training error guarantees low test error:** false. It often means overfitting.
- **Training error is bounded below by $\sigma^2$:** false. Only expected **test** error is.
- **Regularisation lowers training error:** false. It targets test error and may raise training error.
- **Adam, ReLU, Maxout, or deeper layers regularise:** false. They change optimisation or capacity.
- **Gradient of $\frac{\lambda}{2} w^2$ is $2\lambda w$:** false. It is $\lambda w$.
- **Including biases in $L_2$ norm:** false. Sum weights only.
- **Picking $\lambda$ by training loss:** false. Use validation loss.
- **Dropout rate $0.2$ drops exactly $20\%$ each step:** false. The count fluctuates randomly.
- **Swapping $p_{\text{keep}}$ and $p_{\text{drop}}$:** verify the wording before scaling weights by $p_{\text{keep}}$.
- **Calling dropout weight sparsity:** false. Dropout zeroes activations temporarily.
- **Dividing variance by $M - 1$ or using $y$:** false. Variance uses $\bar{f}$ and divides by $M$.
- **Bagging MSE always goes to $0$ as $k \to \infty$:** false. It converges to $C_0$.

## Two-minute recap

- Low training error with high test error is overfitting (high variance); both high is underfitting (high bias).
- Optimisation lowers training loss; regularisation lowers test error.
- Valid fixes: $L_2$ decay, dropout, early stopping, data augmentation, input noise.
- $L_2$ step: $w_{t+1} = w_t - \eta(\frac{\partial L}{\partial w} + \lambda w_t)$, excluding biases.
- Early stopping keeps the checkpoint at minimum validation loss.
- Dropout has $2^n$ sub-networks, scales weights by $p_{\text{keep}}$ at inference, and uses $p$ for either keep or drop depending on wording.
- Bias uses $\bar{f} - y$; variance uses $\bar{f}$ divided by $M$; bagging MSE approaches $C_0$ as $k \to \infty$.

## Key terms

- **Generalisation**: Predicting accurately on unseen data from the same distribution.
- **Generalisation gap**: Test (or validation) error minus training error.
- **Overfitting**: Low training error paired with high test error from memorising noise.
- **Underfitting**: High training and test error from a model that is too simple.
- **Bias**: Mean prediction across training sets minus the true target.
- **Variance**: Average squared spread of predictions around their own mean.
- **Irreducible noise**: Random target variance $\sigma^2$ bounding expected test error from below.
- **Regularisation**: Any penalty, constraint, or training noise that lowers test error.
- **$L_2$ regularisation**: Adding $\frac{\lambda}{2}\lVert w \rVert^2$ to penalise large weights.
- **Early stopping**: Stopping and restoring weights at minimum validation loss.
- **Dropout**: Randomly zeroing hidden activations on each training step.
- **Thinned sub-network**: One of the $2^n$ active subsets created by dropout on $n$ units.
- **Bagging ensemble**: Averaging $k$ models trained on independently bootstrapped subsets.
