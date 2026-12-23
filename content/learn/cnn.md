A convolutional neural network (CNN) reads grid data like images by sliding small grids of learned numbers, called filters, across the input to detect local patterns. In the end-term exam, you calculate output shapes, count weights and biases, run a small convolution and pooling pass by hand, and push one loss gradient back to a single filter weight.

:::pre You need
- Addition, multiplication, rounding down (floor $\lfloor x \rfloor$), and fractions.
- Matrix shapes written as height by width (or height by width by channels).
- Vectors, matrix multiplication, exponents, logs, derivatives, softmax, and cross-entropy: see [the maths page](learn-foundations.html).
- ReLU and sigmoid slopes (reviewed below before you use them).
:::

## What gets asked

Counts cover the **10 end-term papers from May 2024 to May 2026**.

| Pattern | Papers | Total marks | Marks per part |
| :--- | :--- | :--- | :--- |
| Convolution, activation, and pooling by hand | 5 of 10 | 14 | 1 to 3 |
| Parameters across a network or conv stack | 3 of 10 | 9 | 2 to 4 |
| Gradient of loss w.r.t. a filter weight | 2 of 10 | 5 | 2 to 3 |
| Conv vs dense parameter counts | 2 of 10 | 5 | 2 to 3 |
| Output size, stride, or single-layer params | 1 of 10 | 2 | 2 |
| Same padding formula | 1 of 10 | 2 | 2 |

Older papers (2022 to 2023) also tested output size, stride, and single-layer parameters often, so those formulas remain core groundwork.

## Output size, stride, and padding

A **filter** (or **kernel**) is a small grid of weights that slides over an image. Each placement produces one output number. If the filter is wider than one pixel, it stops before running past the edge, so the output shrinks.

Three values set the output spatial size along each axis:

- **Input size $W$** (or $H$): pixels along that side.
- **Filter size $K$** (or $F$): size of the filter along that side.
- **Padding $P$**: zero rows or columns added to *each* side, giving padded length $W + 2P$.
- **Stride $S$**: step size in pixels between placements.

$$O = \left\lfloor \frac{W - K + 2P}{S} \right\rfloor + 1$$

The floor $\lfloor \cdot \rfloor$ rounds down to a whole number, dropping any leftover partial step. For rectangular inputs or filters, apply this separately to height and width.

Output depth (channels) ignores this formula. Each filter scans all input channels and outputs one 2D grid called a **feature map**. With $C_{\text{out}}$ filters, output depth is $C_{\text{out}}$.

<figure><svg viewBox="0 0 700 260" role="img" aria-label="A 5 by 5 input with padding 1 makes a 7 by 7 grid. A 3 by 3 filter sliding with stride 2 gives a 3 by 3 output."><text x="116" y="25" fill="#ecefe9" font-size="16" font-family="sans-serif" font-weight="600" text-anchor="middle">Input 5x5 + pad 1 (7x7)</text><rect x="32" y="42" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="44" y="59" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="56" y="42" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="68" y="59" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="80" y="42" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="92" y="59" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="104" y="42" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="116" y="59" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="128" y="42" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="140" y="59" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="152" y="42" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="164" y="59" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="176" y="42" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="188" y="59" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="32" y="66" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="44" y="83" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="56" y="66" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="80" y="66" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="104" y="66" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="128" y="66" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="152" y="66" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="176" y="66" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="188" y="83" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="32" y="90" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="44" y="107" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="56" y="90" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="80" y="90" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="104" y="90" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="128" y="90" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="152" y="90" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="176" y="90" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="188" y="107" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="32" y="114" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="44" y="131" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="56" y="114" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="80" y="114" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="104" y="114" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="128" y="114" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="152" y="114" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="176" y="114" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="188" y="131" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="32" y="138" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="44" y="155" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="56" y="138" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="80" y="138" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="104" y="138" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="128" y="138" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="152" y="138" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="176" y="138" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="188" y="155" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="32" y="162" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="44" y="179" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="56" y="162" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="80" y="162" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="104" y="162" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="128" y="162" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="152" y="162" width="24" height="24" fill="#212925" stroke="#46534c" stroke-width="1"/><rect x="176" y="162" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="188" y="179" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="32" y="186" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="44" y="203" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="56" y="186" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="68" y="203" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="80" y="186" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="92" y="203" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="104" y="186" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="116" y="203" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="128" y="186" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="140" y="203" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="152" y="186" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="164" y="203" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="176" y="186" width="24" height="24" fill="#18201c" stroke="#46534c" stroke-width="1"/><text x="188" y="203" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0</text><rect x="33" y="43" width="70" height="70" fill="none" stroke="#f3d67c" stroke-width="3" rx="2"/><rect x="81" y="43" width="70" height="70" fill="none" stroke="#a4c8ea" stroke-width="2.5" stroke-dasharray="6,3" rx="2"/><line x1="68" y1="226" x2="116" y2="226" stroke="#a4c8ea" stroke-width="2.5"/><polygon points="116,221 126,226 116,231" fill="#a4c8ea"/><text x="116" y="248" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">Stride S = 2 right</text><line x1="230" y1="126" x2="438" y2="126" stroke="#909c94" stroke-width="2"/><polygon points="438,120 450,126 438,132" fill="#909c94"/><text x="338" y="96" fill="#ecefe9" font-size="15" font-family="sans-serif" text-anchor="middle">3x3 filter, S = 2</text><text x="338" y="152" fill="#f3d67c" font-size="15" font-family="sans-serif" text-anchor="middle">(5 - 3 + 2)/2 + 1 = 3</text><text x="529" y="52" fill="#ecefe9" font-size="16" font-family="sans-serif" font-weight="600" text-anchor="middle">Output 3x3</text><rect x="478" y="72" width="34" height="34" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="512" y="72" width="34" height="34" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="546" y="72" width="34" height="34" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="478" y="106" width="34" height="34" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="512" y="106" width="34" height="34" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="546" y="106" width="34" height="34" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="478" y="140" width="34" height="34" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="512" y="140" width="34" height="34" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="546" y="140" width="34" height="34" fill="#212925" stroke="#46534c" stroke-width="1.2"/><rect x="512" y="72" width="34" height="34" fill="#1f2e3a" stroke="#a4c8ea" stroke-width="2.5"/><rect x="478" y="72" width="34" height="34" fill="#332f1e" stroke="#f3d67c" stroke-width="2.5"/><text x="495" y="94" fill="#f3d67c" font-size="15" font-family="sans-serif" font-weight="600" text-anchor="middle">1</text><text x="529" y="94" fill="#a4c8ea" font-size="15" font-family="sans-serif" font-weight="600" text-anchor="middle">2</text><text x="529" y="205" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">1 = gold, 2 = blue</text><text x="529" y="226" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">0 = padded border</text></svg><figcaption>A 5 by 5 input with padding 1 becomes 7 by 7. A 3 by 3 filter stepping right by stride 2 maps gold to cell 1 and blue to cell 2 in a 3 by 3 output.</figcaption></figure>

**Worked example.**

1. Input $15 \times 15$, filter $4 \times 4$, $P = 1$, $S = 2$:
   $$O = \left\lfloor \frac{15 - 4 + 2(1)}{2} \right\rfloor + 1 = \lfloor 6.5 \rfloor + 1 = 7.$$
   The $0.5$ is dropped before adding $1$.

2. Input $9 \times 6$, rectangular filter $3 \times 2$, $P = 0$, $S = 2$:
   $$H_{\text{out}} = \left\lfloor \frac{9 - 3}{2} \right\rfloor + 1 = 4, \qquad W_{\text{out}} = \left\lfloor \frac{6 - 2}{2} \right\rfloor + 1 = 3.$$
   Output shape is $4 \times 3$.

3. Input $200 \times 200 \times 4$, $8$ filters of $11 \times 11 \times 4$, $P = 0$, output $48 \times 48 \times 8$. Find $S$:
   $$48 = \left\lfloor \frac{200 - 11}{S} \right\rfloor + 1 \implies 47 = \left\lfloor \frac{189}{S} \right\rfloor.$$
   Checking integers gives $189/4 = 47.25$, floor $47$. Thus $S = 4$. ($S = 3$ gives $63$; $S = 5$ gives $37$.)

The same formula gives pooling output size when you replace $K$ with the pool window size.

{{pyq:6406532266901}}

## Same padding: keeping height and width unchanged

Without padding, each conv layer shrinks the image border. **Same padding** adds zeros so output height and width equal input height and width.

Take a square input of side $L$, square filter $F \times F$, and stride $S = 1$. Set $O = L$:

$$L = \frac{L - F + 2P}{1} + 1 = L - F + 2P + 1.$$

Subtract $L$ from both sides:

$$2P = F - 1 \implies P = \frac{F - 1}{2}.$$

This is an integer for odd filters ($F = 3, 5, 7, \ldots$). For even filters, equal padding on both sides cannot preserve exact size: with $L = 10$, $F = 4$, $S = 1$, $P = 1$ gives $9$ and $P = 2$ gives $11$.

:::key Padding per side vs total padding
$P$ is added to **each** side. One axis gains $2P$ zeros total: $P$ left and $P$ right (or $P$ top and $P$ bottom).
:::

**Worked example.** A $12 \times 12$ image uses a $5 \times 5$ filter with $S = 1$. Keep output at $12 \times 12$:

$$P = \frac{5 - 1}{2} = 2.$$

Check: $(12 - 5 + 2 \cdot 2)/1 + 1 = 12$. Adding $2$ zeros per side adds $4$ pixels total, balancing the $5 - 1 = 4$ lost to the filter.

{{pyq:6406532135770}}

## Counting parameters in a convolution layer

A **trainable parameter** is a learned weight or bias updated during training. Input pixels, output activations, ReLU, and pooling are not parameters.

An RGB image has $3$ channels (red, green, blue). A $5 \times 5$ filter is a 3D brick of size $5 \times 5 \times 3$ spanning every input channel at once. It slides across the whole image (**weight sharing**) to build one output channel, plus $1$ scalar **bias** per filter (unless ignored).

With input depth $C_{\text{in}}$, filter size $K_h \times K_w$, and $C_{\text{out}}$ filters:

$$\text{weights} = C_{\text{out}} \times (K_h \times K_w \times C_{\text{in}}), \qquad \text{biases} = C_{\text{out}}.$$

With one bias per filter:

$$\text{total parameters} = C_{\text{out}} \times (K_h \times K_w \times C_{\text{in}} + 1).$$

If the question says "ignore bias" or "no bias", drop $+1$. If no channel count is stated (for example, "$100 \times 100$ grayscale"), use $C_{\text{in}} = 1$. Input height, width, stride $S$, and padding $P$ do **not** appear here, so they never change the parameter count.

**Worked example.**

1. A $28 \times 28 \times 3$ image enters two conv layers with bias:
   - **Layer 1** ($6$ filters, $5 \times 5$, $C_{\text{in}} = 3$):
     $$\text{weights}_1 = 6 \times (5 \times 5 \times 3) = 450, \qquad \text{biases}_1 = 6, \qquad \text{total}_1 = 456.$$
   - **Layer 2** ($12$ filters, $3 \times 3$, $C_{\text{in}} = 6$ from Layer 1):
     $$\text{weights}_2 = 12 \times (3 \times 3 \times 6) = 648, \qquad \text{biases}_2 = 12, \qquad \text{total}_2 = 660.$$
   - Combined total: $456 + 660 = 1116$.

2. An input has extra non-spatial axes, such as $16 \times 16 \times 2 \times 4$. Multiply them for depth: $C_{\text{in}} = 2 \times 4 = 8$. With $5$ filters of $3 \times 3$ and bias:
   $$\text{total} = 5 \times (3 \times 3 \times 8 + 1) = 5 \times 73 = 365.$$
   Doubling $C_{\text{in}}$ doubles the weights, while biases stay $5$.

Use the calculator below to verify your hand counts.

{{widget:conv}}

{{pyq:6406532124749}}

## Counting parameters in a full CNN and comparing to dense layers

A full CNN stacks conv layers, pooling layers, a flatten step, and fully connected (dense) layers:

- **Pooling** (max or average): **$0$ parameters**. A $2 \times 2$ stride-$2$ pool halves height and halves width, cutting activations to roughly **one quarter** ($\frac{1}{4}$), not one half. For example, $18 \times 18 \times 8 = 2592$ drops to $9 \times 9 \times 8 = 648$.
- **Activations** (ReLU, sigmoid, softmax): **$0$ parameters**.
- **Dense (FC) layer**: links every flattened input $n_{\text{in}}$ to every neuron $n_{\text{out}}$:
  $$\text{params}_{\text{FC}} = n_{\text{out}} \times (n_{\text{in}} + 1) \quad (\text{drop } +1 \text{ without bias}).$$

Track spatial shape at every layer to get the exact flattened input $n_{\text{in}} = H \times W \times C$.

<figure><svg viewBox="0 0 700 235" role="img" aria-label="Full CNN pipeline from 20 by 20 by 3 input to 4 class outputs with output shapes and parameter counts at each layer."><text x="350" y="34" fill="#ecefe9" font-size="16" font-family="sans-serif" font-weight="600" text-anchor="middle">Shapes inside each layer, trainable parameters below</text><rect x="12" y="68" width="76" height="82" rx="6" fill="#212925" stroke="#46534c" stroke-width="2"/><text x="50.0" y="98" fill="#ecefe9" font-size="16" font-family="sans-serif" font-weight="600" text-anchor="middle">Input</text><text x="50.0" y="128" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">20x20x3</text><rect x="110" y="68" width="82" height="82" rx="6" fill="#212925" stroke="#f3d67c" stroke-width="2"/><text x="151.0" y="98" fill="#ecefe9" font-size="16" font-family="sans-serif" font-weight="600" text-anchor="middle">Conv1</text><text x="151.0" y="128" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">18x18x8</text><text x="151.0" y="180" fill="#f3d67c" font-size="15" font-family="sans-serif" font-weight="600" text-anchor="middle">224</text><rect x="214" y="68" width="72" height="82" rx="6" fill="#1c2320" stroke="#46534c" stroke-width="2"/><text x="250.0" y="98" fill="#ecefe9" font-size="16" font-family="sans-serif" font-weight="600" text-anchor="middle">Pool1</text><text x="250.0" y="128" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">9x9x8</text><text x="250.0" y="180" fill="#b9c3bb" font-size="15" font-family="sans-serif" font-weight="600" text-anchor="middle">0</text><rect x="308" y="68" width="76" height="82" rx="6" fill="#212925" stroke="#f3d67c" stroke-width="2"/><text x="346.0" y="98" fill="#ecefe9" font-size="16" font-family="sans-serif" font-weight="600" text-anchor="middle">Conv2</text><text x="346.0" y="128" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">7x7x12</text><text x="346.0" y="180" fill="#f3d67c" font-size="15" font-family="sans-serif" font-weight="600" text-anchor="middle">876</text><rect x="406" y="68" width="76" height="82" rx="6" fill="#1c2320" stroke="#46534c" stroke-width="2"/><text x="444.0" y="98" fill="#ecefe9" font-size="16" font-family="sans-serif" font-weight="600" text-anchor="middle">Pool2</text><text x="444.0" y="128" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">3x3x12</text><text x="444.0" y="180" fill="#b9c3bb" font-size="15" font-family="sans-serif" font-weight="600" text-anchor="middle">0</text><rect x="504" y="68" width="86" height="82" rx="6" fill="#212925" stroke="#a4c8ea" stroke-width="2"/><text x="547.0" y="98" fill="#ecefe9" font-size="16" font-family="sans-serif" font-weight="600" text-anchor="middle">FC 20</text><text x="547.0" y="128" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">108 -> 20</text><text x="547.0" y="180" fill="#a4c8ea" font-size="15" font-family="sans-serif" font-weight="600" text-anchor="middle">2180</text><rect x="612" y="68" width="76" height="82" rx="6" fill="#212925" stroke="#a4c8ea" stroke-width="2"/><text x="650.0" y="98" fill="#ecefe9" font-size="16" font-family="sans-serif" font-weight="600" text-anchor="middle">Out 4</text><text x="650.0" y="128" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">20 -> 4</text><text x="650.0" y="180" fill="#a4c8ea" font-size="15" font-family="sans-serif" font-weight="600" text-anchor="middle">84</text><line x1="90" y1="109" x2="102" y2="109" stroke="#909c94" stroke-width="2"/><polygon points="102,104 108,109 102,114" fill="#909c94"/><line x1="194" y1="109" x2="206" y2="109" stroke="#909c94" stroke-width="2"/><polygon points="206,104 212,109 206,114" fill="#909c94"/><line x1="288" y1="109" x2="300" y2="109" stroke="#909c94" stroke-width="2"/><polygon points="300,104 306,109 300,114" fill="#909c94"/><line x1="386" y1="109" x2="398" y2="109" stroke="#909c94" stroke-width="2"/><polygon points="398,104 404,109 398,114" fill="#909c94"/><line x1="484" y1="109" x2="496" y2="109" stroke="#909c94" stroke-width="2"/><polygon points="496,104 502,109 496,114" fill="#909c94"/><line x1="592" y1="109" x2="604" y2="109" stroke="#909c94" stroke-width="2"/><polygon points="604,104 610,109 604,114" fill="#909c94"/><text x="50" y="180" fill="#b9c3bb" font-size="15" font-family="sans-serif" text-anchor="middle">Params:</text><line x1="110" y1="196" x2="688" y2="196" stroke="#46534c" stroke-width="1.5"/><text x="399" y="218" fill="#ecefe9" font-size="15" font-family="sans-serif" text-anchor="middle">Total: 224 + 0 + 876 + 0 + 2180 + 84 = 3364</text></svg><figcaption>Layer shapes and parameter counts for the 20 by 20 by 3 example CNN. Pooling layers add zero parameters.</figcaption></figure>

**Worked example A (full CNN).** Input $20 \times 20 \times 3$, one bias per filter and per dense neuron:

| Layer | Spec | Output shape | Calculation | Params |
| :--- | :--- | :--- | :--- | :--- |
| Conv1 | $8$, $3\times 3$, $S=1, P=0$ | $(20-3)+1 = 18 \Rightarrow 18\times 18\times 8$ | $8(3\cdot 3\cdot 3 + 1)$ | $224$ |
| MaxPool1 | $2\times 2$, $S=2, P=0$ | $(18-2)/2+1 = 9 \Rightarrow 9\times 9\times 8$ | Fixed | $0$ |
| Conv2 | $12$, $3\times 3$, $S=1, P=0$ | $(9-3)+1 = 7 \Rightarrow 7\times 7\times 12$ | $12(3\cdot 3\cdot 8 + 1)$ | $876$ |
| MaxPool2 | $2\times 2$, $S=2, P=0$ | $\lfloor(7-2)/2\rfloor+1 = 3 \Rightarrow 3\times 3\times 12$ | Fixed | $0$ |
| FC | $20$ neurons | Flat $3\cdot 3\cdot 12 = 108 \Rightarrow 20$ | $20(108 + 1)$ | $2180$ |
| Output | $4$ neurons | $4$ | $4(20 + 1)$ | $84$ |

Total: $224 + 0 + 876 + 0 + 2180 + 84 = 3364$. Notice MaxPool2 rounds $\lfloor 2.5 \rfloor + 1 = 3$, not $4$.

**Worked example B (conv vs dense).** Take a $6 \times 6$ grayscale image ($36$ pixels, $C_{\text{in}} = 1$).

- **Dense** (with bias, $5$ neurons): $5 \times (36 + 1) = 185$.
- **Conv stack** (no bias): Conv1 ($4$ filters, $3 \times 3$) has $4 \cdot 3 \cdot 3 \cdot 1 = 36$; Conv2 ($5$ filters, $3 \times 3$) has $5 \cdot 3 \cdot 3 \cdot 4 = 180$. Total $= 216 > 185$. On a tiny image, multi-channel conv can exceed a single dense layer.
- **Full-image filter**: $5$ filters of $6 \times 6$ (no bias) use $5 \cdot 6 \cdot 6 \cdot 1 = 180$ weights, identical to a $5$-neuron dense layer without bias ($36 \cdot 5 = 180$).

{{pyq:6406531862730}}

## Computing convolution and pooling by hand

### Prerequisite: multiplying and summing a patch

Place the filter over a same-sized patch, multiply overlapping pairs, and add them:

$$\begin{bmatrix} 2 & 1 \\ 0 & 3 \end{bmatrix} \text{ and } \begin{bmatrix} 1 & 2 \\ -1 & 0 \end{bmatrix} \implies (2)(1)+(1)(2)+(0)(-1)+(3)(0) = 4.$$

Skip positions where the filter entry is $0$.

:::note No kernel flip in exams
Signal processing flips the filter by $180^\circ$. Deep learning libraries and this course's exams do **not** flip: they compute cross-correlation (direct multiply and sum).
:::

Follow four steps in order:

1. **Pad first** with $P$ zero rows and columns on each side to form $X_{\text{pad}}$.
2. **Slide and sum.** Output cell $(i, j)$ (0-indexed) uses the patch starting at row $iS$, column $jS$ of $X_{\text{pad}}$:
   $$Y_{i,j} = \sum_{a=0}^{K_h-1} \sum_{b=0}^{K_w-1} X_{\text{pad}}[iS + a,\, jS + b] \cdot K_{a,b}.$$
3. **Apply activation.** ReLU sets negative entries to $0$: $\operatorname{ReLU}(z) = \max(0, z)$.
4. **Pool the activated map.** Max-pooling keeps the largest value in each window; average-pooling takes the mean. If loss is asked, check whether $(\hat{y} - y)^2$ has a $\frac{1}{2}$ factor.

**Worked example.** Input $X$ ($4 \times 4$), filter $K$ ($3 \times 3$), $S = 2$, $P = 1$, ReLU, then $2 \times 2$ pooling ($S = 2$):

$$X = \begin{bmatrix} 1 & 0 & 2 & -1 \\ 3 & 1 & 0 & 2 \\ 0 & -2 & 1 & 1 \\ 2 & 1 & -1 & 0 \end{bmatrix}, \qquad K = \begin{bmatrix} 1 & 0 & -1 \\ 0 & 1 & 1 \\ 1 & 0 & 0 \end{bmatrix}.$$

1. Pad to $6 \times 6$:
   $$X_{\text{pad}} = \begin{bmatrix} 0 & 0 & 0 & 0 & 0 & 0 \\ 0 & 1 & 0 & 2 & -1 & 0 \\ 0 & 3 & 1 & 0 & 2 & 0 \\ 0 & 0 & -2 & 1 & 1 & 0 \\ 0 & 2 & 1 & -1 & 0 & 0 \\ 0 & 0 & 0 & 0 & 0 & 0 \end{bmatrix}.$$
2. Output size is $\lfloor(4 - 3 + 2)/2\rfloor + 1 = 2$. Non-zero entries of $K$ are $(0,0)=1$, $(0,2)=-1$, $(1,1)=1$, $(1,2)=1$, $(2,0)=1$:
   - $(0,0)$: $(0)(1)+(0)(-1)+(1)(1)+(0)(1)+(0)(1) = 1$.
   - $(0,1)$: $(0)(1)+(0)(-1)+(2)(1)+(-1)(1)+(1)(1) = 2$.
   - $(1,0)$: $(0)(1)+(1)(-1)+(0)(1)+(-2)(1)+(0)(1) = -3$.
   - $(1,1)$: $(1)(1)+(2)(-1)+(1)(1)+(1)(1)+(1)(1) = 2$.

   So $Y = \begin{bmatrix} 1 & 2 \\ -3 & 2 \end{bmatrix}$.
3. Apply ReLU: $R = \begin{bmatrix} 1 & 2 \\ 0 & 2 \end{bmatrix}$.
4. Pool $R$:
   - Max-pool: $\max(1, 2, 0, 2) = 2$.
   - Average-pool: $(1 + 2 + 0 + 2)/4 = 1.25$. (Pooling pre-ReLU wrongly gives $0.5$.)
   - With $y = 1$: $(\text{avg} - y)^2 = (1.25 - 1)^2 = 0.0625$, and $\frac{1}{2}(\text{max} - y)^2 = 0.5$.

{{pyq:6406532124741}}

## Backpropagation: gradient with respect to a kernel weight

### Prerequisite: chain rule and two activation slopes

For a chain $w \to z \to \hat{y} \to L$, multiply the local slopes:

$$\frac{\partial L}{\partial w} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z} \cdot \frac{\partial z}{\partial w}.$$

If $z = 3w + 1$, $\hat{y} = \operatorname{ReLU}(z)$, and $L = \frac{1}{2}(\hat{y} - 2)^2$, then at $w = 1$: $z = 4$, $\hat{y} = 4$, so $\frac{\partial L}{\partial w} = (4 - 2)(1)(3) = 6$.

- **ReLU slope**: $1$ if $z > 0$, else $0$.
- **Sigmoid slope**: for $\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}$, $\frac{d\hat{y}}{dz} = \hat{y}(1 - \hat{y})$.

Because filter weight $K_{a,b}$ is shared across all windows $(i, j)$, its gradient sums every window it touched:

$$\frac{\partial L}{\partial K_{a,b}} = \sum_{i,j} \frac{\partial L}{\partial Z_{i,j}} \cdot X_{\text{pad}}[iS + a,\, jS + b].$$

Here $Z$ is the pre-activation conv output. Pooling controls which terms survive:

- **Max-pooling**: only the winning cell gets the gradient; all others get $0$.
- **Average-pooling over $m$ cells**: every cell gets $\frac{1}{m}$ of the gradient ($\frac{1}{4}$ for a $2 \times 2$ pool).

Watch indexing: $K_{00}$ means top-left if 0-indexed, whereas $W_{12}$ means row 1, col 2 (0-indexed `(0, 1)`) if 1-indexed.

**Worked example A (max-pool + ReLU).** $X$ ($4 \times 4$), $K$ ($3 \times 3$), $S = 1$, $P = 0$, ReLU, $2 \times 2$ max-pool to $\hat{y}$, $y = 4$, $L = \frac{1}{2}(\hat{y} - y)^2$:

$$X = \begin{bmatrix} 1 & 2 & 0 & 1 \\ 0 & 3 & -1 & 2 \\ 2 & 1 & 2 & 0 \\ -1 & 0 & 1 & 3 \end{bmatrix}, \qquad K = \begin{bmatrix} 1 & -1 & 0 \\ 0 & 1 & 2 \\ 1 & 0 & 1 \end{bmatrix}.$$

1. Conv output: $Z = \begin{bmatrix} 4 & 6 \\ 2 & 9 \end{bmatrix}$. ReLU leaves it unchanged.
2. Max-pool picks $\hat{y} = 9$ at $(1, 1)$. Loss slope is $9 - 4 = 5$; ReLU slope is $1$.
3. Only window $(1, 1)$ passes gradient back. For $K_{0,1}$ (0-indexed), the aligned pixel is $X[1+0,\, 1+1] = X[1, 2] = -1$, so $\frac{\partial L}{\partial K_{0,1}} = 5 \cdot 1 \cdot (-1) = -5$. For $K_{1,2}$, the pixel is $X[2, 3] = 0$, so its gradient is $0$.

**Worked example B (average-pool + sigmoid).** $X$ ($4 \times 4$), $K$ ($3 \times 3$), $S = 1$, $P = 0$, avg-pool all $4$ cells of $A$ to $B$, sigmoid $\hat{y} = \sigma(B)$, with $\frac{\partial L}{\partial \hat{y}} = -2$:

$$X = \begin{bmatrix} 2 & -1 & 0 & 1 \\ 1 & 0 & 2 & -1 \\ -1 & 2 & 1 & 0 \\ 0 & 1 & -2 & 1 \end{bmatrix}, \qquad K = \begin{bmatrix} 0 & 1 & 0 \\ 1 & 1 & -1 \\ 0 & 0 & 1 \end{bmatrix}.$$

1. Conv output: $A = \begin{bmatrix} -1 & 3 \\ -2 & 6 \end{bmatrix}$. Average: $B = 6/4 = 1.5$.
2. Sigmoid: $\hat{y} = \sigma(1.5) \approx 0.8176$, slope $\hat{y}(1 - \hat{y}) \approx 0.1491$.
3. Weight $K_{0,0}$ touches the top-left $2 \times 2$ block of $X$: $2, -1, 1, 0$.
4. Multiply by $\frac{1}{4}$ and sum:
   $$\frac{\partial L}{\partial K_{0,0}} = (-2)(0.1491)\left(\frac{1}{4}\right)(2 - 1 + 1 + 0) \approx -0.1491.$$

A weight currently equal to $0$ still receives a non-zero gradient when its aligned inputs are non-zero.

{{pyq:6406532135778}}

## Do not lose marks here

- **Missing $+1$ in output size.** Wrong: $(300 - 15)/3 = 95$. Right: $\lfloor(300 - 15)/3\rfloor + 1 = 96$.
- **Rounding up in odd pooling.** Wrong: $2 \times 2$ stride-$2$ pool on $7 \times 7$ gives $4$. Right: $\lfloor(7 - 2)/2\rfloor + 1 = 3$.
- **Omitting $C_{\text{in}}$ in conv weights.** Wrong: $10 \times 5 \times 5 = 250$. Right (for $C_{\text{in}} = 4$): $10 \times 5 \times 5 \times 4 = 1000$.
- **Bias mismatch.** Check if bias is included or ignored. Count one bias per output filter, never per input channel.
- **Pooling halves parameters.** Wrong. Pooling has $0$ parameters and cuts activations by roughly $4\times$ (at $S = 2$).
- **Using $P = F - 1$ for same padding.** Wrong. $2P = F - 1$ total, so $P = (F - 1)/2$ per side.
- **Multiplying conv params by output area.** Wrong. Weights are shared across spatial positions; $H, W, S, P$ do not affect parameter count.
- **Pooling before ReLU.** Wrong: average of $\begin{bmatrix} 1 & 2 \\ -3 & 2 \end{bmatrix}$ is $0.5$. Right: apply ReLU first to get $1.25$.
- **Summing windows through max-pool.** Wrong. Max-pool sends gradient only through the winning cell. Sum (times $1/m$) only for average-pool.
- **Wrong pixel alignment.** Window $(i, j)$ and filter weight $(a, b)$ meet at $X_{\text{pad}}[iS + a,\, jS + b]$. Check 0-based vs 1-based naming.

## Two-minute recap

- Output size: $O = \lfloor (W - K + 2P)/S \rfloor + 1$; output depth equals number of filters $C_{\text{out}}$.
- Same padding at $S = 1$: $P = (F - 1)/2$ zeros per side.
- Conv params: $C_{\text{out}} \times (K_h \times K_w \times C_{\text{in}} + 1)$ (drop $+1$ if no bias). Independent of $H, W, S, P$.
- Pooling and activations have $0$ parameters; $2 \times 2$ stride-$2$ pool quarters activations.
- Dense params: $n_{\text{out}} \times (n_{\text{in}} + 1)$ with $n_{\text{in}} = H \times W \times C$ after flattening.
- Forward pass: pad, multiply and sum (no flip), activate (ReLU clamps negatives to $0$), then pool.
- Backprop to $K_{a,b}$: max-pool uses only the winner; average-pool scales by $1/m$ and sums windows; always multiply by $X_{\text{pad}}[iS + a,\, jS + b]$.

## Key terms

- **Convolutional neural network (CNN)**: A network that slides learned filters over grid inputs like images to detect local patterns.
- **Filter (kernel)**: A small weight tensor spanning all input channels that slides over the input to build one feature map.
- **Feature map**: The 2D grid produced by sliding one filter across the input volume.
- **Channel (depth)**: One 2D slice of an input or output volume, such as red, green, or blue.
- **Stride**: The pixel step size between consecutive filter or pooling placements.
- **Padding**: Zero rows and columns added to each border of an input before filtering.
- **Same padding**: Padding that keeps output height and width equal to input height and width ($P = (F - 1)/2$ at stride $1$).
- **Weight sharing**: Reusing the same filter weights at every spatial position instead of learning separate weights per pixel.
- **Max-pooling**: A fixed operation with zero parameters that outputs the largest number in each window.
- **Average-pooling**: A fixed operation with zero parameters that outputs the mean of the numbers in each window.
- **Flatten**: Reshaping an $H \times W \times C$ volume into a vector of length $H \cdot W \cdot C$ for a dense layer.
- **Cross-correlation**: Sliding a filter without a $180^\circ$ flip, which deep learning exams call convolution.
- **ReLU**: The function $\operatorname{ReLU}(z) = \max(0, z)$, which clamps negatives to $0$ and has slope $1$ above $0$.
- **Trainable parameter**: A learned weight or bias updated during training, excluding pixels, activations, and pooling.
