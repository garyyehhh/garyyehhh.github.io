---
title: "Regression algorithm: Linear Regression"
date: 2026-12-22
updated: 2026-12-22
course: "Cornell CS4780"
status: "Completed"
math: true
tags:
  - machine learning
  - probability
  - regression
  - linear regression
trail:
  - Machine Learning
  - Regression
  - Linear Regression
summary: "How assuming a line plus Gaussian noise leads to squared loss, and how adding a prior on the weights turns it into ridge regression."
thinking_excerpt: "The data doesn't really land on the line, so our observation is a little noisy."
---

It's good to first differentiate between a classification algorithm and a regression algorithm. A classification algorithm predicts a class, like spam or not spam. A regression algorithm predicts a number, like the price of a house.

The names are confusing: **logistic regression is a classification algorithm. Linear regression is a regression algorithm.**

| Algorithm | What $y$ is | What we assume about $P(y\mid\mathbf{x})$ |
| --- | --- | --- |
| Logistic regression | A class, $+1$ or $-1$ | A sigmoid of $\mathbf{w}^\top\mathbf{x}$ |
| Linear regression | Any real number | A Gaussian centred on $\mathbf{w}^\top\mathbf{x}$ |

## Two assumptions

We have some points, each with an input $\mathbf{x}_i$ and an output $y_i$, and we make two assumptions about how they are related.

**Firstly, we assume the relationship is linear.** There is some line that roughly models the points. With one feature it is an actual line, and with more features it is a flat plane, but either way the prediction is $\mathbf{w}^\top\mathbf{x}_i$. As in my [logistic regression note]({{ '/notes/logistic-regression/' | relative_url }}), the bias $b$ is absorbed into $\mathbf{w}$.

**Secondly, we assume the noise is Gaussian.** The data doesn't really land on the line. Each point is slightly off, above or below it. Hence our observation is a little noisy, and we assume that this noise follows a Gaussian distribution:

$$
y_i=\mathbf{w}^\top\mathbf{x}_i+\epsilon_i,
\qquad
\epsilon_i\sim\mathcal{N}(0,\sigma^2)
$$

The mean of 0 says that, on average, the points are not systematically above or below the line. The variance $\sigma^2$ says how far off they typically are, and it is the same for every point.

<figure class="concept-diagram sigmoid-diagram" id="noise-figure">
  <svg viewBox="0 0 740 304" role="img" aria-label="Points around a line, and the Gaussian noise that puts them there" aria-describedby="noise-desc">
    <desc id="noise-desc">Left: seven points scattered a little above and below a rising straight line, each joined to the line by a short vertical dashed segment. Right: the same points and line, with a bell curve standing on its side at three of the inputs. Each bell runs up and down, is centred on the line, and has the same width.</desc>
    <path d="M34 262H358" />
    <path d="M42 270V40" />
    <path class="tangent-guide" d="M69.6 211.2V190.9" stroke-dasharray="4 4" />
    <path class="tangent-guide" d="M111.0 190.6V213.5" stroke-dasharray="4 4" />
    <path class="tangent-guide" d="M152.4 169.9V155.9" stroke-dasharray="4 4" />
    <path class="tangent-guide" d="M193.8 149.3V160.4" stroke-dasharray="4 4" />
    <path class="tangent-guide" d="M235.2 128.7V102.8" stroke-dasharray="4 4" />
    <path class="tangent-guide" d="M276.6 108.0V135.8" stroke-dasharray="4 4" />
    <path class="tangent-guide" d="M318.0 87.4V71.8" stroke-dasharray="4 4" />
    <path class="constraint" style="stroke-width: 3.5px" d="M48.9 221.6L345.6 73.6" />
    <circle cx="69.6" cy="190.9" r="5.5" />
    <circle cx="111.0" cy="213.5" r="5.5" />
    <circle cx="152.4" cy="155.9" r="5.5" />
    <circle cx="193.8" cy="160.4" r="5.5" />
    <circle cx="235.2" cy="102.8" r="5.5" />
    <circle cx="276.6" cy="135.8" r="5.5" />
    <circle cx="318.0" cy="71.8" r="5.5" />
    <text x="198" y="26" text-anchor="middle">a line, roughly</text>
    <text class="contour-label" x="354" y="292" text-anchor="end">x</text>
    <text class="contour-label" x="32" y="56" text-anchor="end">y</text>
    <path d="M404 262H728" />
    <path d="M412 270V40" />
    <path d="M481.0 251.6V129.5" stroke-dasharray="3 5" />
    <path class="vector blue-vector" d="M481.5 251.6 L481.8 248.6 L482.3 245.5 L482.9 242.5 L483.7 239.4 L484.8 236.4 L486.3 233.3 L488.2 230.3 L490.5 227.2 L493.3 224.2 L496.6 221.1 L500.3 218.1 L504.4 215.0 L508.7 212.0 L513.0 208.9 L517.2 205.9 L521.1 202.8 L524.4 199.7 L526.9 196.7 L528.5 193.6 L529.0 190.6 L528.5 187.5 L526.9 184.5 L524.4 181.4 L521.1 178.4 L517.2 175.3 L513.0 172.3 L508.7 169.2 L504.4 166.2 L500.3 163.1 L496.6 160.1 L493.3 157.0 L490.5 154.0 L488.2 150.9 L486.3 147.9 L484.8 144.8 L483.7 141.8 L482.9 138.7 L482.3 135.6 L481.8 132.6 L481.5 129.5" />
    <path d="M563.8 210.3V88.2" stroke-dasharray="3 5" />
    <path class="vector blue-vector" d="M564.3 210.3 L564.6 207.3 L565.1 204.2 L565.7 201.2 L566.5 198.1 L567.6 195.1 L569.1 192.0 L571.0 189.0 L573.3 185.9 L576.1 182.9 L579.4 179.8 L583.1 176.8 L587.2 173.7 L591.5 170.7 L595.8 167.6 L600.0 164.6 L603.9 161.5 L607.2 158.5 L609.7 155.4 L611.3 152.4 L611.8 149.3 L611.3 146.2 L609.7 143.2 L607.2 140.1 L603.9 137.1 L600.0 134.0 L595.8 131.0 L591.5 127.9 L587.2 124.9 L583.1 121.8 L579.4 118.8 L576.1 115.7 L573.3 112.7 L571.0 109.6 L569.1 106.6 L567.6 103.5 L566.5 100.5 L565.7 97.4 L565.1 94.4 L564.6 91.3 L564.3 88.2" />
    <path d="M646.6 169.1V47.0" stroke-dasharray="3 5" />
    <path class="vector blue-vector" d="M647.1 169.1 L647.4 166.0 L647.9 163.0 L648.5 159.9 L649.3 156.8 L650.4 153.8 L651.9 150.7 L653.8 147.7 L656.1 144.6 L658.9 141.6 L662.2 138.5 L665.9 135.5 L670.0 132.4 L674.3 129.4 L678.6 126.3 L682.8 123.3 L686.7 120.2 L690.0 117.2 L692.5 114.1 L694.1 111.1 L694.6 108.0 L694.1 105.0 L692.5 101.9 L690.0 98.8 L686.7 95.8 L682.8 92.7 L678.6 89.7 L674.3 86.6 L670.0 83.6 L665.9 80.5 L662.2 77.5 L658.9 74.4 L656.1 71.4 L653.8 68.3 L651.9 65.3 L650.4 62.2 L649.3 59.2 L648.5 56.1 L647.9 53.1 L647.4 50.0 L647.1 47.0" />
    <path class="constraint" style="stroke-width: 3.5px" d="M418.9 221.6L715.6 73.6" />
    <circle cx="439.6" cy="190.9" r="5.5" />
    <circle cx="481.0" cy="213.5" r="5.5" />
    <circle cx="522.4" cy="155.9" r="5.5" />
    <circle cx="563.8" cy="160.4" r="5.5" />
    <circle cx="605.2" cy="102.8" r="5.5" />
    <circle cx="646.6" cy="135.8" r="5.5" />
    <circle cx="688.0" cy="71.8" r="5.5" />
    <text x="568" y="26" text-anchor="middle">Gaussian noise</text>
    <text class="contour-label" x="724" y="292" text-anchor="end">x</text>
    <text class="contour-label" x="402" y="56" text-anchor="end">y</text>
  </svg>
  <figcaption>Left: the points roughly follow a line, and each one is off by a vertical gap $\epsilon_i$. Right: our assumption about those gaps. At every $\mathbf{x}$ there is a bell curve in the $y$ direction, centred on the line and equally wide everywhere, and the point we observe is one draw from it.</figcaption>
</figure>

There is an equivalent way to write this. For a given $\mathbf{x}_i$, the value $\mathbf{w}^\top\mathbf{x}_i$ is just a fixed number. Adding noise centred at 0 to a fixed number gives the same bell curve, now centred at that number:

$$
y_i\mid\mathbf{x}_i\sim\mathcal{N}(\mathbf{w}^\top\mathbf{x}_i,\ \sigma^2)
$$

Writing out the Gaussian density:

$$
P(y_i\mid\mathbf{x}_i,\mathbf{w})
=
\frac{1}{\sqrt{2\pi\sigma^2}}\,
e^{-\frac{(\mathbf{w}^\top\mathbf{x}_i-y_i)^2}{2\sigma^2}}
$$

The only part of this that depends on how well the line fits is $(\mathbf{w}^\top\mathbf{x}_i-y_i)^2$, the squared gap between the line and the point. The smaller the gap, the more likely the point. (Strictly, this is a density and not a probability, because $y$ is continuous, but we maximize it in the same way.) So the squared loss is already sitting in the exponent, and the rest of the derivation is about getting it out.

<details class="math-detour">
  <summary><span>Why a Gaussian?</span></summary>
  <div class="math-detour-content">
    <p>The noise is everything about $y$ that the line does not capture. For a house price, that could be the state of the kitchen, how rushed the seller was, the weather on the day of the viewing, and so on.</p>

    <p>If the noise is the sum of many small, independent effects like these, the central limit theorem says the sum is approximately Gaussian, even if the individual effects are not. It is still an assumption. If a few points can be wildly off, the Gaussian is a poor description of the noise.</p>
  </div>
</details>

## Estimating w with MLE

As in the previous notes, we have two approaches to estimate $\mathbf{w}$: MLE and MAP.

MLE asks: which $\mathbf{w}$ makes the data we observed most likely? We assume the training examples are independent, so their probabilities multiply:

$$
\begin{aligned}
&\hat{\mathbf{w}}_{MLE}
\\
&\quad=
\arg\max_{\mathbf{w}}P(y_1,\mathbf{x}_1,\ldots,y_n,\mathbf{x}_n\mid\mathbf{w})
\\
&\quad=
\arg\max_{\mathbf{w}}\prod_{i=1}^{n}P(y_i,\mathbf{x}_i\mid\mathbf{w})
\end{aligned}
$$

We only have a model for $y_i$ given $\mathbf{x}_i$, so we split each term with the chain rule:

$$
\begin{aligned}
&\hat{\mathbf{w}}_{MLE}
\\
&\quad=
\arg\max_{\mathbf{w}}\prod_{i=1}^{n}P(y_i\mid\mathbf{x}_i,\mathbf{w})\,P(\mathbf{x}_i\mid\mathbf{w})
\\
&\quad=
\arg\max_{\mathbf{w}}\prod_{i=1}^{n}P(y_i\mid\mathbf{x}_i,\mathbf{w})\,P(\mathbf{x}_i)
\\
&\quad=
\arg\max_{\mathbf{w}}\prod_{i=1}^{n}P(y_i\mid\mathbf{x}_i,\mathbf{w})
\end{aligned}
$$

The second line holds because $\mathbf{w}$ only describes how $y$ depends on $\mathbf{x}$. It says nothing about which inputs we happen to see, so $P(\mathbf{x}_i\mid\mathbf{w})=P(\mathbf{x}_i)$. That makes $P(\mathbf{x}_i)$ a constant, and a constant does not change which $\mathbf{w}$ wins, so we drop it.

Now we take the log. For a single point, the log cancels the $e$ and brings the exponent down:

$$
\begin{aligned}
&\log P(y_i\mid\mathbf{x}_i,\mathbf{w})
\\
&\quad=
\log\frac{1}{\sqrt{2\pi\sigma^2}}-\frac{(\mathbf{w}^\top\mathbf{x}_i-y_i)^2}{2\sigma^2}
\end{aligned}
$$

The first term has no $\mathbf{w}$ in it, so we drop it too. For all the points together, the log turns the product into a sum:

$$
\begin{aligned}
&\hat{\mathbf{w}}_{MLE}
\\
&\quad=
\arg\max_{\mathbf{w}}\sum_{i=1}^{n}\log P(y_i\mid\mathbf{x}_i,\mathbf{w})
\\
&\quad=
\arg\max_{\mathbf{w}}\ -\frac{1}{2\sigma^2}\sum_{i=1}^{n}(\mathbf{w}^\top\mathbf{x}_i-y_i)^2
\end{aligned}
$$

What is left is the squared gaps, with a minus sign and a constant in front. Maximizing a negative is the same as minimizing the positive. And since we are minimizing with respect to $\mathbf{w}$, the constant $\frac{1}{2\sigma^2}$ is not relevant: it scales the loss, but it does not change which $\mathbf{w}$ gives the minimum. So we drop it.

Then we divide by $n$. This does not change which $\mathbf{w}$ wins either, but now the loss is the average squared error, so the number we get actually means something:

$$
\boxed{
\hat{\mathbf{w}}_{MLE}
=
\arg\min_{\mathbf{w}}\ \frac{1}{n}\sum_{i=1}^{n}(\mathbf{w}^\top\mathbf{x}_i-y_i)^2
}
$$

This is the squared loss, and estimating $\mathbf{w}$ by minimizing it is called ordinary least squares (OLS). Notice that $\sigma^2$ has disappeared. We never needed to know how noisy the data is to find the best line.

### What the loss measures

Dividing by $n$ makes the loss easy to interpret: it tells us how far off we are on average for a particular example. The one thing to be careful about is that it is the average *squared* error. If $y$ is in pounds, the loss is in pounds squared. Taking the square root brings it back to pounds.

Squaring also changes which mistakes matter. Suppose we are off by 1, 1, 1 and 5 on four examples. The average squared error is:

$$
\frac{1+1+1+25}{4}=7
$$

and 25 of that 28 comes from a single point. Being off by 5 costs 25 times as much as being off by 1, so one far-off point can pull the line a long way towards it. This goes back to the Gaussian assumption: under a bell curve, a point far from the line is extremely unlikely, so the model tries hard to explain it.

## Finding the minimum

The loss is a parabola in $\mathbf{w}$ (a bowl, when there is more than one weight); hence it is convex, differentiable and continuous. So, just like logistic regression, OLS can be optimized with gradient descent or Newton's method.

Newton's method is especially nice here. In my [gradient descent note]({{ '/notes/gradient-descent-intuition/' | relative_url }}), it pretended the loss was a parabola and jumped to the bottom of it. Now there is nothing to pretend, because the loss really is a parabola. So as long as the bowl has a single lowest point, one step lands exactly on it, wherever we start.

When the bowl has a single lowest point, OLS also has a closed form:

$$
\hat{\mathbf{w}}_{MLE}=(XX^\top)^{-1}X\mathbf{y}^\top
$$

Here each column of $X$ is one training example, and $\mathbf{y}$ is the row of labels. So why don't people always just solve it this way? Because $XX^\top$ is a $d\times d$ matrix, where $d$ is the number of features. With a few features this is fine, but with a lot of features the matrix is gigantic: storing it takes $O(d^2)$ memory, and inverting it takes $O(d^3)$ time, which can take forever. Newton's method has the same problem, since its Hessian is also $d\times d$. Gradient descent never has to build this matrix.

## Adding a prior with MAP

With MAP, we ask which $\mathbf{w}$ is most plausible after seeing the data. Writing $D$ for all the points $(\mathbf{x}_1,y_1),\ldots,(\mathbf{x}_n,y_n)$, Bayes' rule gives:

$$
\begin{aligned}
\hat{\mathbf{w}}_{MAP}
&=
\arg\max_{\mathbf{w}}P(\mathbf{w}\mid D)
\\
&=
\arg\max_{\mathbf{w}}\frac{P(D\mid\mathbf{w})\,P(\mathbf{w})}{P(D)}
\end{aligned}
$$

$P(D)$ does not contain $\mathbf{w}$, so we drop it. $P(D\mid\mathbf{w})$ is the likelihood from before, and it simplifies in exactly the same way. The only new part is the prior $P(\mathbf{w})$:

$$
\begin{aligned}
&\hat{\mathbf{w}}_{MAP}
\\
&\quad=
\arg\max_{\mathbf{w}}\left[\prod_{i=1}^{n}P(y_i\mid\mathbf{x}_i,\mathbf{w})\right]P(\mathbf{w})
\end{aligned}
$$

As with logistic regression, we use a Gaussian prior centred at zero, which says we expect the weights to be small:

$$
\mathbf{w}\sim\mathcal{N}(\mathbf{0},\tau^2I)
$$

A note on the symbols: in my logistic regression note, $\sigma^2$ was the variance of the prior. Here $\sigma^2$ is already the variance of the noise, so the prior gets $\tau^2$.

Its log works just like the log of the noise, and again we drop the constant:

$$
\log P(\mathbf{w})=-\frac{1}{2\tau^2}\mathbf{w}^\top\mathbf{w}+\text{const}
$$

So taking the log of everything, and flipping the sign to turn the argmax into an argmin:

$$
\begin{aligned}
&\hat{\mathbf{w}}_{MAP}
\\
&\quad=
\arg\min_{\mathbf{w}}\ \frac{1}{2\sigma^2}\sum_{i=1}^{n}(\mathbf{w}^\top\mathbf{x}_i-y_i)^2
\\
&\qquad\qquad\quad+\frac{1}{2\tau^2}\mathbf{w}^\top\mathbf{w}
\end{aligned}
$$

To get the average squared error back, we multiply everything by $\frac{2\sigma^2}{n}$. It is a positive constant, so the minimum does not move. We can't just drop $\frac{1}{2\sigma^2}$ this time, because that would change the balance between the two terms. So $\sigma^2$ does not disappear here, it ends up inside $\lambda$:

$$
\boxed{
\begin{aligned}
&\hat{\mathbf{w}}_{MAP}
\\
&\quad=
\arg\min_{\mathbf{w}}\ \frac{1}{n}\sum_{i=1}^{n}(\mathbf{w}^\top\mathbf{x}_i-y_i)^2
\\
&\qquad\qquad\quad+\lambda\lVert\mathbf{w}\rVert_2^2
\end{aligned}
}
$$

$$
\text{where}\quad\lambda=\frac{\sigma^2}{n\tau^2}
$$

This is also called ridge regression. Here $\lVert\mathbf{w}\rVert_2^2$ is just another way to write $\mathbf{w}^\top\mathbf{w}$, the squared length of $\mathbf{w}$.

Why do we prefer small weights? If a weight is very large, a small change in that feature swings the prediction a lot. That is often a sign that the line is chasing the noise in the training data. With the penalty, a large weight has a cost, so we only accept one if it makes the fit clearly better.

One detail: since $b$ is absorbed into $\mathbf{w}$, this penalty also pulls $b$ towards zero. In practice the bias is usually left out of the penalty, because there is no reason to expect the line to pass near the origin.

### What λ is telling us

$\lambda$ decides how much we listen to the prior compared with the data, and each symbol in it makes sense intuitively:

- **Noisier data** (large $\sigma^2$) gives a larger $\lambda$. If the points are unreliable, trust them less.
- **A stronger belief in small weights** (small $\tau^2$) gives a larger $\lambda$.
- **More data** (large $n$) gives a smaller $\lambda$. With enough examples, the data speaks for itself, just like the coin toss in my [MLE and MAP note]({{ '/notes/mle-map-probabilistic-classification/' | relative_url }}).

In practice we do not know $\sigma^2$ or $\tau^2$, so we try several values of $\lambda$ and keep the one that predicts best on data we held out from training.

### A small example

Take one feature, no bias, and two points, $(1,1)$ and $(2,3)$. The prediction is $wx$, so the average squared error is:

$$
\frac{(w-1)^2+(2w-3)^2}{2}
$$

The first point alone wants $w=1$ and the second wants $w=1.5$. The average squared error is lowest in between, at $w=1.4$. That is the OLS answer.

For ridge with $\lambda=1$, we add $w^2$ to it. The prior wants $w=0$, the data wants $w=1.4$, and the lowest point of the two together is in between, at $w=1$.

<figure class="concept-diagram sigmoid-diagram" id="ridge-figure">
  <svg viewBox="0 0 640 316" role="img" aria-label="Adding the penalty moves the minimum towards zero" aria-describedby="ridge-desc">
    <desc id="ridge-desc">Three parabolas against the weight w. The average squared error has its minimum at w equals 1.4. The penalty has its minimum at 0. Their sum is a narrower parabola with its minimum in between, at w equals 1.</desc>
    <path d="M40 262H612" />
    <path d="M112 270V34" />
    <path class="tangent-guide" d="M49.0 258.4 L53.5 258.9 L58.0 259.4 L62.5 259.8 L67.0 260.2 L71.5 260.5 L76.0 260.8 L80.5 261.1 L85.0 261.3 L89.5 261.5 L94.0 261.7 L98.5 261.8 L103.0 261.9 L107.5 262.0 L112.0 262.0 L116.5 262.0 L121.0 261.9 L125.5 261.8 L130.0 261.7 L134.5 261.5 L139.0 261.3 L143.5 261.1 L148.0 260.8 L152.5 260.5 L157.0 260.2 L161.5 259.8 L166.0 259.4 L170.5 258.9 L175.0 258.4 L179.5 257.9 L184.0 257.4 L188.5 256.8 L193.0 256.1 L197.5 255.5 L202.0 254.8 L206.5 254.0 L211.0 253.2 L215.5 252.4 L220.0 251.6 L224.5 250.7 L229.0 249.7 L233.5 248.8 L238.0 247.8 L242.5 246.8 L247.0 245.7 L251.5 244.6 L256.0 243.4 L260.5 242.3 L265.0 241.0 L269.5 239.8 L274.0 238.5 L278.5 237.2 L283.0 235.8 L287.5 234.4 L292.0 233.0 L296.5 231.5 L301.0 230.0 L305.5 228.5 L310.0 226.9 L314.5 225.3 L319.0 223.6 L323.5 222.0 L328.0 220.2 L332.5 218.5 L337.0 216.7 L341.5 214.9 L346.0 213.0 L350.5 211.1 L355.0 209.1 L359.5 207.2 L364.0 205.2 L368.5 203.1 L373.0 201.0 L377.5 198.9 L382.0 196.8 L386.5 194.6 L391.0 192.3 L395.5 190.1 L400.0 187.8 L404.5 185.4 L409.0 183.0 L413.5 180.6 L418.0 178.2 L422.5 175.7 L427.0 173.2 L431.5 170.6 L436.0 168.0 L440.5 165.4 L445.0 162.7 L449.5 160.0 L454.0 157.3 L458.5 154.5 L463.0 151.7 L467.5 148.9 L472.0 146.0 L476.5 143.1 L481.0 140.1 L485.5 137.1 L490.0 134.1 L494.5 131.0 L499.0 127.9 L503.5 124.8 L508.0 121.6 L512.5 118.4 L517.0 115.2 L521.5 111.9 L526.0 108.6 L530.5 105.2 L535.0 101.8 L539.5 98.4 L544.0 95.0 L548.5 91.5 L553.0 87.9 L557.5 84.4 L562.0 80.8 L566.5 77.1 L571.0 73.4 L575.5 69.7 L580.0 66.0 L584.5 62.2 L589.0 58.3 L593.5 54.5 L598.0 50.6 L602.5 46.7 L607.0 42.7" stroke-dasharray="7 6" />
    <path class="vector blue-vector" d="M76.0 73.5 L80.5 79.3 L85.0 84.9 L89.5 90.5 L94.0 96.0 L98.5 101.4 L103.0 106.7 L107.5 111.9 L112.0 117.0 L116.5 122.0 L121.0 127.0 L125.5 131.8 L130.0 136.6 L134.5 141.2 L139.0 145.8 L143.5 150.3 L148.0 154.7 L152.5 159.0 L157.0 163.2 L161.5 167.3 L166.0 171.4 L170.5 175.3 L175.0 179.2 L179.5 182.9 L184.0 186.6 L188.5 190.2 L193.0 193.7 L197.5 197.1 L202.0 200.4 L206.5 203.6 L211.0 206.7 L215.5 209.8 L220.0 212.7 L224.5 215.6 L229.0 218.3 L233.5 221.0 L238.0 223.6 L242.5 226.1 L247.0 228.5 L251.5 230.8 L256.0 233.0 L260.5 235.1 L265.0 237.2 L269.5 239.1 L274.0 241.0 L278.5 242.7 L283.0 244.4 L287.5 246.0 L292.0 247.5 L296.5 248.9 L301.0 250.2 L305.5 251.4 L310.0 252.6 L314.5 253.6 L319.0 254.6 L323.5 255.4 L328.0 256.2 L332.5 256.9 L337.0 257.5 L341.5 258.0 L346.0 258.4 L350.5 258.7 L355.0 258.9 L359.5 259.1 L364.0 259.1 L368.5 259.1 L373.0 258.9 L377.5 258.7 L382.0 258.4 L386.5 258.0 L391.0 257.5 L395.5 256.9 L400.0 256.2 L404.5 255.4 L409.0 254.6 L413.5 253.6 L418.0 252.6 L422.5 251.4 L427.0 250.2 L431.5 248.9 L436.0 247.5 L440.5 246.0 L445.0 244.4 L449.5 242.7 L454.0 241.0 L458.5 239.1 L463.0 237.2 L467.5 235.1 L472.0 233.0 L476.5 230.8 L481.0 228.5 L485.5 226.1 L490.0 223.6 L494.5 221.0 L499.0 218.3 L503.5 215.6 L508.0 212.7 L512.5 209.8 L517.0 206.7 L521.5 203.6 L526.0 200.4 L530.5 197.1 L535.0 193.7 L539.5 190.2 L544.0 186.6 L548.5 182.9 L553.0 179.2 L557.5 175.3 L562.0 171.4 L566.5 167.3 L571.0 163.2 L575.5 159.0 L580.0 154.7 L584.5 150.3 L589.0 145.8 L593.5 141.2 L598.0 136.6 L602.5 131.8 L607.0 127.0" />
    <path class="constraint" style="stroke-width: 3.5px" d="M76.0 72.3 L80.5 78.4 L85.0 84.3 L89.5 90.0 L94.0 95.7 L98.5 101.2 L103.0 106.6 L107.5 111.9 L112.0 117.0 L116.5 122.0 L121.0 126.9 L125.5 131.7 L130.0 136.3 L134.5 140.8 L139.0 145.2 L143.5 149.4 L148.0 153.5 L152.5 157.5 L157.0 161.4 L161.5 165.1 L166.0 168.8 L170.5 172.3 L175.0 175.6 L179.5 178.9 L184.0 182.0 L188.5 184.9 L193.0 187.8 L197.5 190.5 L202.0 193.1 L206.5 195.6 L211.0 197.9 L215.5 200.2 L220.0 202.3 L224.5 204.2 L229.0 206.1 L233.5 207.8 L238.0 209.4 L242.5 210.8 L247.0 212.2 L251.5 213.4 L256.0 214.4 L260.5 215.4 L265.0 216.2 L269.5 216.9 L274.0 217.5 L278.5 217.9 L283.0 218.2 L287.5 218.4 L292.0 218.5 L296.5 218.4 L301.0 218.2 L305.5 217.9 L310.0 217.5 L314.5 216.9 L319.0 216.2 L323.5 215.4 L328.0 214.4 L332.5 213.4 L337.0 212.2 L341.5 210.8 L346.0 209.4 L350.5 207.8 L355.0 206.1 L359.5 204.2 L364.0 202.3 L368.5 200.2 L373.0 197.9 L377.5 195.6 L382.0 193.1 L386.5 190.5 L391.0 187.8 L395.5 184.9 L400.0 182.0 L404.5 178.9 L409.0 175.6 L413.5 172.3 L418.0 168.8 L422.5 165.1 L427.0 161.4 L431.5 157.5 L436.0 153.5 L440.5 149.4 L445.0 145.2 L449.5 140.8 L454.0 136.3 L458.5 131.7 L463.0 126.9 L467.5 122.0 L472.0 117.0 L476.5 111.9 L481.0 106.6 L485.5 101.2 L490.0 95.7 L494.5 90.0 L499.0 84.3 L503.5 78.4 L508.0 72.3" />
    <path d="M292.0 218.5V262" stroke-dasharray="3 5" />
    <circle class="constraint-label" cx="292.0" cy="218.5" r="6.5" />
    <circle class="blue-vector-head" cx="364.0" cy="259.1" r="6.5" />
    <text class="contour-label" x="112" y="294" text-anchor="middle">0</text>
    <text class="constraint-label" x="292" y="294" text-anchor="middle">1</text>
    <text class="glow-contour-label" x="364" y="294" text-anchor="middle">1.4</text>
    <text class="contour-label" x="608" y="294" text-anchor="end">w</text>
    <text class="constraint-label" x="292" y="190" text-anchor="middle">ridge</text>
    <text class="glow-contour-label" x="519" y="246">OLS</text>
    <text x="614" y="28" text-anchor="end">penalty</text>
  </svg>
  <figcaption>The two-point example with $\lambda=1$. Blue: the average squared error, lowest at $w=1.4$. Dashed: the penalty $\lambda w^2$, lowest at $0$. Green: the two added together, lowest at $w=1$, in between.</figcaption>
</figure>

Adding the penalty to a parabola gives another parabola, so we can find the minimum of ridge in the same way as OLS. It has a closed form too:

$$
\hat{\mathbf{w}}_{MAP}=(XX^\top+n\lambda I)^{-1}X\mathbf{y}^\top
$$

The $n$ is there because our loss divides the squared error by $n$. Adding $n\lambda I$ only changes the diagonal, so the matrix is still $d\times d$, and inverting it is just as expensive as for OLS.

## Are both of them squared loss?

When I first saw OLS and ridge regression side by side, both were listed as squared loss, and I didn't really understand it. Are both of them squared loss? Yes. But there are some differences:

| | OLS | Ridge regression |
| --- | --- | --- |
| Estimate | MLE | MAP with a Gaussian prior |
| Loss | Squared loss | Squared loss |
| Regularization | None | $\lambda\lVert\mathbf{w}\rVert_2^2$ (L2) |
| What we minimize | $\frac{1}{n}\sum_i(\mathbf{w}^\top\mathbf{x}_i-y_i)^2$ | $\frac{1}{n}\sum_i(\mathbf{w}^\top\mathbf{x}_i-y_i)^2+\lambda\lVert\mathbf{w}\rVert_2^2$ |

The two parts come from two different assumptions. The squared loss comes from the noise: what we assume about how the points scatter around the line. The penalty comes from the prior: what we believe about $\mathbf{w}$ before seeing any data. If we set $\lambda=0$, the penalty disappears and ridge becomes OLS again.

Logistic regression has the same shape. Its MAP estimate was the logistic loss plus the same kind of penalty on $\mathbf{w}$. So in both notes, the assumption about $P(y\mid\mathbf{x})$ gives us the loss, and the prior on $\mathbf{w}$ gives us the regularization.
