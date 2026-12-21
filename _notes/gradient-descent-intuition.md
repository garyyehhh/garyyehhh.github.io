---
title: "Gradient Descent, One Step at a Time"
date: 2026-12-20
updated: 2026-12-21
course: "Cornell CS4780"
status: "Completed"
math: true
tags:
  - machine learning
  - optimization
  - gradient descent
trail:
  - Machine Learning
  - Optimization
  - Gradient Descent
summary: "How approximating the loss with a Taylor expansion, one small step at a time, leads to gradient descent, AdaGrad and Newton's method."
thinking_excerpt: "If you zoom in enough, at one point you will not feel the curvature."
---

At the end of my [logistic regression note]({{ '/notes/logistic-regression/' | relative_url }}), the problem had become:

$$
\min_{\mathbf{w}}\ \ell(\mathbf{w})
$$

We want to minimize a loss function that is convex, continuous and differentiable, but there is no closed-form answer. So we start somewhere and keep improving.

## Approximating the loss

For nasty, complicated functions, we can make assumptions. Let's assume the function is linear, or quadratic. Now we can find the minimum more easily.

At each point $\mathbf{w}_0$, we draw a line and take a step $\mathbf{s}$ in the direction of the line. At the new point, we draw another line and repeat the process.

Formally, we can use Taylor's expansion:

$$
\ell(\mathbf{w}+\mathbf{s})
\approx
\ell(\mathbf{w})+g(\mathbf{w})^\top\mathbf{s}+\frac{1}{2}\mathbf{s}^\top H(\mathbf{w})\,\mathbf{s}
$$

Here $g(\mathbf{w})$ is the gradient of $\ell$ at $\mathbf{w}$ and $H(\mathbf{w})$ is the Hessian, the matrix of second derivatives. Keeping only the first two terms is the linear approximation, which is what gradient descent uses. Keeping the third term as well gives the quadratic approximation.

<details class="math-detour">
  <summary><span>Why should $\mathbf{s}$ be small enough?</span></summary>
  <div class="math-detour-content">
    <p>If you take tiny little steps, small enough, you would think the function is a straight line. If you zoom in enough, at one point you will not feel the curvature. Hence, locally, the approximation that the function is linear is not a bad approximation.</p>

    <p>The Taylor expansion only holds when $\mathbf{s}$ is really, really small. Further away from $\mathbf{w}$, the curvature we ignored starts to matter, and the approximation stops describing the real loss.</p>
  </div>
</details>

So the process is:

1. Approximate the loss around the current point with the Taylor expansion.
2. Take a small step in the direction that makes the approximation smaller.
3. At the new point, approximate the loss again.
4. Repeat.

## Gradient descent

In gradient descent, the vector $\mathbf{s}$ that we add to $\mathbf{w}$ to go downhill is just the negative gradient, scaled by a small step size $\alpha>0$:

$$
\mathbf{s}=-\alpha\,g(\mathbf{w})
$$

It is straightforward to check that this step lowers the loss. Plugging it into the linear approximation:

$$
\begin{aligned}
\underbrace{\ell\big(\mathbf{w}-\alpha\,g(\mathbf{w})\big)}_{\text{after one update}}
&\approx
\ell(\mathbf{w})-\alpha\,g(\mathbf{w})^\top g(\mathbf{w})
\\
&<
\underbrace{\ell(\mathbf{w})}_{\text{before}}
\end{aligned}
$$

The term $g(\mathbf{w})^\top g(\mathbf{w})=\lVert g(\mathbf{w})\rVert^2$ is a squared length, so it is positive whenever we are not already at a point where the gradient is zero. With $\alpha>0$, we are subtracting something positive, so the loss goes down.

That gives the update rule:

$$
\mathbf{w}\leftarrow\mathbf{w}-\alpha\,g(\mathbf{w})
$$

The idea: if we take $-\alpha\,g(\mathbf{w})$ often enough, we will eventually come to the minimum. Why? Because the function is convex. As long as each step really goes downhill, we keep going down until the gradient is zero, and a convex function has no local minimum other than the global one for us to get stuck in.

## The step size matters

The argument above only works if $\alpha$ is small enough for the Taylor expansion to hold. Choosing it is a balance:

1. $\alpha$ too small will make progress slow.
2. $\alpha$ too large can even diverge.

<figure class="concept-diagram sigmoid-diagram">
  <svg viewBox="0 0 740 310" role="img" aria-label="Gradient descent with three step sizes" aria-describedby="step-size-desc">
    <desc id="step-size-desc">Left: three gradient descent runs on the same bowl, all from the same start. A too-small step size creeps down in many tiny steps, a well-chosen one reaches the bottom in a few hops, and a too-large one jumps across the bowl and lands higher each time. Right: the loss after each iteration for the same three runs. The too-small run falls slowly, the well-chosen run drops to nearly zero within two iterations, and the too-large run climbs.</desc>
    <g>
      <path d="M25 268.0H375" />
      <path d="M35.0 61.0 L40.5 74.6 L46.0 87.7 L51.5 100.3 L57.0 112.5 L62.5 124.2 L68.0 135.5 L73.5 146.3 L79.0 156.7 L84.5 166.6 L90.0 176.0 L95.5 185.0 L101.0 193.5 L106.5 201.5 L112.0 209.1 L117.5 216.2 L123.0 222.9 L128.5 229.1 L134.0 234.9 L139.5 240.2 L145.0 245.0 L150.5 249.4 L156.0 253.3 L161.5 256.7 L167.0 259.7 L172.5 262.2 L178.0 264.3 L183.5 265.9 L189.0 267.1 L194.5 267.8 L200.0 268.0 L205.5 267.8 L211.0 267.1 L216.5 265.9 L222.0 264.3 L227.5 262.2 L233.0 259.7 L238.5 256.7 L244.0 253.3 L249.5 249.4 L255.0 245.0 L260.5 240.2 L266.0 234.9 L271.5 229.1 L277.0 222.9 L282.5 216.2 L288.0 209.1 L293.5 201.5 L299.0 193.5 L304.5 185.0 L310.0 176.0 L315.5 166.6 L321.0 156.7 L326.5 146.3 L332.0 135.5 L337.5 124.2 L343.0 112.5 L348.5 100.3 L354.0 87.7 L359.5 74.6 L365.0 61.0" />
      <path class="tangent-guide" d="M90.0 176.0 Q205.5 129.0 321.0 156.7 Q193.9 102.8 66.9 133.3 Q206.7 71.5 346.4 105.0 Q192.7 33.9 38.9 70.8" stroke-dasharray="7 6" />
      <path class="constraint" style="stroke-width: 3px" d="M90.0 176.0 Q128.5 168.3 167.0 259.7 Q178.6 257.4 190.1 267.3 Q193.6 266.6 197.0 267.9" />
      <circle class="blue-vector-head" cx="98.8" cy="190.1" r="4.5" />
      <circle class="blue-vector-head" cx="106.9" cy="202.1" r="4.5" />
      <circle class="blue-vector-head" cx="114.3" cy="212.2" r="4.5" />
      <circle class="blue-vector-head" cx="121.2" cy="220.8" r="4.5" />
      <circle class="blue-vector-head" cx="127.5" cy="228.0" r="4.5" />
      <circle class="blue-vector-head" cx="133.3" cy="234.2" r="4.5" />
      <circle class="blue-vector-head" cx="138.6" cy="239.4" r="4.5" />
      <circle class="blue-vector-head" cx="143.5" cy="243.8" r="4.5" />
      <circle class="blue-vector-head" cx="148.1" cy="247.5" r="4.5" />
      <circle class="blue-vector-head" cx="152.2" cy="250.6" r="4.5" />
      <circle class="constraint-label" cx="167.0" cy="259.7" r="5.5" />
      <circle class="constraint-label" cx="190.1" cy="267.3" r="5.5" />
      <circle class="constraint-label" cx="197.0" cy="267.9" r="5.5" />
      <circle cx="321.0" cy="156.7" r="5.5" />
      <circle cx="66.9" cy="133.3" r="5.5" />
      <circle cx="346.4" cy="105.0" r="5.5" />
      <circle cx="38.9" cy="70.8" r="5.5" />
      <circle cx="90.0" cy="176.0" r="7" />
      <text x="76.0" y="182.0" text-anchor="end">start</text>
      <text class="contour-label" x="200" y="294.0" text-anchor="middle">w</text>
    </g>
    <g>
      <path d="M450 268H720" />
      <path d="M450 268V30" />
      <path class="tangent-guide" d="M450.0 124.0 L476.0 93.8 L502.0 57.2 L513.5 37.6" stroke-dasharray="7 6" />
      <path class="constraint" style="stroke-width: 3px" d="M450.0 124.0 L476.0 255.0 L502.0 266.8 L528.0 267.9 L554.0 268.0 L580.0 268.0 L606.0 268.0 L632.0 268.0 L658.0 268.0 L684.0 268.0 L710.0 268.0" />
      <path class="vector blue-vector" d="M450.0 124.0 L476.0 146.1 L502.0 164.8 L528.0 180.7 L554.0 194.1 L580.0 205.4 L606.0 215.1 L632.0 223.2 L658.0 230.1 L684.0 235.9 L710.0 240.8" />
      <text x="525.5" y="47.6">too large</text>
      <text class="glow-contour-label" x="530" y="160">too small</text>
      <text class="constraint-label" x="488" y="256">about right</text>
      <text class="contour-label" x="585" y="294" text-anchor="middle">iteration</text>
      <text class="contour-label" x="440" y="40" text-anchor="end">loss</text>
    </g>
  </svg>
  <figcaption>Three runs of gradient descent on $\ell(w)=w^2$, all starting from $w=-2$, with $\alpha=0.04$ (too small), $\alpha=0.35$ (about right) and $\alpha=1.05$ (too large). Left: where each step lands on the loss. Right: the loss after each step.</figcaption>
</figure>

So how do we choose $\alpha$?

## AdaGrad

AdaGrad's idea: as you do your optimization, you keep track of the gradients you have seen in the past, and use them to set the step size for each dimension separately.

$$
\begin{aligned}
&\mathbf{z}\leftarrow\mathbf{0}\\
&\textbf{repeat:}\\
&\qquad g\leftarrow g(\mathbf{w}_t)\\
&\qquad \mathbf{z}\leftarrow\mathbf{z}+g\odot g\\
&\qquad \mathbf{w}_{t+1}\leftarrow\mathbf{w}_t-\alpha\,\frac{g}{\sqrt{\mathbf{z}+\epsilon}}\\
&\qquad \textbf{stop if }\lVert\mathbf{w}_{t+1}-\mathbf{w}_t\rVert<\delta
\end{aligned}
$$

Here $\odot$ multiplies two vectors entry by entry, so $\mathbf{z}$ holds, for every dimension, the sum of the squared gradients so far. The square root and the division are also entry by entry, and $\epsilon$ is a tiny number that stops us from dividing by zero.

So every dimension $d$ effectively gets its own step size:

$$
\frac{\alpha}{\sqrt{z_d+\epsilon}}
$$

The intuition: with small gradients, the curve is shallow, and to speed up we take larger steps. With big gradients, taking a large step means we might overshoot to the other side of the curve, so we take smaller steps.

### Why the cancelling matters

**Without cancelling, the steepest direction picks $\alpha$ for everyone.** In plain gradient descent the step in each direction is $\alpha\,g$, so it is $\alpha$ times how steep that direction is. A loss can be steep in one direction and shallow in another, like a long, narrow valley. $\alpha$ has to be small enough not to overshoot in the steepest direction, or the steps there grow every time and the whole thing blows up, like the "too large" run above. But that same small $\alpha$ is then used in the shallow direction, where it is far too small, like the "too small" run. No single $\alpha$ is right for both, so gradient descent bounces between the walls and crawls along the floor.

**With cancelling, steepness drops out of the step size.** AdaGrad divides each direction by the size of its own past gradients. If a direction has seen gradients of about the same size $G$ for $t$ steps, then $z_d\approx tG^2$, and the step is:

$$
\alpha\,\frac{G}{\sqrt{tG^2}}=\frac{\alpha}{\sqrt{t}}
$$

$G$ is on the top and the bottom, so it cancels, and steep and shallow directions end up taking steps of the same size. In fact, since $z_d$ already includes the current gradient, $\lvert g_d\rvert\le\sqrt{z_d}$, so no single step can be longer than $\alpha$ in any direction, however steep it is.

In one line: cancelling means we no longer have to choose $\alpha$ to suit the worst direction. We still pick $\alpha$, but it is no longer a compromise between directions.

<figure class="concept-diagram sigmoid-diagram" id="valley-figure">
  <svg viewBox="0 0 740 290" role="img" aria-label="Plain gradient descent and AdaGrad in a narrow valley" aria-describedby="valley-desc">
    <desc id="valley-desc">Contour lines of a long, narrow valley: steep from top to bottom, shallow from left to right. Left: plain gradient descent zigzags between the steep walls and is still far from the minimum after 25 steps. Right: AdaGrad, from the same start, settles onto the valley floor within a few steps and walks along it to the minimum.</desc>
    <defs><clipPath id="valley-clip-10"><rect x="10" y="44" width="350" height="230" rx="6" /></clipPath><clipPath id="valley-clip-380"><rect x="380" y="44" width="350" height="230" rx="6" /></clipPath></defs>
    <g clip-path="url(#valley-clip-10)">
    <path d="M274.6 150.0A35.4 12.0 0 1 0 345.4 150.0A35.4 12.0 0 1 0 274.6 150.0" />
    <path d="M239.2 150.0A70.8 24.0 0 1 0 380.8 150.0A70.8 24.0 0 1 0 239.2 150.0" />
    <path d="M198.0 150.0A112.0 37.9 0 1 0 422.0 150.0A112.0 37.9 0 1 0 198.0 150.0" />
    <path d="M151.6 150.0A158.4 53.7 0 1 0 468.4 150.0A158.4 53.7 0 1 0 151.6 150.0" />
    <path d="M100.5 150.0A209.5 71.0 0 1 0 519.5 150.0A209.5 71.0 0 1 0 100.5 150.0" />
    <path d="M47.3 150.0A262.7 89.0 0 1 0 572.7 150.0A262.7 89.0 0 1 0 47.3 150.0" />
    <path d="M-6.8 150.0A316.8 107.3 0 1 0 626.8 150.0A316.8 107.3 0 1 0 -6.8 150.0" />
    </g>
    <path class="tangent-guide" d="M58.0 90.0 L70.0 204.0 L81.4 101.4 L92.2 193.7 L102.6 110.6 L112.4 185.4 L121.8 118.1 L130.8 178.7 L139.3 124.2 L147.4 173.2 L155.1 129.1 L162.5 168.8 L169.5 133.1 L176.1 165.3 L182.5 136.3 L188.6 162.4 L194.3 138.9 L199.8 160.0 L205.1 141.0 L210.0 158.1 L214.8 142.7 L219.3 156.6 L223.6 144.1 L227.7 155.3 L231.6 145.2 L235.4 154.3" />
    <circle class="" cx="70.0" cy="204.0" r="4" />
    <circle class="" cx="81.4" cy="101.4" r="4" />
    <circle class="" cx="92.2" cy="193.7" r="4" />
    <circle class="" cx="102.6" cy="110.6" r="4" />
    <circle class="" cx="112.4" cy="185.4" r="4" />
    <circle class="" cx="121.8" cy="118.1" r="4" />
    <circle class="" cx="130.8" cy="178.7" r="4" />
    <circle class="" cx="139.3" cy="124.2" r="4" />
    <circle class="" cx="147.4" cy="173.2" r="4" />
    <circle class="" cx="155.1" cy="129.1" r="4" />
    <circle class="" cx="162.5" cy="168.8" r="4" />
    <circle class="" cx="169.5" cy="133.1" r="4" />
    <circle class="" cx="176.1" cy="165.3" r="4" />
    <circle class="" cx="182.5" cy="136.3" r="4" />
    <circle class="" cx="188.6" cy="162.4" r="4" />
    <circle class="" cx="194.3" cy="138.9" r="4" />
    <circle class="" cx="199.8" cy="160.0" r="4" />
    <circle class="" cx="205.1" cy="141.0" r="4" />
    <circle class="" cx="210.0" cy="158.1" r="4" />
    <circle class="" cx="214.8" cy="142.7" r="4" />
    <circle class="" cx="219.3" cy="156.6" r="4" />
    <circle class="" cx="223.6" cy="144.1" r="4" />
    <circle class="" cx="227.7" cy="155.3" r="4" />
    <circle class="" cx="231.6" cy="145.2" r="4" />
    <circle class="" cx="235.4" cy="154.3" r="4" />
    <circle cx="58.0" cy="90.0" r="6.5" />
    <path d="M303.0 143.0L317.0 157.0M303.0 157.0L317.0 143.0" style="stroke:#050505;stroke-width:2.5" />
    <text class="" x="185.0" y="28" text-anchor="middle">plain gradient descent</text>
    <text class="contour-label" x="58.0" y="76.0" text-anchor="middle">start</text>
    <text class="contour-label" x="310.0" y="184.0" text-anchor="middle">minimum</text>
    <g clip-path="url(#valley-clip-380)">
    <path d="M644.6 150.0A35.4 12.0 0 1 0 715.4 150.0A35.4 12.0 0 1 0 644.6 150.0" />
    <path d="M609.2 150.0A70.8 24.0 0 1 0 750.8 150.0A70.8 24.0 0 1 0 609.2 150.0" />
    <path d="M568.0 150.0A112.0 37.9 0 1 0 792.0 150.0A112.0 37.9 0 1 0 568.0 150.0" />
    <path d="M521.6 150.0A158.4 53.7 0 1 0 838.4 150.0A158.4 53.7 0 1 0 521.6 150.0" />
    <path d="M470.5 150.0A209.5 71.0 0 1 0 889.5 150.0A209.5 71.0 0 1 0 470.5 150.0" />
    <path d="M417.3 150.0A262.7 89.0 0 1 0 942.7 150.0A262.7 89.0 0 1 0 417.3 150.0" />
    <path d="M363.2 150.0A316.8 107.3 0 1 0 996.8 150.0A316.8 107.3 0 1 0 363.2 150.0" />
    </g>
    <path class="constraint" d="M428.0 90.0 L470.0 180.0 L496.9 139.8 L517.4 153.3 L534.0 148.9 L548.2 150.4 L560.3 149.9 L571.0 150.0 L580.5 150.0 L589.0 150.0 L596.7 150.0 L603.6 150.0 L609.8 150.0 L615.5 150.0 L620.7 150.0 L625.4 150.0 L629.8 150.0 L633.7 150.0 L637.4 150.0 L640.7 150.0 L643.8 150.0 L646.6 150.0 L649.3 150.0 L651.6 150.0 L653.9 150.0 L655.9 150.0" />
    <circle class="constraint-label" cx="470.0" cy="180.0" r="4" />
    <circle class="constraint-label" cx="496.9" cy="139.8" r="4" />
    <circle class="constraint-label" cx="517.4" cy="153.3" r="4" />
    <circle class="constraint-label" cx="534.0" cy="148.9" r="4" />
    <circle class="constraint-label" cx="548.2" cy="150.4" r="4" />
    <circle class="constraint-label" cx="560.3" cy="149.9" r="4" />
    <circle class="constraint-label" cx="571.0" cy="150.0" r="4" />
    <circle class="constraint-label" cx="580.5" cy="150.0" r="4" />
    <circle class="constraint-label" cx="589.0" cy="150.0" r="4" />
    <circle class="constraint-label" cx="596.7" cy="150.0" r="4" />
    <circle class="constraint-label" cx="603.6" cy="150.0" r="4" />
    <circle class="constraint-label" cx="609.8" cy="150.0" r="4" />
    <circle class="constraint-label" cx="615.5" cy="150.0" r="4" />
    <circle class="constraint-label" cx="620.7" cy="150.0" r="4" />
    <circle class="constraint-label" cx="625.4" cy="150.0" r="4" />
    <circle class="constraint-label" cx="629.8" cy="150.0" r="4" />
    <circle class="constraint-label" cx="633.7" cy="150.0" r="4" />
    <circle class="constraint-label" cx="637.4" cy="150.0" r="4" />
    <circle class="constraint-label" cx="640.7" cy="150.0" r="4" />
    <circle class="constraint-label" cx="643.8" cy="150.0" r="4" />
    <circle class="constraint-label" cx="646.6" cy="150.0" r="4" />
    <circle class="constraint-label" cx="649.3" cy="150.0" r="4" />
    <circle class="constraint-label" cx="651.6" cy="150.0" r="4" />
    <circle class="constraint-label" cx="653.9" cy="150.0" r="4" />
    <circle class="constraint-label" cx="655.9" cy="150.0" r="4" />
    <circle cx="428.0" cy="90.0" r="6.5" />
    <path d="M673.0 143.0L687.0 157.0M673.0 157.0L687.0 143.0" style="stroke:#050505;stroke-width:2.5" />
    <text class="constraint-label" x="555.0" y="28" text-anchor="middle">AdaGrad</text>
    <text class="contour-label" x="428.0" y="76.0" text-anchor="middle">start</text>
    <text class="contour-label" x="680.0" y="184.0" text-anchor="middle">minimum</text>
  </svg>
  <figcaption>The same narrow valley, $\ell(\mathbf{w})=\tfrac{1}{4}w_1^2+10\,w_2^2$, and 25 steps from the same start. Plain gradient descent uses $\alpha=0.095$, just under the largest value that does not blow up in the steep direction, so it bounces between the walls and crawls along the floor. AdaGrad ($\alpha=1.5$) divides each direction by the size of its own past gradients, so the bouncing dies out within a few steps and it walks along the floor to the minimum.</figcaption>
</figure>

One detail: each step uses both the current gradient and the history. The current gradient $g$ on the top sets the direction and how steep it is right now. The history $\sqrt{\mathbf{z}}$ on the bottom decides what counts as steep or shallow for this direction, so "shallow" really means small compared with this direction's own past gradients. Near the minimum, the current gradient gets small while $\mathbf{z}$ stays large, so AdaGrad does not start taking bigger steps again. $\mathbf{z}$ only grows, so the step size $\alpha/\sqrt{z_d+\epsilon}$ only shrinks.

<details class="math-detour">
  <summary><span>Where do shallow directions come from? Rare features</span></summary>
  <div class="math-detour-content">
    <p>Take spam filtering, where every email is a vector of word counts.</p>

    <ol>
      <li><strong>A feature that is 0 gives its weight no gradient.</strong> The score is $\mathbf{w}^\top\mathbf{x}$, so the gradient for weight $w_d$ from one example is multiplied by that example’s feature value $x_d$. If an email does not contain “lottery”, then $x_\text{lottery}=0$, and that email says nothing about how to change $w_\text{lottery}$.</li>
      <li><strong>So a rare word’s weight hardly ever hears anything.</strong> If “lottery” appears in 2 emails out of 10,000, only those 2 contribute to its gradient, so its gradient is small. “The” appears in every email, so all 10,000 contribute and its gradient is large.</li>
      <li><strong>That is a shallow direction.</strong> Changing $w_\text{lottery}$ only changes the score of 2 emails, so the loss barely moves along that axis. Changing $w_\text{the}$ changes every email’s score, so that axis is steep.</li>
      <li><strong>Plain gradient descent crawls along it.</strong> The step is $\alpha\,g$ and $g$ is small, so $w_\text{lottery}$ barely moves, even though “lottery” might be a strong spam signal.</li>
      <li><strong>AdaGrad speeds it up.</strong> $z_\text{lottery}$ stays small, so dividing by its square root gives a bigger step. $z_\text{the}$ is large, so its step stays small.</li>
    </ol>

    <p>So rare features are a very common real-world source of shallow directions, which is why AdaGrad became popular for text data, where most words are missing from most examples.</p>
  </div>
</details>

## When to stop

The last line of the loop stops when $\mathbf{w}$ barely moves between iterations, with $\delta$ as the threshold.

We actually do not need to get exactly to the minimum. In machine learning, the loss we minimize, like the logistic loss, is a smooth stand-in for what we really want to minimize: the zero-one loss, which just counts wrong predictions. Once we are close to the minimum, getting any closer won't really make a difference to the predictions.

## Newton's method

It's good that we get close to the minimum, but since AdaGrad's step size only shrinks, can we actually get to the minimum? This is where we use the second-order approximation.

Gradient descent only kept the first two terms of the Taylor expansion. Now we keep all three:

$$
\ell(\mathbf{w}+\mathbf{s})
\approx
\ell(\mathbf{w})+g(\mathbf{w})^\top\mathbf{s}+\frac{1}{2}\mathbf{s}^\top H(\mathbf{w})\,\mathbf{s}
$$

We pretend the function is this parabola. For a parabola, we can find the minimum in closed form, so we just jump to the minimum of the parabola. The distance from $\mathbf{w}$ to that minimum is the step $\mathbf{s}$. At the new point, we fit a new parabola and repeat.

Because $\ell$ is convex, the parabola opens upwards and has a minimum. To find it, we minimize with respect to $\mathbf{s}$: take the derivative, set it to zero, and solve.

$$
\begin{aligned}
g(\mathbf{w})+H(\mathbf{w})\,\mathbf{s}&=0\\
\Rightarrow\quad\mathbf{s}&=-H(\mathbf{w})^{-1}g(\mathbf{w})
\end{aligned}
$$

So the update is:

$$
\mathbf{w}\leftarrow\mathbf{w}-H(\mathbf{w})^{-1}g(\mathbf{w})
$$

There is no $\alpha$ here: the parabola itself tells us how far to step. Compared with gradient descent, the gradient is now divided by the curvature, so sharply curved directions get short steps and gently curved directions get long ones.

Newton's method converges very fast once it is close to the minimum. If the loss really is a parabola, one step lands exactly on the minimum.

### When Newton's method goes wrong

The parabola is only a good stand-in for the loss near $\mathbf{w}$. Far from the minimum, it can be badly wrong. If the loss is flattening out where we stand, the fitted parabola is much wider than the loss, so its minimum lies far away on the other side. The step overshoots, the next parabola overshoots even further, and the iterates spiral out of control and diverge. This can happen even though the loss is convex.

So Newton's method usually only works if you are already close to the minimum.

<figure class="concept-diagram sigmoid-diagram" id="newton-figure">
  <svg viewBox="0 0 740 310" role="img" aria-label="Newton steps close to and farther from the minimum" aria-describedby="newton-desc">
    <desc id="newton-desc">The same convex loss in both panels, drawn as a solid curve, with the parabola that Newton's method fits at the starting point w0 drawn dashed. Left: starting close to the minimum, the parabola hugs the loss, its minimum lands near the true minimum, and the next steps go straight in. Right: starting farther away, where the loss is flattening out, the fitted parabola is much wider than the loss, so its minimum is far on the other side and the step overshoots.</desc>
    <defs><clipPath id="newton-clip-10"><rect x="10" y="40" width="350" height="230" /></clipPath><clipPath id="newton-clip-380"><rect x="380" y="40" width="350" height="230" /></clipPath></defs>
    <g clip-path="url(#newton-clip-10)">
    <path d="M18 252.0H352" />
    <path class="vector blue-vector" d="M17.0 131.3 L19.8 134.4 L22.6 137.3 L25.4 140.2 L28.2 143.1 L31.0 145.8 L33.8 148.5 L36.6 151.2 L39.4 153.7 L42.2 156.2 L45.0 158.7 L47.8 161.1 L50.6 163.4 L53.4 165.6 L56.2 167.8 L59.0 169.9 L61.8 172.0 L64.6 174.0 L67.4 175.9 L70.2 177.7 L73.0 179.5 L75.8 181.3 L78.6 182.9 L81.4 184.5 L84.2 186.1 L87.0 187.5 L89.8 188.9 L92.6 190.3 L95.4 191.5 L98.2 192.8 L101.0 193.9 L103.8 195.0 L106.6 196.0 L109.4 197.0 L112.2 197.8 L115.0 198.7 L117.8 199.4 L120.6 200.1 L123.4 200.7 L126.2 201.3 L129.0 201.8 L131.8 202.2 L134.6 202.6 L137.4 202.9 L140.2 203.1 L143.0 203.3 L145.8 203.4 L148.6 203.5 L151.4 203.5 L154.2 203.4 L157.0 203.2 L159.8 203.0 L162.6 202.7 L165.4 202.4 L168.2 202.0 L171.0 201.5 L173.8 201.0 L176.6 200.4 L179.4 199.7 L182.2 199.0 L185.0 198.2 L187.8 197.3 L190.6 196.4 L193.4 195.4 L196.2 194.3 L199.0 193.2 L201.8 192.0 L204.6 190.8 L207.4 189.5 L210.2 188.1 L213.0 186.6 L215.8 185.1 L218.6 183.6 L221.4 181.9 L224.2 180.2 L227.0 178.5 L229.8 176.6 L232.6 174.7 L235.4 172.8 L238.2 170.7 L241.0 168.6 L243.8 166.5 L246.6 164.3 L249.4 162.0 L252.2 159.6 L255.0 157.2 L257.8 154.7 L260.6 152.2 L263.4 149.6 L266.2 146.9 L269.0 144.2 L271.8 141.4 L274.6 138.5 L277.4 135.6 L280.2 132.6 L283.0 129.5 L285.8 126.4 L288.6 123.2 L291.4 119.9 L294.2 116.6 L297.0 113.2 L299.8 109.8 L302.6 106.2 L305.4 102.7 L308.2 99.0 L311.0 95.3 L313.8 91.5 L316.6 87.7 L319.4 83.8 L322.2 79.8 L325.0 75.8 L327.8 71.7 L330.6 67.5 L333.4 63.3 L336.2 59.0 L339.0 54.6 L341.8 50.2 L344.6 45.7 L347.4 41.2 L350.2 36.6 L353.0 31.9" stroke-dasharray="7 6" />
    <path class="constraint" style="stroke-width: 3.5px" d="M17.0 56.5 L19.8 59.6 L22.6 62.8 L25.4 65.9 L28.2 69.0 L31.0 72.1 L33.8 75.2 L36.6 78.3 L39.4 81.3 L42.2 84.4 L45.0 87.4 L47.8 90.5 L50.6 93.5 L53.4 96.5 L56.2 99.5 L59.0 102.5 L61.8 105.4 L64.6 108.4 L67.4 111.3 L70.2 114.2 L73.0 117.1 L75.8 120.0 L78.6 122.8 L81.4 125.7 L84.2 128.5 L87.0 131.3 L89.8 134.0 L92.6 136.7 L95.4 139.4 L98.2 142.1 L101.0 144.7 L103.8 147.3 L106.6 149.9 L109.4 152.4 L112.2 154.9 L115.0 157.3 L117.8 159.7 L120.6 162.0 L123.4 164.3 L126.2 166.5 L129.0 168.6 L131.8 170.7 L134.6 172.8 L137.4 174.7 L140.2 176.6 L143.0 178.4 L145.8 180.1 L148.6 181.7 L151.4 183.2 L154.2 184.6 L157.0 186.0 L159.8 187.2 L162.6 188.3 L165.4 189.2 L168.2 190.1 L171.0 190.8 L173.8 191.4 L176.6 191.9 L179.4 192.2 L182.2 192.4 L185.0 192.5 L187.8 192.4 L190.6 192.2 L193.4 191.9 L196.2 191.4 L199.0 190.8 L201.8 190.1 L204.6 189.2 L207.4 188.3 L210.2 187.2 L213.0 186.0 L215.8 184.6 L218.6 183.2 L221.4 181.7 L224.2 180.1 L227.0 178.4 L229.8 176.6 L232.6 174.7 L235.4 172.8 L238.2 170.7 L241.0 168.6 L243.8 166.5 L246.6 164.3 L249.4 162.0 L252.2 159.7 L255.0 157.3 L257.8 154.9 L260.6 152.4 L263.4 149.9 L266.2 147.3 L269.0 144.7 L271.8 142.1 L274.6 139.4 L277.4 136.7 L280.2 134.0 L283.0 131.3 L285.8 128.5 L288.6 125.7 L291.4 122.8 L294.2 120.0 L297.0 117.1 L299.8 114.2 L302.6 111.3 L305.4 108.4 L308.2 105.4 L311.0 102.5 L313.8 99.5 L316.6 96.5 L319.4 93.5 L322.2 90.5 L325.0 87.4 L327.8 84.4 L330.6 81.3 L333.4 78.3 L336.2 75.2 L339.0 72.1 L341.8 69.0 L344.6 65.9 L347.4 62.8 L350.2 59.6 L353.0 56.5" />
    </g>
    <path d="M149.2 203.5V252.0" stroke-dasharray="3 5" />
    <circle class="blue-vector-head" cx="149.2" cy="203.5" r="5" />
    <path class="vector" d="M241.0 268.0H155.2" />
    <path class="vector-head" d="M159.2 263.0L149.2 268.0L159.2 273.0Z" />
    <text x="195.1" y="290.0" text-anchor="middle">s</text>
    <circle cx="241.0" cy="168.6" r="6.5" />
    <circle cx="149.2" cy="182.0" r="5" />
    <circle cx="194.4" cy="191.7" r="5" />
    <circle cx="184.8" cy="192.5" r="5" />
    <text x="253.0" y="190.6">w<tspan baseline-shift="sub" font-size="70%">0</tspan></text>
    <text x="149.2" y="168.0" text-anchor="middle">w<tspan baseline-shift="sub" font-size="70%">1</tspan></text>
    <text class="contour-label" x="185" y="28" text-anchor="middle">close to the minimum</text>
    <g clip-path="url(#newton-clip-380)">
    <path d="M388 252.0H722" />
    <path class="vector blue-vector" d="M387.0 235.3 L389.8 235.9 L392.6 236.4 L395.4 236.9 L398.2 237.4 L401.0 237.8 L403.8 238.2 L406.6 238.6 L409.4 238.9 L412.2 239.2 L415.0 239.5 L417.8 239.7 L420.6 239.9 L423.4 240.1 L426.2 240.2 L429.0 240.3 L431.8 240.3 L434.6 240.3 L437.4 240.3 L440.2 240.2 L443.0 240.1 L445.8 240.0 L448.6 239.8 L451.4 239.6 L454.2 239.4 L457.0 239.1 L459.8 238.8 L462.6 238.5 L465.4 238.1 L468.2 237.7 L471.0 237.2 L473.8 236.7 L476.6 236.2 L479.4 235.6 L482.2 235.0 L485.0 234.4 L487.8 233.7 L490.6 233.0 L493.4 232.3 L496.2 231.5 L499.0 230.7 L501.8 229.9 L504.6 229.0 L507.4 228.1 L510.2 227.1 L513.0 226.1 L515.8 225.1 L518.6 224.1 L521.4 223.0 L524.2 221.8 L527.0 220.7 L529.8 219.5 L532.6 218.2 L535.4 216.9 L538.2 215.6 L541.0 214.3 L543.8 212.9 L546.6 211.5 L549.4 210.0 L552.2 208.6 L555.0 207.0 L557.8 205.5 L560.6 203.9 L563.4 202.2 L566.2 200.6 L569.0 198.9 L571.8 197.1 L574.6 195.4 L577.4 193.6 L580.2 191.7 L583.0 189.8 L585.8 187.9 L588.6 186.0 L591.4 184.0 L594.2 181.9 L597.0 179.9 L599.8 177.8 L602.6 175.7 L605.4 173.5 L608.2 171.3 L611.0 169.1 L613.8 166.8 L616.6 164.5 L619.4 162.1 L622.2 159.8 L625.0 157.3 L627.8 154.9 L630.6 152.4 L633.4 149.9 L636.2 147.3 L639.0 144.7 L641.8 142.1 L644.6 139.4 L647.4 136.7 L650.2 134.0 L653.0 131.2 L655.8 128.4 L658.6 125.6 L661.4 122.7 L664.2 119.8 L667.0 116.8 L669.8 113.8 L672.6 110.8 L675.4 107.8 L678.2 104.7 L681.0 101.5 L683.8 98.4 L686.6 95.2 L689.4 91.9 L692.2 88.7 L695.0 85.4 L697.8 82.0 L700.6 78.6 L703.4 75.2 L706.2 71.8 L709.0 68.3 L711.8 64.8 L714.6 61.2 L717.4 57.6 L720.2 54.0 L723.0 50.3" stroke-dasharray="7 6" />
    <path class="constraint" style="stroke-width: 3.5px" d="M387.0 56.5 L389.8 59.6 L392.6 62.8 L395.4 65.9 L398.2 69.0 L401.0 72.1 L403.8 75.2 L406.6 78.3 L409.4 81.3 L412.2 84.4 L415.0 87.4 L417.8 90.5 L420.6 93.5 L423.4 96.5 L426.2 99.5 L429.0 102.5 L431.8 105.4 L434.6 108.4 L437.4 111.3 L440.2 114.2 L443.0 117.1 L445.8 120.0 L448.6 122.8 L451.4 125.7 L454.2 128.5 L457.0 131.3 L459.8 134.0 L462.6 136.7 L465.4 139.4 L468.2 142.1 L471.0 144.7 L473.8 147.3 L476.6 149.9 L479.4 152.4 L482.2 154.9 L485.0 157.3 L487.8 159.7 L490.6 162.0 L493.4 164.3 L496.2 166.5 L499.0 168.6 L501.8 170.7 L504.6 172.8 L507.4 174.7 L510.2 176.6 L513.0 178.4 L515.8 180.1 L518.6 181.7 L521.4 183.2 L524.2 184.6 L527.0 186.0 L529.8 187.2 L532.6 188.3 L535.4 189.2 L538.2 190.1 L541.0 190.8 L543.8 191.4 L546.6 191.9 L549.4 192.2 L552.2 192.4 L555.0 192.5 L557.8 192.4 L560.6 192.2 L563.4 191.9 L566.2 191.4 L569.0 190.8 L571.8 190.1 L574.6 189.2 L577.4 188.3 L580.2 187.2 L583.0 186.0 L585.8 184.6 L588.6 183.2 L591.4 181.7 L594.2 180.1 L597.0 178.4 L599.8 176.6 L602.6 174.7 L605.4 172.8 L608.2 170.7 L611.0 168.6 L613.8 166.5 L616.6 164.3 L619.4 162.0 L622.2 159.7 L625.0 157.3 L627.8 154.9 L630.6 152.4 L633.4 149.9 L636.2 147.3 L639.0 144.7 L641.8 142.1 L644.6 139.4 L647.4 136.7 L650.2 134.0 L653.0 131.3 L655.8 128.5 L658.6 125.7 L661.4 122.8 L664.2 120.0 L667.0 117.1 L669.8 114.2 L672.6 111.3 L675.4 108.4 L678.2 105.4 L681.0 102.5 L683.8 99.5 L686.6 96.5 L689.4 93.5 L692.2 90.5 L695.0 87.4 L697.8 84.4 L700.6 81.3 L703.4 78.3 L706.2 75.2 L709.0 72.1 L711.8 69.0 L714.6 65.9 L717.4 62.8 L720.2 59.6 L723.0 56.5" />
    </g>
    <path d="M434.0 240.3V252.0" stroke-dasharray="3 5" />
    <circle class="blue-vector-head" cx="434.0" cy="240.3" r="5" />
    <path class="vector" d="M639.0 268.0H440.0" />
    <path class="vector-head" d="M444.0 263.0L434.0 268.0L444.0 273.0Z" />
    <text x="536.5" y="290.0" text-anchor="middle">s</text>
    <circle cx="639.0" cy="144.7" r="6.5" />
    <circle cx="434.0" cy="107.8" r="5" />
    <text x="651.0" y="166.7">w<tspan baseline-shift="sub" font-size="70%">0</tspan></text>
    <text x="434.0" y="93.8" text-anchor="middle">w<tspan baseline-shift="sub" font-size="70%">1</tspan></text>
    <text class="contour-label" x="555" y="28" text-anchor="middle">farther away</text>
  </svg>
  <figcaption>Newton's method on the convex loss $\ell(w)=\sqrt{1+w^2}$, whose minimum is at $w=0$. Solid: the loss. Dashed: the parabola fitted at $w_0$, and the step $s$ jumps to its minimum. Left: from $w_0=0.8$ the next points are $-0.51$, $0.13$, $-0.002$. Right: from $w_0=1.2$ the parabola is wider than the loss, so the step overshoots to $-1.73$, then to $5.2$, then to $-137$.</figcaption>
</figure>

### In practice

The strategy is to do gradient descent for a while, and then use 2 or 3 Newton steps before you end. Gradient descent gets us close to the minimum, which is exactly where Newton's method is safe, and Newton's method then finishes quickly.

Newton's method also has another limit: cost. $H(\mathbf{w})$ is a $d\times d$ matrix, so it is expensive to compute and to invert when there are many features. A cheaper approximation is to compute only its diagonal entries and multiply the update by a small step size. That is a hybrid between Newton's method and gradient descent, where each dimension's step size is weighted by the inverse of its own curvature.
