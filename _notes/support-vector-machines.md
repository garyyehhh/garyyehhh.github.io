---
title: "Classification algorithm: Support Vector Machines"
date: 2026-12-28
updated: 2026-12-28
course: "Cornell CS4780"
status: "Completed"
math: true
tags:
  - machine learning
  - classification
  - support vector machines
trail:
  - Machine Learning
  - Classification
  - Support Vector Machines
summary: "Out of all the hyperplanes that separate two classes, why the SVM picks the one with the maximum margin, how finding it becomes a simple minimization, and what to do when the data is not separable."
thinking_excerpt: "If one separating hyperplane exists, there are infinitely many. Which one do we want?"
---

This note assumes you already know the perceptron. I don't have a note on it yet, but the one thing we need from it is this: if the data can be separated by a hyperplane, the perceptron will find one that does. (I compare it briefly with naive Bayes in my [naive Bayes note]({{ '/notes/bayes-classifier-naive-bayes/' | relative_url }}#tying-it-together-naive-bayes-as-a-linear-classifier).)

For most of this note, we also assume that **the data is linearly separable**, so at least one such hyperplane exists. The section on soft constraints is about what to do when it isn't.

## Which hyperplane?

We have a group of positive points and a group of negative points, with labels $y_i\in\lbrace+1,-1\rbrace$, and we would like to find a hyperplane between the two:

$$
\mathcal{H}_{\mathbf{w},b}=\{\mathbf{x}:\mathbf{w}^\top\mathbf{x}+b=0\}
$$

Points with $\mathbf{w}^\top\mathbf{x}+b>0$ are on the positive side, and points with $\mathbf{w}^\top\mathbf{x}+b<0$ are on the negative side.

The perceptron finds us a hyperplane, but there is no guarantee which one. And if one exists, there are infinitely many: we can nudge it or tilt it by a tiny amount and it still separates the points. The perceptron stops at the first one that works.

The support vector machine (SVM) finds one very specific one.

## The margin

The idea here is that the best hyperplane is the one with the **maximum margin**, where the margin is the distance between the hyperplane and the closest point.

<figure class="concept-diagram sigmoid-diagram" id="margin-figure">
  <svg viewBox="0 0 740 296" role="img" aria-label="Two hyperplanes that separate the same points, one with a small margin and one with the maximum margin" aria-describedby="margin-desc">
    <desc id="margin-desc">The same plus and dot points twice. Left: a steep line separates the two classes but passes very close to one plus point, so the dashed margin lines on either side of it are close together. Right: the maximum-margin line runs through the middle of the gap. The dashed margin lines are much further apart, and touch two plus points on one side and a dot on the other.</desc>
    <path d="M24.0 276H337.2" />
    <path d="M30.0 282V48.8" />
    <path class="tangent-guide" d="M183.6 276.0L119.6 52.0" stroke-dasharray="6 6" />
    <path class="tangent-guide" d="M212.9 276.0L148.9 52.0" stroke-dasharray="6 6" />
    <path class="constraint" style="stroke-width: 3.5px" d="M198.2 276.0L134.2 52.0" />
    <path class="vector" style="stroke-width: 2.4px" d="M144.5 87.9L158.0 84.0" />
    <path class="vector blue-vector" d="M152.0 84.0h12M158.0 78.0v12" />
    <path class="vector blue-vector" d="M222.4 154.4h12M228.4 148.4v12" />
    <path class="vector blue-vector" d="M216.0 84.0h12M222.0 78.0v12" />
    <path class="vector blue-vector" d="M264.0 128.8h12M270.0 122.8v12" />
    <path class="vector blue-vector" d="M286.4 84.0h12M292.4 78.0v12" />
    <path class="vector blue-vector" d="M273.6 176.8h12M279.6 170.8v12" />
    <path class="vector blue-vector" d="M190.4 68.0h12M196.4 62.0v12" />
    <circle cx="126.0" cy="180.0" r="5.5" />
    <circle cx="62.0" cy="196.0" r="5.5" />
    <circle cx="94.0" cy="244.0" r="5.5" />
    <circle cx="78.0" cy="154.4" r="5.5" />
    <circle cx="145.2" cy="247.2" r="5.5" />
    <circle cx="55.6" cy="247.2" r="5.5" />
    <text x="183.6" y="26" text-anchor="middle">small margin</text>
    <path d="M404.0 276H717.2" />
    <path d="M410.0 282V48.8" />
    <path class="tangent-guide" d="M602.0 276.0L410.0 84.0" stroke-dasharray="6 6" />
    <path class="tangent-guide" d="M506.0 52.0L717.2 263.2" stroke-dasharray="6 6" />
    <path class="constraint" style="stroke-width: 3.5px" d="M666.0 276.0L442.0 52.0" />
    <path class="vector" style="stroke-width: 2.4px" d="M506.0 116.0L538.0 84.0" />
    <path class="vector" style="stroke-width: 2.4px" d="M576.4 186.4L608.4 154.4" />
    <path class="vector" style="stroke-width: 2.4px" d="M538.0 148.0L506.0 180.0" />
    <path class="vector blue-vector" d="M532.0 84.0h12M538.0 78.0v12" />
    <path class="vector blue-vector" d="M602.4 154.4h12M608.4 148.4v12" />
    <path class="vector blue-vector" d="M596.0 84.0h12M602.0 78.0v12" />
    <path class="vector blue-vector" d="M644.0 128.8h12M650.0 122.8v12" />
    <path class="vector blue-vector" d="M666.4 84.0h12M672.4 78.0v12" />
    <path class="vector blue-vector" d="M653.6 176.8h12M659.6 170.8v12" />
    <path class="vector blue-vector" d="M570.4 68.0h12M576.4 62.0v12" />
    <circle cx="506.0" cy="180.0" r="5.5" />
    <circle cx="442.0" cy="196.0" r="5.5" />
    <circle cx="474.0" cy="244.0" r="5.5" />
    <circle cx="458.0" cy="154.4" r="5.5" />
    <circle cx="525.2" cy="247.2" r="5.5" />
    <circle cx="435.6" cy="247.2" r="5.5" />
    <text x="563.6" y="26" text-anchor="middle">maximum margin</text>
  </svg>
  <figcaption>The same points, separated by two different hyperplanes (green). The short black segments go to the closest points, and the dashed lines mark the margin on either side. Left: the hyperplane separates the classes, but only just misses one of the pluses. Right: the maximum-margin hyperplane, with the closest points of both classes at the same distance.</figcaption>
</figure>

Both hyperplanes get every training point right. But on the left, a new positive point just slightly to the left of the closest one would already land on the wrong side. On the right, there is as much room as possible before that happens.

For the maximum-margin hyperplane, the margin is the same on both sides, for the positive and the negative class. Why? Suppose the closest positive point were nearer than the closest negative point. Then we could shift the hyperplane a little towards the negative side. The closest point is now further away, so the margin has grown, which means we didn't have the maximum margin to begin with. We can keep doing this until the two sides are equal.

Other separating hyperplanes don't have to be like this. The one on the left has a very different gap on each side.

## Distance from a point to the hyperplane

To maximize the margin, we first need to be able to calculate it. So how far is a point $\mathbf{x}$ from the hyperplane?

Let $\mathbf{x}_p$ be the point on the hyperplane closest to $\mathbf{x}$, and let $\mathbf{d}$ be the vector that takes us from $\mathbf{x}_p$ to $\mathbf{x}$. The distance we want is the length of $\mathbf{d}$.

<figure class="concept-diagram sigmoid-diagram" id="distance-figure">
  <svg viewBox="0 0 640 304" role="img" aria-label="Projecting a point onto the hyperplane" aria-describedby="distance-desc">
    <desc id="distance-desc">A slanted line is the hyperplane. The point x sits off to its upper right. The vector d runs from x p, the closest point on the hyperplane, to x, and meets the hyperplane at a right angle. Further down the hyperplane, the shorter vector w points in the same direction as d.</desc>
    <path class="constraint" style="stroke-width: 3.5px" d="M176.0 48.0L353.0 284.0" />
    <path class="tangent-guide" d="M240.4 112.2L248.2 122.6L237.8 130.4" />
    <path class="tangent-guide" d="M318.4 216.2L326.2 226.6L315.8 234.4" />
    <path class="vector blue-vector" d="M230.0 120.0L335.6 40.8" />
    <path class="blue-vector-head" d="M342.0 36.0L335.2 48.6L328.0 39.0Z" />
    <path class="vector" d="M308.0 224.0L357.6 186.8" />
    <path class="vector-head" d="M364.0 182.0L357.2 194.6L350.0 185.0Z" />
    <circle cx="230.0" cy="120.0" r="5.5" />
    <circle cx="350.0" cy="30.0" r="6.5" />
    <text x="366.0" y="36.0">x</text>
    <text x="214.0" y="130.0" text-anchor="end">x<tspan dy="6" style="font-size: 0.75em">p</tspan></text>
    <text class="glow-contour-label" x="302.0" y="99.0">d</text>
    <text x="374.0" y="188.0">w</text>
    <text class="constraint-label" x="367.0" y="282.0">hyperplane</text>
  </svg>
  <figcaption>The shortest way from the hyperplane to $\mathbf{x}$ leaves it at a right angle. Since $\mathbf{w}$ is also at a right angle to the hyperplane, $\mathbf{d}$ and $\mathbf{w}$ lie along the same direction.</figcaption>
</figure>

**Firstly, $\mathbf{d}$ is parallel to $\mathbf{w}$.** The shortest path from the hyperplane to a point leaves the hyperplane at a right angle. And $\mathbf{w}$ is also at a right angle to the hyperplane. To see this, take any two points $\mathbf{x}_1$ and $\mathbf{x}_2$ on it. Both satisfy the equation of the hyperplane, so subtracting one from the other cancels $b$:

$$
\begin{aligned}
(\mathbf{w}^\top\mathbf{x}_1+b)-(\mathbf{w}^\top\mathbf{x}_2+b)&=0
\\
\mathbf{w}^\top(\mathbf{x}_1-\mathbf{x}_2)&=0
\end{aligned}
$$

$\mathbf{x}_1-\mathbf{x}_2$ is a direction along the hyperplane, and its dot product with $\mathbf{w}$ is zero. So $\mathbf{w}$ is perpendicular to every direction along the hyperplane. Hence $\mathbf{d}$ is just $\mathbf{w}$ scaled by some number $\alpha$:

$$
\mathbf{d}=\alpha\mathbf{w}
$$

(This $\alpha$ has nothing to do with the step size in my gradient descent note.)

**Secondly, $\mathbf{x}_p$ is on the hyperplane.** To get to $\mathbf{x}_p$, we start at $\mathbf{x}$ and walk back along $\mathbf{d}$, so $\mathbf{x}_p=\mathbf{x}-\mathbf{d}$. Since it lies on the hyperplane, it has to satisfy the equation:

$$
\begin{aligned}
\mathbf{w}^\top\mathbf{x}_p+b&=0
\\
\mathbf{w}^\top(\mathbf{x}-\alpha\mathbf{w})+b&=0
\\
\mathbf{w}^\top\mathbf{x}+b&=\alpha\,\mathbf{w}^\top\mathbf{w}
\end{aligned}
$$

The only unknown is $\alpha$, so we solve for it:

$$
\alpha=\frac{\mathbf{w}^\top\mathbf{x}+b}{\mathbf{w}^\top\mathbf{w}}
$$

**Now we take the length of $\mathbf{d}$:**

$$
\begin{aligned}
\lVert\mathbf{d}\rVert_2
&=
\sqrt{\mathbf{d}^\top\mathbf{d}}
=
\sqrt{\alpha^2\,\mathbf{w}^\top\mathbf{w}}
\\
&=
\lvert\alpha\rvert\sqrt{\mathbf{w}^\top\mathbf{w}}
=
\frac{\lvert\mathbf{w}^\top\mathbf{x}+b\rvert}{\sqrt{\mathbf{w}^\top\mathbf{w}}}
\end{aligned}
$$

and since $\sqrt{\mathbf{w}^\top\mathbf{w}}$ is the length of $\mathbf{w}$:

$$
\boxed{
\lVert\mathbf{d}\rVert_2=\frac{\lvert\mathbf{w}^\top\mathbf{x}+b\rvert}{\lVert\mathbf{w}\rVert_2}
}
$$

The absolute value matters. $\alpha$ is negative when $\mathbf{x}$ is on the negative side, because then we have to walk against $\mathbf{w}$ to reach it. The sign tells us which side we are on, but a distance cannot be negative.

In my logistic and linear regression notes, $b$ was absorbed into $\mathbf{w}$. Here we have to keep it separate. $\lVert\mathbf{w}\rVert_2$ is the length of the vector perpendicular to the hyperplane, and including $b$ in it would give us the wrong distance.

### A small example

Take $\mathbf{w}=(3,4)$ and $b=-10$, so $\lVert\mathbf{w}\rVert_2=\sqrt{9+16}=5$. We have a positive point at $(4,2)$ and a negative point at $(0,0)$.

| Point | $\mathbf{w}^\top\mathbf{x}+b$ | Distance |
| --- | --- | --- |
| $(4,2)$ | $12+8-10=10$ | $10/5=2$ |
| $(0,0)$ | $0+0-10=-10$ | $10/5=2$ |

The signs are opposite, so the points are on opposite sides. Both are at distance 2.

So is this the maximum-margin hyperplane? The margin is the same on both sides, but no. Try $\mathbf{w}=(2,1)$ and $b=-5$ instead. Both points are now at distance $5/\sqrt{5}\approx2.24$, which is further. With only two points, this is the best we can do: the hyperplane cuts straight across the middle of the line joining them.

So being equal on both sides is something the best hyperplane must have, but it is not enough. Shifting the hyperplane makes the two sides equal. We also have to find the right tilt.

## The margin as a formula

The margin is the distance to the closest point, so we take the minimum over all the points in our data $D$:

$$
\gamma(\mathbf{w},b)=\min_{\mathbf{x}\in D}\frac{\lvert\mathbf{w}^\top\mathbf{x}+b\rvert}{\lVert\mathbf{w}\rVert_2}
$$

We want the $\mathbf{w}$ and $b$ that make this as large as possible. But maximizing $\gamma$ on its own goes wrong. The formula only asks how far away the closest point is, and not whether the points are on the correct side. So we could move the hyperplane really far away from all the points and get a gigantic margin, with both classes on the same side of it.

So we also require that the hyperplane separates the two classes. A point is on the correct side when $\mathbf{w}^\top\mathbf{x}_i+b$ has the same sign as its label $y_i$, or in other words, when their product is not negative:

$$
\boxed{
\begin{aligned}
&\max_{\mathbf{w},b}\ \gamma(\mathbf{w},b)
\\
&\text{such that}\ \ y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge0\ \ \forall i
\end{aligned}
}
$$

($\forall i$ means for every point $i$.) In words: out of all the hyperplanes that separate the data, find the one whose closest point is as far away as possible. (Strictly, $\ge0$ also allows a point to sit exactly on the hyperplane. But then the margin is 0, so that hyperplane never wins.)

## Simplifying the problem

This is now a constrained optimization problem: we maximize something, but only over the $\mathbf{w}$ and $b$ that satisfy the constraints. Written out in full, it has a minimum inside a maximum, which is awkward to work with. We can simplify it.

### Pulling out the length of w

$\lVert\mathbf{w}\rVert_2$ is not a function of $\mathbf{x}$. It is the same number for every point, so it doesn't affect which point is the closest, and we can pull it out of the minimum:

$$
\begin{aligned}
&\max_{\mathbf{w},b}\ \frac{1}{\lVert\mathbf{w}\rVert_2}\left[\min_{\mathbf{x}\in D}\lvert\mathbf{w}^\top\mathbf{x}+b\rvert\right]
\\
&\text{such that}\ \ y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge0\ \ \forall i
\end{aligned}
$$

### Choosing the scale

For a hyperplane, we can multiply $\mathbf{w}$ and $b$ by any positive constant $c$ and it doesn't really change anything. If $\mathbf{w}^\top\mathbf{x}+b=0$, then $c\,\mathbf{w}^\top\mathbf{x}+c\,b=0$ too, so exactly the same points are on the hyperplane. The margin doesn't change either, because $c$ appears on the top and the bottom and cancels:

$$
\begin{aligned}
\frac{\lvert c\,\mathbf{w}^\top\mathbf{x}+c\,b\rvert}{\lVert c\,\mathbf{w}\rVert_2}
&=
\frac{c\,\lvert\mathbf{w}^\top\mathbf{x}+b\rvert}{c\,\lVert\mathbf{w}\rVert_2}
\\
&=
\frac{\lvert\mathbf{w}^\top\mathbf{x}+b\rvert}{\lVert\mathbf{w}\rVert_2}
\end{aligned}
$$

So every hyperplane can be written in infinitely many ways, and we are free to pick whichever is the most convenient. We pick the scale where the closest point gives exactly 1:

$$
\min_{\mathbf{x}\in D}\lvert\mathbf{w}^\top\mathbf{x}+b\rvert=1
$$

Any separating hyperplane with a margin above 0 can be rescaled like this: work out $\lvert\mathbf{w}^\top\mathbf{x}+b\rvert$ for the closest point, and divide both $\mathbf{w}$ and $b$ by it. There is nothing special about the 1. It just makes the bracket disappear:

$$
\begin{aligned}
&\max_{\mathbf{w},b}\ \frac{1}{\lVert\mathbf{w}\rVert_2}
\\
&\text{such that}\ \ y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge0\ \ \forall i
\\
&\text{and}\ \ \min_i\,\lvert\mathbf{w}^\top\mathbf{x}_i+b\rvert=1
\end{aligned}
$$

The scale we chose has to come along as a constraint. Without it, we could make $\frac{1}{\lVert\mathbf{w}\rVert_2}$ as large as we like just by shrinking $\mathbf{w}$, without the hyperplane getting any better.

### From max to min

Making $\frac{1}{\lVert\mathbf{w}\rVert_2}$ as large as possible is the same as making $\lVert\mathbf{w}\rVert_2$ as small as possible. And since a length is never negative, squaring it doesn't change which $\mathbf{w}$ is the smallest. So we can minimize $\lVert\mathbf{w}\rVert_2^2=\mathbf{w}^\top\mathbf{w}$ instead, which gets rid of the square root:

$$
\begin{aligned}
&\min_{\mathbf{w},b}\ \mathbf{w}^\top\mathbf{w}
\\
&\text{such that}\ \ y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge0\ \ \forall i
\\
&\text{and}\ \ \min_i\,\lvert\mathbf{w}^\top\mathbf{x}_i+b\rvert=1
\end{aligned}
$$

## Two constraints become one

There is one last step. The two constraints can be replaced by a single one:

$$
\boxed{
\begin{aligned}
&\min_{\mathbf{w},b}\ \mathbf{w}^\top\mathbf{w}
\\
&\text{such that}\ \ y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge1\ \ \forall i
\end{aligned}
}
$$

How do we think about this intuitively? Let's call the two constraints from before the old ones, and this one the new one.

**The old constraints imply the new one.** If the closest point gives exactly 1, every other point gives at least 1. And every point is on the correct side, so $y_i(\mathbf{w}^\top\mathbf{x}_i+b)$ is positive and equal to $\lvert\mathbf{w}^\top\mathbf{x}_i+b\rvert$. So it is at least 1 for every point.

**The new constraint does not always imply the old ones.** It does put every point on the correct side. But it only says that every point gives *at least* 1. It would be perfectly happy if the closest point gave 2.5, and then the minimum is not 1.

**But at the optimum, it does.** Suppose the closest point gives 2.5. Then we have room to spare: divide $\mathbf{w}$ and $b$ by 2.5. The hyperplane stays where it is, the closest point now gives exactly 1, so the constraint still holds, and $\mathbf{w}^\top\mathbf{w}$ has become $2.5^2=6.25$ times smaller. So the $\mathbf{w}$ we had was not the minimum. The same argument works for any number above 1, so the only place the minimization can stop is where the closest point gives exactly 1.

So the minimization does the work for us. The constraint stops $\mathbf{w}$ from getting too small, the objective keeps it from being any larger than it has to be, and it ends up exactly where we wanted it. We never have to write "$=1$" ourselves.

<figure class="concept-diagram sigmoid-diagram" id="scale-figure">
  <svg viewBox="0 0 740 222" role="img" aria-label="The same hyperplane with three different scales of w" aria-describedby="scale-desc">
    <desc id="scale-desc">The same points and the same hyperplane three times, with dashed lines where w transpose x plus b equals plus and minus 1. Left: w is too large, so the dashed lines are close to the hyperplane and no point touches them. Middle: the dashed lines touch the closest points of both classes. Right: w is too small, so the dashed lines have moved past the closest points and some points are between them.</desc>
    <path d="M9.0 206H220.8" />
    <path d="M14.0 211V43.2" />
    <path class="tangent-guide" d="M172.4 206.0L14.0 47.6" stroke-dasharray="6 6" />
    <path class="tangent-guide" d="M207.6 206.0L44.8 43.2" stroke-dasharray="6 6" />
    <path class="constraint" style="stroke-width: 3.5px" d="M190.0 206.0L27.2 43.2" />
    <path class="vector blue-vector" d="M97.0 74.0h10M102.0 69.0v10" />
    <path class="vector blue-vector" d="M145.4 122.4h10M150.4 117.4v10" />
    <path class="vector blue-vector" d="M141.0 74.0h10M146.0 69.0v10" />
    <path class="vector blue-vector" d="M174.0 104.8h10M179.0 99.8v10" />
    <path class="vector blue-vector" d="M189.4 74.0h10M194.4 69.0v10" />
    <path class="vector blue-vector" d="M180.6 137.8h10M185.6 132.8v10" />
    <path class="vector blue-vector" d="M123.4 63.0h10M128.4 58.0v10" />
    <circle cx="80.0" cy="140.0" r="4.5" />
    <circle cx="36.0" cy="151.0" r="4.5" />
    <circle cx="58.0" cy="184.0" r="4.5" />
    <circle cx="47.0" cy="122.4" r="4.5" />
    <circle cx="93.2" cy="186.2" r="4.5" />
    <circle cx="31.6" cy="186.2" r="4.5" />
    <text x="117.4" y="24" text-anchor="middle">w too large</text>
    <path d="M261.0 206H472.8" />
    <path d="M266.0 211V43.2" />
    <path class="tangent-guide" d="M398.0 206.0L266.0 74.0" stroke-dasharray="6 6" />
    <path class="tangent-guide" d="M323.2 43.2L472.8 192.8" stroke-dasharray="6 6" />
    <path class="constraint" style="stroke-width: 3.5px" d="M442.0 206.0L279.2 43.2" />
    <path class="vector blue-vector" d="M349.0 74.0h10M354.0 69.0v10" />
    <path class="vector blue-vector" d="M397.4 122.4h10M402.4 117.4v10" />
    <path class="vector blue-vector" d="M393.0 74.0h10M398.0 69.0v10" />
    <path class="vector blue-vector" d="M426.0 104.8h10M431.0 99.8v10" />
    <path class="vector blue-vector" d="M441.4 74.0h10M446.4 69.0v10" />
    <path class="vector blue-vector" d="M432.6 137.8h10M437.6 132.8v10" />
    <path class="vector blue-vector" d="M375.4 63.0h10M380.4 58.0v10" />
    <circle cx="332.0" cy="140.0" r="4.5" />
    <circle cx="288.0" cy="151.0" r="4.5" />
    <circle cx="310.0" cy="184.0" r="4.5" />
    <circle cx="299.0" cy="122.4" r="4.5" />
    <circle cx="345.2" cy="186.2" r="4.5" />
    <circle cx="283.6" cy="186.2" r="4.5" />
    <text x="369.4" y="24" text-anchor="middle">just right</text>
    <path d="M513.0 206H724.8" />
    <path d="M518.0 211V43.2" />
    <path class="tangent-guide" d="M620.7 206.0L518.0 103.3" stroke-dasharray="6 6" />
    <path class="tangent-guide" d="M604.5 43.2L724.8 163.5" stroke-dasharray="6 6" />
    <path class="constraint" style="stroke-width: 3.5px" d="M694.0 206.0L531.2 43.2" />
    <path class="vector blue-vector" d="M601.0 74.0h10M606.0 69.0v10" />
    <path class="vector blue-vector" d="M649.4 122.4h10M654.4 117.4v10" />
    <path class="vector blue-vector" d="M645.0 74.0h10M650.0 69.0v10" />
    <path class="vector blue-vector" d="M678.0 104.8h10M683.0 99.8v10" />
    <path class="vector blue-vector" d="M693.4 74.0h10M698.4 69.0v10" />
    <path class="vector blue-vector" d="M684.6 137.8h10M689.6 132.8v10" />
    <path class="vector blue-vector" d="M627.4 63.0h10M632.4 58.0v10" />
    <circle cx="584.0" cy="140.0" r="4.5" />
    <circle cx="540.0" cy="151.0" r="4.5" />
    <circle cx="562.0" cy="184.0" r="4.5" />
    <circle cx="551.0" cy="122.4" r="4.5" />
    <circle cx="597.2" cy="186.2" r="4.5" />
    <circle cx="535.6" cy="186.2" r="4.5" />
    <text x="621.4" y="24" text-anchor="middle">w too small</text>
  </svg>
  <figcaption>The same maximum-margin hyperplane (green) with $\mathbf{w}$ and $b$ at three different scales. The dashed lines are where $\mathbf{w}^\top\mathbf{x}+b=\pm1$. Left: the closest points give 2.5, so the constraint holds but there is room to shrink $\mathbf{w}$. Middle: the closest points give exactly 1. Right: the closest points give 0.6, which breaks the constraint.</figcaption>
</figure>

We can also see this in the picture. The dashed lines are where $\mathbf{w}^\top\mathbf{x}+b$ equals $+1$ and $-1$, and each one is $\frac{1}{\lVert\mathbf{w}\rVert_2}$ away from the hyperplane. The constraint says that no point may be between them. Shrinking $\mathbf{w}$ pushes them apart, and minimizing $\mathbf{w}^\top\mathbf{w}$ means pushing them as far apart as we can. They have to stop when they hit the closest points.

Why is the new version better, if the answer is the same? Because the awkward part is gone. There is no absolute value and no minimum over the data any more. We have a parabola (a bowl) to minimize, and one simple linear constraint for each training point.

## Soft constraints

What if there is no solution to the optimization problem? This can easily happen, for example with low-dimensional data where no hyperplane separates the two classes. One negative point in the middle of the positive ones is enough. Then no $\mathbf{w}$ and $b$ can satisfy every constraint, and the SVM gives us nothing at all.

### Adding slack

We still want the constraints to be satisfied as much as possible, but we allow some violations. To do this, we give every point its own **slack variable** $\xi_i$, and subtract it from the 1:

$$
\begin{aligned}
&y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge1-\xi_i\ \ \forall i
\\
&\xi_i\ge0\ \ \forall i
\end{aligned}
$$

A point that cannot reach 1 now only has to reach $1-\xi_i$. So $\xi_i$ is how far point $i$ falls short:

| $y_i(\mathbf{w}^\top\mathbf{x}_i+b)$ | Slack | The point is |
| --- | --- | --- |
| 1 or more | $\xi_i=0$ | Far enough |
| 0 to 1 | $0<\xi_i\le1$ | Too close |
| Below 0 | $\xi_i>1$ | On the wrong side |

<figure class="concept-diagram sigmoid-diagram" id="slack-figure">
  <svg viewBox="0 0 640 296" role="img" aria-label="Two negative points that need slack" aria-describedby="slack-desc">
    <desc id="slack-desc">A hyperplane with a dashed line on either side. Two negative points are past their own dashed line. One is between the dashed line and the hyperplane, with a slack of 0.6. The other is among the positive points on the far side, with a slack of 2.85. A black segment joins each one to the dashed line on the negative side.</desc>
    <path d="M142 276H496" />
    <path d="M150 284V20" />
    <path class="tangent-guide" d="M366.0 276.0L150.0 60.0" stroke-dasharray="6 6" />
    <path class="tangent-guide" d="M254.4 20.4L488.4 254.4" stroke-dasharray="6 6" />
    <path class="constraint" style="stroke-width: 3.5px" d="M438.0 276.0L182.4 20.4" />
    <path class="vector" style="stroke-width: 2.4px" d="M330.0 240.0L351.6 218.4" />
    <path class="vector" style="stroke-width: 2.4px" d="M285.0 195.0L387.6 92.4" />
    <path class="vector blue-vector" d="M288.0 60.0h12M294.0 54.0v12" />
    <path class="vector blue-vector" d="M367.2 139.2h12M373.2 133.2v12" />
    <path class="vector blue-vector" d="M360.0 60.0h12M366.0 54.0v12" />
    <path class="vector blue-vector" d="M414.0 110.4h12M420.0 104.4v12" />
    <path class="vector blue-vector" d="M439.2 60.0h12M445.2 54.0v12" />
    <path class="vector blue-vector" d="M424.8 164.4h12M430.8 158.4v12" />
    <path class="vector blue-vector" d="M331.2 42.0h12M337.2 36.0v12" />
    <circle cx="258.0" cy="168.0" r="5.5" />
    <circle cx="186.0" cy="186.0" r="5.5" />
    <circle cx="222.0" cy="240.0" r="5.5" />
    <circle cx="204.0" cy="139.2" r="5.5" />
    <circle cx="279.6" cy="243.6" r="5.5" />
    <circle cx="178.8" cy="243.6" r="5.5" />
    <circle cx="351.6" cy="218.4" r="5.5" />
    <circle cx="387.6" cy="92.4" r="5.5" />
  </svg>
  <figcaption>The slack that two misplaced negative points (dots) need for this hyperplane. The black segments show how far each one is past its own dashed line. The lower one is on the correct side but too close, with $\xi_i=0.6$. The one among the pluses is on the wrong side, with $\xi_i=2.85$. Every other point has $\xi_i=0$.</figcaption>
</figure>

### Paying for the slack

With enough slack, any hyperplane satisfies the constraints, even a terrible one. So the slack cannot be free. Obviously, we want to subtract as little as possible, so in addition to minimizing $\mathbf{w}^\top\mathbf{w}$, we also minimize the total slack:

$$
\boxed{
\begin{aligned}
&\min_{\mathbf{w},b,\xi}\ \mathbf{w}^\top\mathbf{w}+C\sum_{i=1}^{n}\xi_i
\\
&\text{such that}\ \ y_i(\mathbf{w}^\top\mathbf{x}_i+b)\ge1-\xi_i\ \ \forall i
\\
&\text{and}\ \ \xi_i\ge0\ \ \forall i
\end{aligned}
}
$$

The two parts pull against each other. A small $\mathbf{w}^\top\mathbf{w}$ means a wide margin (which is now the distance to the dashed lines, since points are allowed to be closer than that), but a wider margin leaves more points inside it or on the wrong side, and they all need slack. $C$ decides which one we care about more.

<details class="math-detour">
  <summary><span>What $C$ is telling us</span></summary>
  <div class="math-detour-content" markdown="1">

If $C$ is very large, the SVM becomes very strict and tries to get every point on the right side. If $C$ is very small, it becomes loose, and may sacrifice some points to get a smaller $\mathbf{w}^\top\mathbf{w}$.

This confused me at first. If $C$ is large, doesn't that mean we are subtracting more, so the SVM should be *less* strict?

But $C$ is not in the constraint. What we subtract is $\xi_i$. $C$ only appears in the objective, as the **price** of each unit of slack. We set the price first, and the SVM then decides how much slack to use. So if $C$ is high, we have to use little slack, or else the objective will be large. If $C$ is low, slack is cheap, and we can be forgiving to a few points.

Let's see this with numbers. Take the same points as before, and add one stray negative point close to the positive ones. The data is still separable, but only just. Here are two hyperplanes we could choose:

- **Strict:** squeeze between the stray point and the positive points. No slack is needed, but the margin is tiny, so $\mathbf{w}^\top\mathbf{w}=12.5$.
- **Loose:** keep the old hyperplane and let the stray point be on the wrong side. Here $\mathbf{w}^\top\mathbf{w}=0.5$, and the stray point needs a slack of $1.6$.

The total cost, $\mathbf{w}^\top\mathbf{w}+C\sum_i\xi_i$, depends on the price:

| | Strict | Loose |
| --- | --- | --- |
| $C=1$ | $12.5$ | $0.5+1.6=2.1$ |
| $C=100$ | $12.5$ | $0.5+160=160.5$ |

With $C=1$, the loose one is much cheaper. With $C=100$, that same slack of $1.6$ costs $160$, so it is worth accepting a tiny margin to avoid it.

<figure class="concept-diagram sigmoid-diagram" id="c-figure">
  <svg viewBox="0 0 740 296" role="img" aria-label="The SVM solution for a small and a large C" aria-describedby="c-desc">
    <desc id="c-desc">The same points twice, with one stray negative point close to the positive ones. Left, C equals 1: a wide margin, with the stray point on the wrong side of the hyperplane and a segment showing its slack. Right, C equals 100: the hyperplane squeezes between the stray point and the positive points, with a very narrow margin and no slack.</desc>
    <path d="M24.0 276H337.2" />
    <path d="M30.0 282V48.8" />
    <path class="tangent-guide" d="M222.0 276.0L30.0 84.0" stroke-dasharray="6 6" />
    <path class="tangent-guide" d="M126.0 52.0L337.2 263.2" stroke-dasharray="6 6" />
    <path class="constraint" style="stroke-width: 3.5px" d="M286.0 276.0L62.0 52.0" />
    <path class="vector" style="stroke-width: 2.4px" d="M126.0 180.0L177.2 128.8" />
    <path class="vector blue-vector" d="M152.0 84.0h12M158.0 78.0v12" />
    <path class="vector blue-vector" d="M222.4 154.4h12M228.4 148.4v12" />
    <path class="vector blue-vector" d="M216.0 84.0h12M222.0 78.0v12" />
    <path class="vector blue-vector" d="M264.0 128.8h12M270.0 122.8v12" />
    <path class="vector blue-vector" d="M286.4 84.0h12M292.4 78.0v12" />
    <path class="vector blue-vector" d="M273.6 176.8h12M279.6 170.8v12" />
    <path class="vector blue-vector" d="M190.4 68.0h12M196.4 62.0v12" />
    <circle cx="126.0" cy="180.0" r="5.5" />
    <circle cx="62.0" cy="196.0" r="5.5" />
    <circle cx="94.0" cy="244.0" r="5.5" />
    <circle cx="78.0" cy="154.4" r="5.5" />
    <circle cx="145.2" cy="247.2" r="5.5" />
    <circle cx="55.6" cy="247.2" r="5.5" />
    <circle cx="177.2" cy="128.8" r="5.5" />
    <text x="183.6" y="26" text-anchor="middle">C = 1 (loose)</text>
    <path d="M404.0 276H717.2" />
    <path d="M410.0 282V48.8" />
    <path class="tangent-guide" d="M704.4 276.0L480.4 52.0" stroke-dasharray="6 6" />
    <path class="tangent-guide" d="M506.0 52.0L717.2 263.2" stroke-dasharray="6 6" />
    <path class="constraint" style="stroke-width: 3.5px" d="M717.2 276.0L493.2 52.0" />
    <path class="vector blue-vector" d="M532.0 84.0h12M538.0 78.0v12" />
    <path class="vector blue-vector" d="M602.4 154.4h12M608.4 148.4v12" />
    <path class="vector blue-vector" d="M596.0 84.0h12M602.0 78.0v12" />
    <path class="vector blue-vector" d="M644.0 128.8h12M650.0 122.8v12" />
    <path class="vector blue-vector" d="M666.4 84.0h12M672.4 78.0v12" />
    <path class="vector blue-vector" d="M653.6 176.8h12M659.6 170.8v12" />
    <path class="vector blue-vector" d="M570.4 68.0h12M576.4 62.0v12" />
    <circle cx="506.0" cy="180.0" r="5.5" />
    <circle cx="442.0" cy="196.0" r="5.5" />
    <circle cx="474.0" cy="244.0" r="5.5" />
    <circle cx="458.0" cy="154.4" r="5.5" />
    <circle cx="525.2" cy="247.2" r="5.5" />
    <circle cx="435.6" cy="247.2" r="5.5" />
    <circle cx="557.2" cy="128.8" r="5.5" />
    <text x="563.6" y="26" text-anchor="middle">C = 100 (strict)</text>
  </svg>
  <figcaption>The best hyperplane for each $C$, with one stray negative point close to the pluses. Left: slack is cheap, so the SVM sacrifices the stray point (the black segment is its slack) and keeps a wide margin. Right: slack is expensive, so it squeezes past the stray point and ends up with a tiny margin.</figcaption>
</figure>

So a larger $C$ is not automatically better. The strict hyperplane gets every training point right, but one stray point has decided where it goes, and new points could easily land on the wrong side of it.

It also helps to compare this with ridge regression in my [linear regression note]({{ '/notes/linear-regression/' | relative_url }}). There, $\lambda$ multiplied the penalty on $\mathbf{w}$. Here, $C$ multiplies the other part, the mistakes. So they work in opposite directions: a large $C$ is like a small $\lambda$. Both listen more to the training data, and care less about keeping $\mathbf{w}$ small.

  </div>
</details>

<details class="math-detour">
  <summary><span>Choosing $C$</span></summary>
  <div class="math-detour-content" markdown="1">

$C$ is what we call a **hyperparameter**. It is not something the algorithm learns, like $\mathbf{w}$ and $b$. It is something we set, and it is where we put in our intuition about the data. If we think a few points are just noise, we can choose a smaller $C$, so that they don't decide where the hyperplane goes.

We can't choose $C$ by looking at the training error, because that would favour a large $C$, which tries the hardest to get every training point right. So what is done in practice is:

1. Split the data into a training set and a holdout set (also called a validation set).
2. Train on the training set several times, each time with a different value of $C$.
3. Look at the error of each one on the validation set, and pick the $C$ with the lowest error.
4. Retrain with that $C$ on the union of the two sets.

Why retrain? We only held out the validation set so that we could choose $C$. Once that is done, there is no reason to leave those points unused. So we put the two sets back together, keep the $C$ we picked, and train one last time to get the final $\mathbf{w}$ and $b$ from all the data.

  </div>
</details>

## The hinge loss

Lastly, we can rewrite the problem so that it looks like the loss functions from my earlier notes.

Take any $\mathbf{w}$ and $b$, and write $z_i=y_i(\mathbf{w}^\top\mathbf{x}_i+b)$ for what point $i$ gives. How much slack does each point use? We are minimizing the slack, so it is always the smallest amount the constraints allow. If $z_i$ is already 1 or more, the constraint is naturally satisfied and it needs no slack. Otherwise, it needs exactly the amount it falls short by:

$$
\xi_i=
\begin{cases}
1-z_i & \text{if }z_i<1
\\
0 & \text{if }z_i\ge1
\end{cases}
$$

We can write both cases in one line:

$$
\xi_i=\max(1-z_i,\ 0)
$$

Now we put this into the objective, in place of $\xi_i$, and write $z_i$ out in full:

$$
\boxed{
\begin{aligned}
&\min_{\mathbf{w},b}\ \underbrace{\mathbf{w}^\top\mathbf{w}}_{\text{L2 regularizer}}
\\
&+C\sum_{i=1}^{n}\underbrace{\max\big(1-y_i(\mathbf{w}^\top\mathbf{x}_i+b),\ 0\big)}_{\text{hinge loss}}
\end{aligned}
}
$$

<details class="math-detour">
  <summary><span>Why is this called unconstrained?</span></summary>
  <div class="math-detour-content" markdown="1">

Because there is no "such that" any more. Before, we could not try just any $\mathbf{w}$, $b$ and $\xi_i$. We had to check that they satisfied the constraints, and if they didn't, they were not allowed. Now the slack is calculated from $\mathbf{w}$ and $b$, so the constraints are always satisfied automatically. We can plug in any $\mathbf{w}$ and $b$ we like and get a cost.

The constraints haven't really disappeared. They have moved into the objective. Falling short of 1 used to be something we had to make room for with slack, and now it simply adds to the loss.

  </div>
</details>

### Hinge loss and logistic loss

There are no constraints left, so we can optimize $\mathbf{w}$ and $b$ with gradient descent, just like logistic regression. (The hinge loss has a corner at 1, where the gradient is not defined. In practice we just use the slope from one of the two sides.)

The problem also has the same shape as the MAP version in my [logistic regression note]({{ '/notes/logistic-regression/' | relative_url }}): a loss for each point, plus a penalty on $\mathbf{w}^\top\mathbf{w}$. The main difference is the loss. For a point with $z=y(\mathbf{w}^\top\mathbf{x}+b)$, logistic regression uses $\log(1+e^{-z})$, and the SVM uses $\max(1-z,0)$.

<figure class="concept-diagram sigmoid-diagram" id="hinge-figure">
  <svg viewBox="0 0 640 306" role="img" aria-label="The hinge loss and the logistic loss" aria-describedby="hinge-desc">
    <desc id="hinge-desc">Both losses against z. The hinge loss is a straight line that falls until z equals 1 and is exactly zero from there on. The logistic loss is a smooth curve that falls in a similar way, but only approaches zero.</desc>
    <path d="M36 252H604" />
    <path d="M300 260V24" />
    <path class="vector blue-vector" d="M44.0 83.5 L52.0 88.5 L60.0 93.5 L68.0 98.4 L76.0 103.3 L84.0 108.2 L92.0 113.1 L100.0 117.9 L108.0 122.7 L116.0 127.4 L124.0 132.1 L132.0 136.8 L140.0 141.4 L148.0 146.0 L156.0 150.4 L164.0 154.9 L172.0 159.2 L180.0 163.5 L188.0 167.7 L196.0 171.9 L204.0 175.9 L212.0 179.9 L220.0 183.7 L228.0 187.5 L236.0 191.1 L244.0 194.6 L252.0 198.1 L260.0 201.3 L268.0 204.5 L276.0 207.6 L284.0 210.5 L292.0 213.3 L300.0 216.0 L308.0 218.5 L316.0 220.9 L324.0 223.2 L332.0 225.3 L340.0 227.3 L348.0 229.3 L356.0 231.0 L364.0 232.7 L372.0 234.3 L380.0 235.7 L388.0 237.1 L396.0 238.3 L404.0 239.5 L412.0 240.5 L420.0 241.5 L428.0 242.4 L436.0 243.3 L444.0 244.0 L452.0 244.8 L460.0 245.4 L468.0 246.0 L476.0 246.5 L484.0 247.0 L492.0 247.5 L500.0 247.9 L508.0 248.3 L516.0 248.6 L524.0 248.9 L532.0 249.2 L540.0 249.5 L548.0 249.7 L556.0 249.9 L564.0 250.1 L572.0 250.3 L580.0 250.5 L588.0 250.6" />
    <path class="constraint" style="stroke-width: 3.5px" d="M44.0 33.6L380.0 252.0H588.0" />
    <text class="contour-label" x="300" y="286" text-anchor="middle">0</text>
    <text class="contour-label" x="380" y="286" text-anchor="middle">1</text>
    <text class="contour-label" x="600" y="286" text-anchor="end">z</text>
    <text class="constraint-label" x="190" y="60">hinge</text>
    <text class="glow-contour-label" x="150" y="206" text-anchor="end">logistic</text>
  </svg>
  <figcaption>The loss for one point against $z=y(\mathbf{w}^\top\mathbf{x}+b)$. The hinge loss (green) is exactly 0 from $z=1$ onwards. The logistic loss (blue) keeps getting smaller but never reaches 0.</figcaption>
</figure>

Both charge more the further a point is on the wrong side. But the logistic loss never quite reaches 0, so every point always has a small say. The hinge loss is exactly 0 once a point gives 1 or more. The SVM doesn't care how far beyond the margin a point is, only that it is beyond it.
