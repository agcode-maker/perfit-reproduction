# Week 1 teach-back 
Q1 — What is not touched by the intervention?

The intervention changes only directions inside the low-rank subspace represented by \(R^T\). Any component perpendicular to that subspace remains unchanged because the intervention adds a vector lying entirely inside the subspace.

Q2 — Why is uncentered effective rank 1?

The common collective shift is much stronger than the individual user variations. In the uncentered matrix, the first singular component captures most of the energy. When we remove the mean, the two individual variation directions become visible.

Q3 — What does rank 1 explaining 80% mean?

It means the first singular component explains at least 80% of the total squared-singular-value energy. It does not prove that personalization itself is one-dimensional. Comparing centered and uncentered SVD helps distinguish a dominant common shift from individual variation.

Q4 — Parameter calculation

For \(d=2048,r=8\):
\[
R=8(2048)=16,384
\]

\[
W=8(2048)=16,384
\]

\[
b=8
\]

\[
\text{Total}=32,776
\]

A full \(d\times d\) matrix has:
\[
2048^2=4,194,304
\]

So the intervention uses approximately 128 times fewer parameters, or 0.78125% of the full matrix parameter count.
