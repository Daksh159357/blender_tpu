# Math used by blender_tpu

Everything here matches the code. $\xi_i$ are uniform random numbers in $[0,1)$.

## 1. What is solved
$$L_o(x,\omega_o)=L_e(x,\omega_o)+\int_{\Omega} f(\omega_i,\omega_o)\,L_i(x,\omega_i)\,(n\cdot\omega_i)\,d\omega_i$$

A pixel is the Monte Carlo mean of $N$ paths, with throughput $\beta_{k+1}=\beta_k\,\dfrac{f\cos\theta}{p(\omega_i)}$.

## 2. Camera (`camera.py`)
With half-angle tangents $t_x,t_y$ (the fit axis has $t=\text{sensor}/(2\,\text{focal})$) and shifts $s_x,s_y$:
$$x=\left(\tfrac{2(p_x+\xi_1)}{W}-1\right)t_x+s_x,\qquad y=\left(1-\tfrac{2(p_y+\xi_2)}{H}\right)t_y+s_y$$
Thin lens of radius $R$, focus distance $F$: origin $=R\sqrt{\xi_3}(\cos2\pi\xi_4,\ \sin2\pi\xi_4,\ 0)$, target $=F(x,y,-1)$.

## 3. Instancing
World matrix $[A\,|\,T]$. The ray moves into object space: $o'=A^{-1}(o-T)$, $d'=A^{-1}d$.
$d'$ is not normalised, so $t$ is the same in both spaces. Normals use $(A^{-1})^{\mathsf T}$.

## 4. Ray / box (`intersection.py`)
$t_{0,1}=(b_{min,max}-o)/d$, $t_{near}=\max(\max_a\min(t_0,t_1),0)$,
$t_{far}=\min(1.0000004\,\min_a\max(t_0,t_1),\ t_{hit})$. Hit if $t_{near}\le t_{far}$.

## 5. Ray / triangle (Moller-Trumbore)
Stored per triangle: $v_0$, $e_1=v_1-v_0$, $e_2=v_2-v_0$.
$$p=d\times e_2,\ \det=e_1\cdot p,\ s=o-v_0,\ q=s\times e_1$$
$$u=\frac{s\cdot p}{\det},\quad v=\frac{d\cdot q}{\det},\quad t=\frac{e_2\cdot q}{\det}$$
Hit if $u,v\ge0$, $u+v\le1$, $t>0$ (tolerance $10^{-6}$).

## 6. BVH
Surface area heuristic: choose the split minimising $A(L)\,n_L+A(R)\,n_R$.
Each node stores, for each of the 8 ray-sign octants, the next node on a hit and on a miss, ordered so
the near child is visited first. Traversal therefore needs no stack.

**Wide BVH (default, width 4).** Binary nodes are merged until each node has up to $W$ children (largest
surface area is opened first). One step tests all $W$ boxes at once, then pushes the hits on a fixed-size
stack, farthest first. An entry is skipped when $t_{near}>t_{hit}$. Stack size is at most
$\text{levels}\times(W-1)+2$.

## 7. Ray offset
$$p_{new}=p\pm 64\,\epsilon\,\max(\lVert p\rVert_\infty,\ \sigma)\,n_g,\qquad \epsilon=2^{-23}$$
$\sigma=\max\left(|A|(|v_0|+|e_1|+|e_2|)+|T|\right)$. The sign follows the outgoing direction.

## 8. Material (`material.py`)
$\alpha=\max(r^2,10^{-3})$, $F_0=f_0(1-m)+c\,m$, $f_0=\left(\tfrac{\eta-1}{\eta+1}\right)^2\cdot2\cdot\text{level}$.

$$D=\frac{\alpha^2}{\pi\,((n\cdot h)^2(\alpha^2-1)+1)^2},\qquad G_1(c)=\frac{2c}{c+\sqrt{\alpha^2+(1-\alpha^2)c^2}}$$
$$F=F_0+(1-F_0)(1-\omega_o\cdot h)^5$$
$$f=\frac{F\,D\,G_1(n\cdot\omega_o)\,G_1(n\cdot\omega_i)}{4\,(n\cdot\omega_o)(n\cdot\omega_i)}+\frac{(1-m)\,c\,(1-F)}{\pi}$$

Sampling picks GGX with probability $p_s=0.25+0.75m$ ($0$ if there is no specular), otherwise cosine.
GGX: $\cos\theta_h=\sqrt{\dfrac{1-\xi}{1+(\alpha^2-1)\xi}}$, $\omega_i=2(\omega_o\cdot h)h-\omega_o$.
$$p(\omega_i)=p_s\frac{D\,(n\cdot h)}{4\,(\omega_o\cdot h)}+(1-p_s)\frac{n\cdot\omega_i}{\pi}$$

## 9. Direct light (next-event estimation)
One of $n$ lights is picked uniformly and its result multiplied by $n$. $P$ = colour times power, $d$ = distance.

| Light | Incident term |
|---|---|
| Point | $P/(4\pi d^2)$ |
| Spot | point $\times\,s^2(3-2s)$, $s=\mathrm{clip}\frac{\cos\theta-\cos\theta_{outer}}{\cos\theta_{inner}-\cos\theta_{outer}}$ |
| Sun | $P$ (irradiance) |
| Area | $P\cos\theta_l/(\pi d^2)$, point sampled uniformly on the light |

These lights are not geometry, so no MIS weight is needed.

## 10. Russian roulette
From bounce `rr_start`: $q=\mathrm{clip}(\max\beta,\,0.05,\,0.95)$; survive if $\xi<q$, then $\beta\leftarrow\beta/q$.
The expected value is unchanged.

## 11. Accumulation and randomness
Kahan sum: $y=x-c,\ \ s'=s+y,\ \ c'=(s'-s)-y$.
Keys: `seed -> fold_in(sample) -> fold_in(pixel) -> split per bounce`, so results do not depend on chunking.

## 12. Textures
sRGB to linear: $c/12.92$ if $c\le0.04045$, else $((c+0.055)/1.055)^{2.4}$. Lookup is bilinear with repeat.
