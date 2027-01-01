"""命题/例子中的理论常数：用精确分数独立复算，并打印出来。"""
from fractions import Fraction as F
import math, re, os
n, es, ew, K = 4, F(2), F(9, 10), 5
Us = 1 - es / n; H = n / es + 1 / ew
lam_star = (es - ew) / (n * ew + es)
Jstar = 1 - 1 / H
print('U_s e_s =', Us * es, ' e_w<=U_s e_s:', ew <= Us * es)
print('lambda* =', lam_star, ' J* =', Jstar, float(Jstar))
for lam in (F(1, 2), F(1)):
    print(' gap at', lam, '=', (es / K) * max(lam - lam_star, 0), float((es / K) * (lam - lam_star)), ' J_D =', F(3, 5) + F(2, 5) * lam)
print(' (1-β)C >= (K+1)e_s-1 :', F(2, 5) * 300, '>=', (K + 1) * es - 1)
# V 阈值
g = F(17, 140)
V = 61
while not (F(2175, 10) / V + F(180103) / V**2 < g): V += 1
print('V0 (217.5/V+180103/V^2 < 17/140) =', V, ' C=30V=', 30 * V, 's =', 30 * V / 3600, 'h; V=10 余项 =', 217.5 / 10 + 180103 / 100)
# 比值族
for m in (2, 3, 4, 6):
    nn = m * m; e_s = F(m * m - m); e_w = F(m - 1); KK = nn + 1
    HH = nn / e_s + 1 / e_w; Js = 1 - 1 / HH; JD = 1  # λ=1: J_D = 1
    print(f' m={m}: J*={Js} ratio(λ=1)={JD/Js} (m+1)/2={F(m+1,2)} bound 1+sqrt(n)/2={1+math.sqrt(nn)/2:.3f}')
# 例 2
C = 300; b0 = F(6, 10) * C; eps = F(33, 10)
print('例2 需求/供给 =', float(3 / eps), ' 下界 2(D-b0)/eps-2C = ', float(2 / eps), 'D -', float(2 * b0 / eps + 2 * C))
print(' 4/35 =', float(F(4, 35)), ' 6171/70 =', float(F(6171, 70)), ' 0.8/7=', float(F(8, 70)))
D = 0
while not (2 * (D - b0) / eps - 2 * C > F(4, 35) * D + F(499, 2)): D += 1
print(' 整段严格更少的最小整数 D =', D)
