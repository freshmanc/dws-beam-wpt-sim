# 预注册补充 H（v1）附录

- 日期：2026-12-31（内部时间，不是第三方时间戳）。在任何 85000–85039 种子运行之前冻结。本补充没有选参，这里只填检查结果和清单，不改规则。

## 1. 代码检查（只用 91000、91001）
```
┌────┬──────────────────────────────────────────────────────┬───────────┐
│ 号 │ 检查                                                 │ 结果      │
├────┼──────────────────────────────────────────────────────┼───────────┤
│ 1  │ 条件和参数对冻结原件                                 │ 16/16     │
│ 2  │ 基准：六个方法对 addendum_G 逐位相同                 │ 96/96     │
│ 3  │ 六种非理想条件：pdws、dws0 对冻结代码逐位相同        │ 192/192   │
│ 4  │ 四种规模：pdws、dws0 对冻结代码逐位相同              │ 32/32     │
│ 5  │ K=55、64：溢出矩阵记与不记逐位相同                   │ 12/12     │
│ 6  │ 占用样本对冻结代码                                   │ 12/12     │
│ 7  │ 预测量对冻结代码；打乱以后的事不变                   │ 各1289/1289│
│ 8  │ 四个对手：遮真值、打乱以后的事、没有越权，每个对手   │ 各 64/64  │
│ 9  │ 每次运行重放一致、守恒、能量一致；出错和超时         │ 780/780；0│
│ 10 │ 汇总脚本和种子保护自检                               │ 32/32     │
│ 11 │ 种子 85000–85039 是否用过                            │ 没有命中  │
└────┴──────────────────────────────────────────────────────┴───────────┘
```
- 第 10 条里有两项自检（“没有附录就拒绝”“版本不同就拒绝”）拒绝的原因不是要查的那个。独立评审在临时副本里补测，都正确拒绝；缺附录时启动脚本也实测拒绝过。
- 检查以后，.py 只改了 `H_run.py` 的 PREREG_SHA 一行。
- 冻结的 `run.py` 会把 pdws、dws0 在开发种子上的 J 写进日志，没有用来比较或改规则。

## 2. 估计时间
正式段约 8–10 h（8 进程）。

## 3. 机器可读清单
prereg_sha256: c3d9e43c5559e2935b33bddeaa77824895d2233ec5e56bb169b0e35d8080ba39
code_sha: a2a4f352f7ba
addendum_sha256: 192f722e3d86d720fa53ff348efb72fbeec34c0e5bf6981972b2625e519aa169 F_policies.py
addendum_sha256: 9c9f7b430c33ca1ff44e25d4cd4bf8299ca6c888e7ab82ad0d955acd28f0450f F_summ.py
addendum_sha256: c033d307e257c74726d20687e039f627c28bdb8ccc53e922a9b0b84387feca28 G_policies.py
addendum_sha256: bf412c47045d40dcfba250fb41970290db4cc324261fbc29d98b144f641f195f H_checks.py
addendum_sha256: 02df3b3dc048eed80bf369c1fb587c5f1fb6d0cad73c1206904504e41c1f5262 H_run.py
addendum_sha256: cfbca4f827cf4304ed36a156cd5a59e0b7334f8930bd18ea97fa591b89c81f81 H_selftest.py
addendum_sha256: 4cb34b61f6122ce066817e66224031cd89a38f7901e46a26023f7bd7997ed07a H_specs.py
addendum_sha256: b159905f2f29fece3f28f2e149a69f4a862186d51b0772a7273c23b0184c4638 H_summ.py
addendum_sha256: b71d5a8cf170415b15f21648463d869b076d2f498509cbb7903e249420804bab add_log.py
addendum_sha256: 4592ff0568116eea128adb1659b1e37ca2720b33420c17f3e34f727dabbd2876 add_policies.py
spec_sha256: 10fc790bc9b2fecbb60d4fe3876b0e1978c61a13494b237fd1fb67ad41de244f H_cond.json
spec_sha256: 382ecb564814129eed5183e821a8cb6ca72a4656c58e762a2e6c9fb2bb0a3253 H_scale.json
spec_sha256: 1bae10812c70336b8d4700ec326568e2c0114918951c13916353b289feec1343 REF_G.json
spec_sha256: 0a348a4158002c71f0d58263f4d4f95da565fda5ab7c50a0ee9c4cf0db275d91 REF_cond.json
spec_sha256: 68fccec1ab779c9bb781e86ddbff188b308c89c18114ddf0f5e89ff2a90003e2 REF_scale.json
spec_sha256: 184bfac06aa352f3ae5f6875e3124ba1ce6706e38338b8001c48cc358e3b8e05 REG_base.json
spec_sha256: fe007616ef7392e6eafa8e359b6278ea4af3feb46103b14b1866061816329d15 REG_cond.json
spec_sha256: 0711828665e63ca4ae79c6d4f572b179ab33d616e3eb33c975533c24185afdf3 REG_memo40.json
spec_sha256: 7664244ea0e4f1c7a5c977bdac6691c79b003b941f9c5c5f4613fdc4ddedb5de REG_scale.json
