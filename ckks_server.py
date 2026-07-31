"""
CKKS 服务器端。

职责（严格对应设计约定）
------------------------
- 不持有 secret key（每次 forward 均断言 public context 无 secret key）
- 只执行：线性层（mm + add）、平方激活（square）
- 不执行：ReLU / sigmoid / max pooling / 任何非多项式操作
- 接收密文 embedding bytes，返回密文 logit bytes

密态前向结构（与 ServerRecheckHead 完全一致）
--------------------------------------------
  enc_embedding (32,)
    -> Linear(32->16) : enc.mm(W1.T) + b1
    -> Square         : enc.square()
    -> Linear(16->1)  : enc.mm(W2.T) + b2
    -> enc_logit (scalar CKKSVector)

权重加载
--------
从 server_recheck_head.pt 中提取 fc1/fc2 的 weight 和 bias，
转为 numpy float64 后直接参与明文–密文混合运算（仅权重是明文，embedding 是密文）。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import numpy as np
import tenseal as ts

EMBED_DIM: int = 32   # 与 model.py 保持一致，避免顶层 import torch


HIDDEN: int = 16   # ServerRecheckHead hidden size，与训练时一致


def _extract_weights(
    ckpt_path: Optional[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    从 checkpoint 提取 W1/b1/W2/b2。
    ckpt_path=None 或文件不存在 -> 随机初始化（仅演示，无判别能力）。

    返回
    ----
    W1 : (HIDDEN, EMBED_DIM)  fc1.weight
    b1 : (HIDDEN,)            fc1.bias
    W2 : (1, HIDDEN)          fc2.weight
    b2 : (1,)                 fc2.bias
    """
    if ckpt_path and Path(ckpt_path).is_file():
        import torch  # 懒导入：仅在加载 checkpoint 时触发
        raw = torch.load(ckpt_path, map_location="cpu")
        sd  = raw.get("state_dict", raw)
        W1 = sd["fc1.weight"].numpy().astype(np.float64)   # (HIDDEN, EMBED_DIM)
        b1 = sd["fc1.bias"].numpy().astype(np.float64)     # (HIDDEN,)
        W2 = sd["fc2.weight"].numpy().astype(np.float64)   # (1, HIDDEN)
        b2 = sd["fc2.bias"].numpy().astype(np.float64)     # (1,)
    else:
        rng = np.random.default_rng(seed=0)
        W1 = (rng.standard_normal((HIDDEN, EMBED_DIM)) * 0.1).astype(np.float64)
        b1 = (rng.standard_normal(HIDDEN)               * 0.1).astype(np.float64)
        W2 = (rng.standard_normal((1, HIDDEN))          * 0.1).astype(np.float64)
        b2 = (rng.standard_normal(1)                    * 0.1).astype(np.float64)
    return W1, b1, W2, b2


class CKKSServer:
    """
    服务器端 CKKS 推理器。
    加载一次权重，可被多次 forward 调用复用（权重不变）。

    安全约束
    --------
    - 实例化和 forward 均不接触 secret key
    - forward 内部断言 public context has_secret_key() == False
    """

    def __init__(self, ckpt_path: Optional[str] = None) -> None:
        self.W1, self.b1, self.W2, self.b2 = _extract_weights(ckpt_path)
        self._cached_ctx = None   # 缓存已反序列化的 public context，避免每次 forward 重建

    def forward(self, public_bytes: bytes, enc_bytes: bytes) -> bytes:
        """
        密态前向：Linear(32->16) -> Square -> Linear(16->1)。

        参数
        ----
        public_bytes : 不含 secret key 的 CKKS context bytes
        enc_bytes    : 密文 embedding bytes（由客户端加密）

        返回
        ----
        密文 logit bytes（标量，客户端解密后得到 recheck_logit）
        """
        if self._cached_ctx is None:
            ctx = ts.context_from(public_bytes)
            # ── 安全断言：服务器绝不持有 secret key（仅首次建立时验证）──
            if ctx.has_secret_key():
                raise RuntimeError(
                    "[CKKSServer] public context 含有 secret key，拒绝执行。"
                    "请仅传入 public context bytes（save_secret_key=False）。"
                )
            self._cached_ctx = ctx

        t0  = time.time()
        enc = ts.ckks_vector_from(self._cached_ctx, enc_bytes)  # (32,) 密文

        # Linear(32->16): enc @ W1.T + b1
        enc_h1    = enc.mm(self.W1.T.tolist()) + self.b1.tolist()

        # Square: x^2，HE-friendly 激活，乘法深度 +1
        enc_sq    = enc_h1.square()

        # Linear(16->1): enc_sq @ W2.T + b2
        enc_logit = enc_sq.mm(self.W2.T.tolist()) + self.b2.tolist()

        result_bytes = enc_logit.serialize()
        elapsed = time.time() - t0

        print(f"[CKKSServer] forward: {elapsed:.3f}s  "
              f"result={len(result_bytes):,} bytes")
        return result_bytes

    def plaintext_forward(self, embedding: np.ndarray) -> float:
        """
        明文参考前向（仅用于验证误差，生产中不使用）。
        输入 (EMBED_DIM,) float64，返回 recheck_logit float。
        """
        h1    = self.W1 @ embedding.astype(np.float64) + self.b1
        sq    = h1 ** 2
        logit = float((self.W2 @ sq + self.b2)[0])
        return logit
