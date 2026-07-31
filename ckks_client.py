"""
CKKS 客户端。

职责（严格对应设计约定）
------------------------
- 持有 secret key（private context）
- 负责加密 embedding -> bytes
- 负责解密服务器返回的密文 logit -> float
- 本地执行 sigmoid（不在服务器端执行）
- 提供全局单例 get_default_client()，避免每次重建 context（~1s）

CKKS 参数
---------
poly_modulus_degree = 16384
coeff_mod_bit_sizes = [60, 40, 40, 40, 60]   # 240 bit，4 个有效层
global_scale        = 2^40
乘法深度预算：
  层4 --mm(rescale)--> 层3 --square(rescale)--> 层2 --mm(rescale)--> 层1 -> 解密
  恰好满足 Linear(32->16) -> Square -> Linear(16->1) 的 3-level 需求。
"""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np
import tenseal as ts

# ── CKKS 参数（与 ckks_roundtrip_test.py 保持完全一致）──────────────
POLY_MOD_DEGREE: int       = 16384
COEFF_MOD_BITS:  list[int] = [60, 40, 40, 40, 60]
GLOBAL_SCALE:    int       = 2**40
EMBED_DIM:       int       = 32


class CKKSClient:
    """
    客户端 CKKS 状态管理器。
    一个实例对应一套 context/密钥对，可在多次调用间复用。

    典型用法
    --------
    client = CKKSClient()
    client.setup()                       # 生成 context（约 1s）
    pub = client.public_bytes            # 给服务器
    enc = client.encrypt(embedding)      # 加密 embedding
    logit, score = client.decrypt_and_score(result_bytes)  # 解密 + sigmoid
    """

    def __init__(self) -> None:
        self._private_bytes: Optional[bytes] = None
        self._public_bytes:  Optional[bytes] = None
        self._setup_time: float = 0.0
        self._ctx_obj = None   # 缓存已反序列化的完整 context（含 secret key），避免每次 encrypt/decrypt 重建

    def setup(self, verbose: bool = False) -> None:
        """
        生成 CKKS context，缓存 private_bytes / public_bytes。
        后续 encrypt / decrypt 均从缓存中反序列化 context，不重复生成密钥。
        """
        t0 = time.time()
        ctx = ts.context(
            ts.SCHEME_TYPE.CKKS,
            POLY_MOD_DEGREE,
            coeff_mod_bit_sizes=COEFF_MOD_BITS,
        )
        ctx.global_scale = GLOBAL_SCALE
        ctx.generate_galois_keys()   # mm（矩阵乘 + 旋转）所需
        ctx.generate_relin_keys()    # square 重线性化所需
        self._setup_time = time.time() - t0

        self._private_bytes = ctx.serialize(save_secret_key=True)
        self._public_bytes  = ctx.serialize(save_secret_key=False)
        self._ctx_obj       = ctx   # 保留原始 context 对象供 encrypt/decrypt 复用

        if verbose:
            print(f"[CKKSClient] context setup: {self._setup_time:.2f}s")
            print(f"  private: {len(self._private_bytes):,} bytes")
            print(f"  public : {len(self._public_bytes):,} bytes")

    def _ensure_ready(self) -> None:
        if self._private_bytes is None:
            self.setup()

    @property
    def public_bytes(self) -> bytes:
        """
        返回不含 secret key 的 public context bytes。
        可安全地发给服务器——服务器只拿这一份。
        """
        self._ensure_ready()
        return self._public_bytes  # type: ignore[return-value]

    def encrypt(self, embedding: np.ndarray) -> bytes:
        """
        用 secret key 加密 (EMBED_DIM,) float32/64 embedding，返回密文 bytes。
        服务器收到这些 bytes 后无法获得明文 embedding。
        """
        self._ensure_ready()
        if embedding.ndim != 1 or embedding.shape[0] != EMBED_DIM:
            raise ValueError(
                f"embedding 期望形状 ({EMBED_DIM},)，实际 {embedding.shape}"
            )
        enc = ts.ckks_vector(self._ctx_obj, embedding.astype(np.float64).tolist())
        return enc.serialize()

    def decrypt_logit(self, result_bytes: bytes) -> float:
        """
        解密服务器返回的密文 logit（标量），返回明文 float。
        """
        self._ensure_ready()
        enc = ts.ckks_vector_from(self._ctx_obj, result_bytes)
        return float(enc.decrypt()[0])

    def decrypt_and_score(self, result_bytes: bytes) -> tuple[float, float]:
        """
        解密 logit 并在客户端本地执行 sigmoid。
        返回 (recheck_logit, recheck_score)。
        sigmoid 不在服务器执行，符合 CKKS 设计约束。
        """
        logit = self.decrypt_logit(result_bytes)
        score = self.sigmoid(logit)
        return logit, score

    @staticmethod
    def sigmoid(x: float) -> float:
        """客户端本地 sigmoid，recheck_score = sigmoid(recheck_logit)。"""
        return 1.0 / (1.0 + math.exp(-x))


# ── 全局单例（server_recheck.py 默认使用，避免重复建 context）──────────
_default_client: Optional[CKKSClient] = None


def get_default_client() -> CKKSClient:
    """
    返回全局共享的 CKKSClient 单例。
    第一次调用时触发 setup()（约 1s），之后直接复用缓存的 context。
    """
    global _default_client
    if _default_client is None:
        _default_client = CKKSClient()
        _default_client.setup()
    return _default_client


def reset_default_client() -> None:
    """
    重置全局单例（测试用）。
    正常业务逻辑不需要调用此函数。
    """
    global _default_client
    _default_client = None
