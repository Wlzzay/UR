"""
CKKS 最小可验证闭环测试。

模拟严格的 client/server 分离：
  CLIENT  持有 secret key，执行加密 + 解密 + 最终 sigmoid
  SERVER  只持有 public context（无 secret key），执行密态前向

密态前向（与 ServerRecheckHead 结构完全一致）：
  enc_embedding (32,)
    -> Linear(32->16)  : enc.mm(W1.T) + b1
    -> Square          : enc.square()
    -> Linear(16->1)   : enc.mm(W2.T) + b2
    -> recheck_logit (encrypted scalar)

通过标准：
  1. 无 API 错误；
  2. 相对误差 < 1e-3（CKKS 噪声约为量级的 1e-5 量级，取 1e-3 留安全余量）；
  3. 明文 sigmoid 与密态 sigmoid 方向一致（符号不变）。

CKKS 参数选择说明：
  poly_modulus_degree = 16384
  coeff_mod_bit_sizes = [60, 40, 40, 40, 60]  (共 240 bit，安全)
  global_scale = 2^40
  乘法深度预算（不含特殊素数）：
    层4 --mm(rescale)--> 层3 --square(rescale)--> 层2 --mm(rescale)--> 层1 → 解密
  共 3 个 rescale 步骤，恰好满足 Linear->Square->Linear 的深度需求。

注意事项：
  - public context 含 Galois keys，约 120 MB；生产场景应持久化缓存。
  - context 生成约 5-10 秒（一次性开销），加密/前向约 0.x 秒。
  - 后续接入项目时，context 应在应用启动时生成一次，不要每次推理都重建。
"""

from __future__ import annotations

import math
import time

import numpy as np
import tenseal as ts

# ─────────────────────────────────────────────
# CKKS 参数（全局共享）
# ─────────────────────────────────────────────
POLY_MOD_DEGREE = 16384
COEFF_MOD_BITS  = [60, 40, 40, 40, 60]   # 4 有效层 + 1 特殊素数
GLOBAL_SCALE    = 2**40
EMBED_DIM       = 32
HIDDEN          = 16


def _sep(title: str = "") -> None:
    print(f"\n{'─'*60}")
    if title:
        print(f"  {title}")
        print("─"*60)


# ─────────────────────────────────────────────────────────────
# CLIENT：建立 CKKS context，导出 private / public bytes
# ─────────────────────────────────────────────────────────────
def client_setup() -> tuple[bytes, bytes]:
    """
    生成 CKKS context，返回 (private_bytes, public_bytes)。
    private_bytes : 含 secret key，仅客户端持有
    public_bytes  : 不含 secret key，可发给服务器
    """
    t0 = time.time()
    ctx = ts.context(
        ts.SCHEME_TYPE.CKKS,
        POLY_MOD_DEGREE,
        coeff_mod_bit_sizes=COEFF_MOD_BITS,
    )
    ctx.global_scale = GLOBAL_SCALE
    ctx.generate_galois_keys()   # mm（矩阵乘）需要
    ctx.generate_relin_keys()    # square 后线性化需要
    elapsed = time.time() - t0

    private_bytes = ctx.serialize(save_secret_key=True)
    public_bytes  = ctx.serialize(save_secret_key=False)
    print(f"  context 生成耗时  : {elapsed:.2f}s")
    print(f"  private context  : {len(private_bytes):>12,} bytes  "
          f"has_secret_key={ts.context_from(private_bytes).has_secret_key()}")
    print(f"  public  context  : {len(public_bytes):>12,} bytes  "
          f"has_secret_key={ts.context_from(public_bytes).has_secret_key()}")
    return private_bytes, public_bytes


# ─────────────────────────────────────────────────────────────
# CLIENT：加密 embedding，返回密文 bytes
# ─────────────────────────────────────────────────────────────
def client_encrypt(private_bytes: bytes, embedding: np.ndarray) -> bytes:
    """
    客户端加密 32-d embedding，返回密文序列化 bytes。
    服务器只会收到这些 bytes，看不到明文。
    """
    assert embedding.shape == (EMBED_DIM,), \
        f"embedding 期望 ({EMBED_DIM},)，得到 {embedding.shape}"

    ctx = ts.context_from(private_bytes)
    enc = ts.ckks_vector(ctx, embedding.astype(np.float64).tolist())
    enc_bytes = enc.serialize()
    print(f"  密文大小         : {len(enc_bytes):>12,} bytes")
    return enc_bytes


# ─────────────────────────────────────────────────────────────
# SERVER：密态前向（Linear->Square->Linear）
# 服务器只持有 public_bytes，绝对无 secret key
# ─────────────────────────────────────────────────────────────
def server_forward(
    public_bytes: bytes,
    enc_bytes: bytes,
    W1: np.ndarray,   # (HIDDEN, EMBED_DIM)
    b1: np.ndarray,   # (HIDDEN,)
    W2: np.ndarray,   # (1, HIDDEN)
    b2: np.ndarray,   # (1,)
) -> bytes:
    """
    服务器端密态前向，返回加密后的 recheck_logit bytes。
    断言：server context 不含 secret key。
    """
    ctx = ts.context_from(public_bytes)
    assert not ctx.has_secret_key(), "服务器不应持有 secret key！"

    t0 = time.time()
    enc = ts.ckks_vector_from(ctx, enc_bytes)

    # Linear(32->16)：enc_x @ W1.T + b1
    enc_h1 = enc.mm(W1.T.tolist()) + b1.tolist()

    # Square：x^2，HE-friendly 激活，乘法深度 +1
    enc_sq = enc_h1.square()

    # Linear(16->1)：enc_sq @ W2.T + b2
    enc_logit = enc_sq.mm(W2.T.tolist()) + b2.tolist()

    result_bytes = enc_logit.serialize()
    elapsed = time.time() - t0
    print(f"  密态前向耗时     : {elapsed:.3f}s")
    print(f"  结果密文大小     : {len(result_bytes):>12,} bytes")
    return result_bytes


# ─────────────────────────────────────────────────────────────
# CLIENT：解密 logit，本地做 sigmoid
# ─────────────────────────────────────────────────────────────
def client_decrypt_and_sigmoid(private_bytes: bytes, result_bytes: bytes) -> tuple[float, float]:
    """
    客户端解密密态 logit，本地执行 sigmoid，返回 (recheck_logit, recheck_score)。
    sigmoid 不在服务器执行，符合 CKKS 设计约束。
    """
    ctx = ts.context_from(private_bytes)
    enc_result = ts.ckks_vector_from(ctx, result_bytes)
    recheck_logit = enc_result.decrypt()[0]
    recheck_score = 1.0 / (1.0 + math.exp(-recheck_logit))
    return recheck_logit, recheck_score


# ─────────────────────────────────────────────────────────────
# 明文参考前向（用于误差对比）
# ─────────────────────────────────────────────────────────────
def plaintext_forward(
    embedding: np.ndarray,
    W1: np.ndarray, b1: np.ndarray,
    W2: np.ndarray, b2: np.ndarray,
) -> tuple[float, float]:
    h1 = W1 @ embedding + b1          # (16,)
    sq = h1 ** 2                       # (16,) Square
    logit = float((W2 @ sq + b2)[0])  # scalar
    score = 1.0 / (1.0 + math.exp(-logit))
    return logit, score


# ─────────────────────────────────────────────────────────────
# 主测试入口
# ─────────────────────────────────────────────────────────────
def main() -> None:
    np.random.seed(0)

    # 随机 embedding（归一化，避免输出量级过大放大 CKKS 噪声）
    embedding = np.random.randn(EMBED_DIM).astype(np.float32)
    embedding = (embedding - embedding.mean()) / (embedding.std() + 1e-8)

    # 随机权重（模拟已训练的 ServerRecheckHead）
    W1 = (np.random.randn(HIDDEN, EMBED_DIM) * 0.1).astype(np.float64)
    b1 = (np.random.randn(HIDDEN)             * 0.1).astype(np.float64)
    W2 = (np.random.randn(1, HIDDEN)          * 0.1).astype(np.float64)
    b2 = (np.random.randn(1)                  * 0.1).astype(np.float64)

    # ── 步骤 1：CLIENT 建立 context ──────────────────────────────
    _sep("步骤 1 | CLIENT：建立 CKKS context")
    private_bytes, public_bytes = client_setup()

    # ── 步骤 2：CLIENT 加密 embedding ───────────────────────────
    _sep("步骤 2 | CLIENT：加密 embedding")
    enc_bytes = client_encrypt(private_bytes, embedding)

    # ── 步骤 3：SERVER 密态前向 ──────────────────────────────────
    _sep("步骤 3 | SERVER：密态 Linear->Square->Linear（无 secret key）")
    result_bytes = server_forward(public_bytes, enc_bytes, W1, b1, W2, b2)

    # ── 步骤 4：CLIENT 解密 + sigmoid ───────────────────────────
    _sep("步骤 4 | CLIENT：解密 + sigmoid（本地执行）")
    dec_logit, dec_score = client_decrypt_and_sigmoid(private_bytes, result_bytes)

    # ── 步骤 5：明文对比 ─────────────────────────────────────────
    _sep("步骤 5 | 明文 vs 密态对比")
    plain_logit, plain_score = plaintext_forward(embedding, W1, b1, W2, b2)

    abs_err = abs(plain_logit - dec_logit)
    rel_err = abs_err / (abs(plain_logit) + 1e-12)

    print(f"  plaintext_logit  = {plain_logit:+.8f}   sigmoid={plain_score:.6f}")
    print(f"  decrypted_logit  = {dec_logit:+.8f}   sigmoid={dec_score:.6f}")
    print(f"  abs_error        = {abs_err:.3e}")
    print(f"  rel_error        = {rel_err:.3e}")
    print(f"  sigmoid 方向一致 : {(plain_score > 0.5) == (dec_score > 0.5)}")

    _sep("结果")
    ok_err  = rel_err < 1e-3
    ok_sign = (plain_score > 0.5) == (dec_score > 0.5)
    if ok_err and ok_sign:
        print("  [PASS]  rel_error < 1e-3, sigmoid direction consistent")
    else:
        if not ok_err:
            print(f"  [FAIL]  rel_error too large: {rel_err:.3e}")
        if not ok_sign:
            print("  [FAIL]  sigmoid direction mismatch (threshold decision differs)")

    print()


if __name__ == "__main__":
    main()
