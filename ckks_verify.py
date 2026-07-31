"""
CKKS 真实接入验证脚本。

验证 A — 参数级
    加载已训练的 server_recheck_head checkpoint。
    同一个 32-d embedding（随机），分别跑：
      1. CKKSServer.plaintext_forward()  （明文，参考值）
      2. 完整 CKKS pipeline              （加密 -> 密态前向 -> 解密）
    输出 plaintext_logit / decrypted_logit / absolute_error。

验证 B — 项目级
    从本地模型（hmog_motion_binary.pt）取一个真实窗口的 embedding。
    走完整链路：local embedding -> encrypt -> server encrypted infer -> decrypt。
    输出 recheck_logit / recheck_score。

用法
----
    python ckks_verify.py \
        --local_ckpt  hmog_motion_binary_u000000.pt \
        --recheck_ckpt server_recheck_head_u000000.pt \
        --session_dir  <path/to/session>

    只跑验证 A（不需要真实数据）：
    python ckks_verify.py \
        --recheck_ckpt server_recheck_head_u000000.pt \
        --skip_proj_verify
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ckks_client import CKKSClient, reset_default_client
from ckks_server import CKKSServer

EMBED_DIM: int = 32   # 与 model.py 一致，避免顶层 import torch


# ─────────────────────────────────────────────────────────────────────
# 工具函数
# ─────────────────────────────────────────────────────────────────────

def _sep(title: str) -> None:
    print(f"\n{'='*60}\n  {title}\n{'='*60}")


def _run_ckks_pipeline(
    client: CKKSClient,
    server: CKKSServer,
    embedding: np.ndarray,
) -> float:
    """
    完整 CKKS 流程：encrypt -> server forward -> decrypt。
    返回解密后的 recheck_logit (float)。
    """
    enc_bytes    = client.encrypt(embedding)
    result_bytes = server.forward(client.public_bytes, enc_bytes)
    return client.decrypt_logit(result_bytes)


# ─────────────────────────────────────────────────────────────────────
# 验证 A：参数级（使用已训练 checkpoint，随机 embedding）
# ─────────────────────────────────────────────────────────────────────

def verify_A(recheck_ckpt: str | None) -> bool:
    _sep("验证 A: 参数级 — plaintext vs CKKS decrypted")

    # 随机、归一化 embedding（避免输出量级过大）
    rng = np.random.default_rng(seed=42)
    embedding = rng.standard_normal(EMBED_DIM).astype(np.float32)
    embedding = ((embedding - embedding.mean()) / (embedding.std() + 1e-8))

    # 建立独立 client（不用全局单例，测试独立性）
    client = CKKSClient()
    client.setup(verbose=True)

    server = CKKSServer(recheck_ckpt)

    # 明文前向
    plain_logit = server.plaintext_forward(embedding)

    # CKKS 密态前向
    dec_logit = _run_ckks_pipeline(client, server, embedding)

    abs_err = abs(plain_logit - dec_logit)
    rel_err = abs_err / (abs(plain_logit) + 1e-12)

    plain_score = client.sigmoid(plain_logit)
    dec_score   = client.sigmoid(dec_logit)

    print(f"\n  embedding[:4]     : {embedding[:4].tolist()}")
    print(f"  plaintext_logit   = {plain_logit:+.8f}   sigmoid={plain_score:.6f}")
    print(f"  decrypted_logit   = {dec_logit:+.8f}   sigmoid={dec_score:.6f}")
    print(f"  abs_error         = {abs_err:.3e}")
    print(f"  rel_error         = {rel_err:.3e}")
    print(f"  sigmoid direction : {'same' if (plain_score > 0.5) == (dec_score > 0.5) else 'DIFF'}")

    ok = rel_err < 1e-3 and (plain_score > 0.5) == (dec_score > 0.5)
    print(f"\n  [{'PASS' if ok else 'FAIL'}]  A")
    return ok


# ─────────────────────────────────────────────────────────────────────
# 验证 B：项目级（真实 embedding，完整链路）
# ─────────────────────────────────────────────────────────────────────

def verify_B(
    local_ckpt: str,
    recheck_ckpt: str | None,
    session_dir: str | None,
) -> bool:
    _sep("验证 B: 项目级 — 真实 embedding -> CKKS -> decrypt")

    # ── 加载本地模型，提取 embedding ──────────────────────────────────
    import torch  # 懒导入
    from infer_auth import load_model_from_ckpt
    from dataset import session_to_windows

    ckpt = torch.load(local_ckpt, map_location="cpu")
    window_ms  = float(ckpt.get("window_ms", 2000.0))
    step_ms    = float(ckpt.get("step_ms",   1000.0))
    fixed_len  = int(ckpt.get("fixed_len",   64))

    device = torch.device("cpu")
    model  = load_model_from_ckpt(ckpt, device)
    model.eval()

    if session_dir:
        windows = session_to_windows(
            Path(session_dir), window_ms, step_ms, fixed_len
        )
        if not windows:
            print("  [warn] session 无可用窗口，改用随机 window")
            windows = None
    else:
        windows = None

    if windows:
        w = windows[0]
        print(f"  session: {session_dir}")
        print(f"  windows found: {len(windows)}  using window[0]")
    else:
        rng = np.random.default_rng(seed=7)
        w = rng.standard_normal((6, fixed_len)).astype(np.float32)
        print(f"  session: (random fallback, fixed_len={fixed_len})")

    with torch.no_grad():
        x_t = torch.from_numpy(w.astype(np.float32)).unsqueeze(0)
        emb_t = model.embed(x_t)
        embedding = emb_t[0].cpu().numpy()  # (32,) float32

    print(f"  embedding shape : {embedding.shape}  "
          f"mean={embedding.mean():.4f}  std={embedding.std():.4f}")

    # ── CKKS 完整链路 ─────────────────────────────────────────────────
    # 重置全局单例，确保这里用的是同一个 client
    reset_default_client()
    client = CKKSClient()
    client.setup(verbose=True)
    server = CKKSServer(recheck_ckpt)

    dec_logit   = _run_ckks_pipeline(client, server, embedding)
    recheck_score = client.sigmoid(dec_logit)

    # 明文对比
    plain_logit  = server.plaintext_forward(embedding)
    plain_score  = client.sigmoid(plain_logit)

    abs_err = abs(plain_logit - dec_logit)
    rel_err = abs_err / (abs(plain_logit) + 1e-12)

    print(f"\n  plaintext  recheck_logit  = {plain_logit:+.8f}"
          f"  recheck_score = {plain_score:.6f}")
    print(f"  decrypted  recheck_logit  = {dec_logit:+.8f}"
          f"  recheck_score = {recheck_score:.6f}")
    print(f"  abs_error                 = {abs_err:.3e}")
    print(f"  rel_error                 = {rel_err:.3e}")

    ok = rel_err < 1e-3
    print(f"\n  [{'PASS' if ok else 'FAIL'}]  B")
    return ok


# ─────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="CKKS 真实接入验证（参数级 + 项目级）"
    )
    parser.add_argument(
        "--recheck_ckpt",
        type=str,
        default="",
        help="server_recheck_head_u000000.pt（空则随机初始化）",
    )
    parser.add_argument(
        "--local_ckpt",
        type=str,
        default="",
        help="hmog_motion_binary.pt（验证 B 所需，跳过 B 时可不填）",
    )
    parser.add_argument(
        "--session_dir",
        type=str,
        default="",
        help="HMOG session 目录（验证 B 所需，空则用随机窗口）",
    )
    parser.add_argument(
        "--skip_B",
        action="store_true",
        help="只跑验证 A，跳过验证 B（无本地模型时使用）",
    )
    args = parser.parse_args()

    recheck_ckpt = args.recheck_ckpt or None

    results: dict[str, bool] = {}

    # ── 验证 A ────────────────────────────────────────────────────────
    results["A"] = verify_A(recheck_ckpt)

    # ── 验证 B ────────────────────────────────────────────────────────
    if not args.skip_B:
        if not args.local_ckpt:
            print("\n[skip B] --local_ckpt not provided; use --skip_B to suppress")
        else:
            results["B"] = verify_B(
                args.local_ckpt,
                recheck_ckpt,
                args.session_dir or None,
            )

    # ── 汇总 ──────────────────────────────────────────────────────────
    _sep("汇总")
    all_pass = True
    for k, v in results.items():
        status = "PASS" if v else "FAIL"
        print(f"  验证 {k}: [{status}]")
        if not v:
            all_pass = False
    print()
    if all_pass:
        print("  All verifications PASSED.")
    else:
        print("  Some verifications FAILED. Check output above.")
    print()


if __name__ == "__main__":
    main()
