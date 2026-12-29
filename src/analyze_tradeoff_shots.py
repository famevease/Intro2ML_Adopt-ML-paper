import argparse
import json
import os
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
import wandb

from src.calibration import calibrate_new_prototypes, compute_raw_prototypes
from src.dataset import build_dataset
from src.eval_incremental import predict_all
from src.models import build_model
from src.utils import compute_fscil_metrics, seed_everything


def compute_confusion_and_tbr_tnr(
    preds: torch.Tensor,
    targets: torch.Tensor,
    base_prototypes: torch.Tensor,
    new_prototypes: torch.Tensor,
) -> Dict[str, float]:
    """Tính FNR, FPR (Eq. 2) và TBR, TNR (Eq. 3, Table 11) của bài báo TEEN.

    Dẫn chiếu Section 4.1 & Appendix C.2 (Wang et al., NeurIPS 2023):
    - Base classes (0..59) đóng vai trò Positive; New classes (60..60+C_i-1) là Negative.
    - TBR: Tỷ lệ mẫu New đoán sai rơi vào top-10 lớp Base giống nhất.
    - TNR: Tỷ lệ mẫu Base đoán sai rơi vào top-floor(20% * C_i) lớp New giống nhất.

    Args:
        preds (torch.Tensor): Nhãn dự đoán, shape (N_samples,).
        targets (torch.Tensor): Nhãn thực tế, shape (N_samples,).
        base_prototypes (torch.Tensor): Prototypes 60 lớp Base, shape (60, D).
        new_prototypes (torch.Tensor): Prototypes C_i lớp New, shape (C_i, D).

    Returns:
        Dict[str, float]: Giá trị fnr, fpr, tbr, tnr tính theo thang %.
    """
    preds = preds.cpu()
    targets = targets.cpu()
    num_base = base_prototypes.shape[0]
    num_new = new_prototypes.shape[0]

    is_base_gt = targets < num_base
    is_new_gt = ~is_base_gt
    is_base_pred = preds < num_base
    is_new_pred = ~is_base_pred

    # Equation (2): FNR và FPR
    tp = int((is_base_gt & is_base_pred).sum().item())
    fn = int((is_base_gt & is_new_pred).sum().item())
    tn = int((is_new_gt & is_new_pred).sum().item())
    fp = int((is_new_gt & is_base_pred).sum().item())

    fnr = (fn / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    fpr = (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0

    # Ma trận tương đồng Cosine giữa Base (60) và New (C_i)
    base_norm = F.normalize(base_prototypes.cpu(), p=2, dim=1)
    new_norm = F.normalize(new_prototypes.cpu(), p=2, dim=1)
    sim_new_to_base = torch.matmul(new_norm, base_norm.T)  # (C_i, 60)

    # Top-10 lớp Base giống nhất cho mỗi lớp New
    top10_base_for_new = torch.topk(sim_new_to_base, k=min(10, num_base), dim=1).indices

    # Top-floor(20% * C_i) lớp New giống nhất cho mỗi lớp Base (Table 11)
    k_new = max(1, int(0.2 * num_new))
    topk_new_for_base = torch.topk(sim_new_to_base.T, k=k_new, dim=1).indices + num_base

    # Equation (3): TBR (trên các mẫu New bị đoán sai)
    wrong_new_mask = is_new_gt & (preds != targets)
    n_new_wrong = int(wrong_new_mask.sum().item())
    m_b = 0
    if n_new_wrong > 0:
        for p, t in zip(preds[wrong_new_mask], targets[wrong_new_mask]):
            rel_new = int(t.item()) - num_base
            if int(p.item()) in top10_base_for_new[rel_new].tolist():
                m_b += 1
    tbr = (m_b / n_new_wrong * 100.0) if n_new_wrong > 0 else 0.0

    # Equation (3): TNR (trên các mẫu Base bị đoán sai)
    wrong_base_mask = is_base_gt & (preds != targets)
    n_base_wrong = int(wrong_base_mask.sum().item())
    m_n = 0
    if n_base_wrong > 0:
        for p, t in zip(preds[wrong_base_mask], targets[wrong_base_mask]):
            b_id = int(t.item())
            if int(p.item()) in topk_new_for_base[b_id].tolist():
                m_n += 1
    tnr = (m_n / n_base_wrong * 100.0) if n_base_wrong > 0 else 0.0

    return {
        "fnr": round(fnr, 4),
        "fpr": round(fpr, 4),
        "tbr": round(tbr, 4),
        "tnr": round(tnr, 4),
    }


def compute_prediction_transitions(
    preds: torch.Tensor,
    ref_preds: torch.Tensor,
    targets: torch.Tensor,
    num_base: int = 60,
) -> Dict[str, float]:
    """Đo tỷ lệ dịch chuyển dự đoán UC, W->R, R->W so với mốc alpha=0.0 (Sec. 5.2, Fig. 3b).

    Args:
        preds (torch.Tensor): Dự đoán tại mức alpha hiện tại.
        ref_preds (torch.Tensor): Dự đoán đối chứng tại alpha = 0.0.
        targets (torch.Tensor): Nhãn thực tế.
        num_base (int): Số lớp cơ sở (mặc định: 60).

    Returns:
        Dict[str, float]: Các tỷ lệ dịch chuyển nội bộ Base/New và tỷ trọng cột Fig. 3b.
    """
    preds = preds.cpu()
    ref_preds = ref_preds.cpu()
    targets = targets.cpu()

    was_right = ref_preds == targets
    is_right = preds == targets

    uc_mask = was_right == is_right
    wr_mask = (~was_right) & is_right
    rw_mask = was_right & (~is_right)

    base_mask = targets < num_base
    new_mask = ~base_mask

    n_base = max(1, int(base_mask.sum().item()))
    n_new = max(1, int(new_mask.sum().item()))

    base_uc = int((uc_mask & base_mask).sum().item())
    base_wr = int((wr_mask & base_mask).sum().item())
    base_rw = int((rw_mask & base_mask).sum().item())

    new_uc = int((uc_mask & new_mask).sum().item())
    new_wr = int((wr_mask & new_mask).sum().item())
    new_rw = int((rw_mask & new_mask).sum().item())

    tot_uc = max(1, base_uc + new_uc)
    tot_wr = max(1, base_wr + new_wr)
    tot_rw = max(1, base_rw + new_rw)

    return {
        "base_uc_pct": round(base_uc / n_base * 100.0, 4),
        "base_wr_pct": round(base_wr / n_base * 100.0, 4),
        "base_rw_pct": round(base_rw / n_base * 100.0, 4),
        "new_uc_pct": round(new_uc / n_new * 100.0, 4),
        "new_wr_pct": round(new_wr / n_new * 100.0, 4),
        "new_rw_pct": round(new_rw / n_new * 100.0, 4),
        "fig3b_base_share_of_wr": round(base_wr / tot_wr * 100.0, 4),
        "fig3b_new_share_of_wr": round(new_wr / tot_wr * 100.0, 4),
        "fig3b_base_share_of_rw": round(base_rw / tot_rw * 100.0, 4),
        "fig3b_new_share_of_rw": round(new_rw / tot_rw * 100.0, 4),
    }


def run_exp2a_tradeoff_anatomy(
    model: torch.nn.Module,
    dataset,
    base_prototypes: torch.Tensor,
    alphas: List[float],
    tau: float,
    batch_size: int,
    device: torch.device,
) -> Dict:
    """Thực nghiệm 2A: Giải phẫu FNR/FPR, TBR/TNR và R->W vs W->R theo alpha.

    Args:
        model (ResNet20CIFAR): Mô hình ResNet-20 đã nạp trọng số và khóa ``eval()``.
        dataset (CIFARDatasetFSCIL): Bộ quản lý dữ liệu CIFAR-100 theo phiên FSCIL.
        base_prototypes (torch.Tensor): Prototypes của 60 lớp cơ sở, shape (60, 64).
        alphas (List[float]): Danh sách giá trị ``alpha`` cần quét (bắt đầu từ ``0.0``).
        tau (float): Hệ số nhiệt độ Cosine/Softmax (mặc định: 16.0).
        batch_size (int): Kích thước batch khi suy luận.
        device (torch.device): Thiết bị tính toán (cuda hoặc cpu).

    Returns:
        Dict: Kết quả chi tiết theo từng mức ``alpha`` và từng session (``session_1..8``).
    """
    base_norm = F.normalize(base_prototypes, p=2, dim=1)

    # Trích xuất sẵn raw prototypes 5-shot cho 8 incremental sessions
    raw_new_by_session = {}
    test_loaders_by_session = {}
    for sess in range(1, 9):
        support_set, test_set = dataset.get_session_data(session=sess, ways=5, shots=5)
        support_loader = DataLoader(
            support_set, batch_size=25, shuffle=False, num_workers=2
        )
        start_cls = 60 + (sess - 1) * 5
        end_cls = start_cls + 5
        raw_all = compute_raw_prototypes(
            model=model, dataloader=support_loader, num_classes=end_cls, device=device
        )
        raw_new_by_session[sess] = raw_all[start_cls:end_cls]
        test_loaders_by_session[sess] = DataLoader(
            test_set, batch_size=batch_size, shuffle=False, num_workers=2
        )

    ref_preds_by_session = {}
    results_by_alpha = {}

    for alpha in alphas:
        model.fc.weight.data[:60] = base_norm
        model.fc.weight.data[60:].zero_()
        sessions_data = {}

        for sess in range(1, 9):
            start_cls = 60 + (sess - 1) * 5
            end_cls = start_cls + 5
            calibrated = calibrate_new_prototypes(
                base_prototypes=base_prototypes,
                new_raw_prototypes=raw_new_by_session[sess],
                alpha=alpha,
                tau=tau,
            )
            model.fc.weight.data[start_cls:end_cls] = calibrated

            preds, targets = predict_all(
                model=model,
                loader=test_loaders_by_session[sess],
                active_classes=end_cls,
                device=device,
            )
            if alpha == 0.0:
                ref_preds_by_session[sess] = preds

            fscil_m = compute_fscil_metrics(
                preds=preds, targets=targets, num_base_classes=60
            )
            conf_m = compute_confusion_and_tbr_tnr(
                preds=preds,
                targets=targets,
                base_prototypes=base_prototypes,
                new_prototypes=model.fc.weight.data[60:end_cls],
            )
            trans_m = compute_prediction_transitions(
                preds=preds,
                ref_preds=ref_preds_by_session[sess],
                targets=targets,
                num_base=60,
            )
            sessions_data[f"session_{sess}"] = {
                **fscil_m,
                **conf_m,
                **trans_m,
            }

        results_by_alpha[str(alpha)] = sessions_data

    return results_by_alpha


def run_exp2b_kshot_sweep(
    model: torch.nn.Module,
    dataset,
    base_prototypes: torch.Tensor,
    shots_grid: List[int],
    alphas: List[float],
    tau: float,
    batch_size: int,
    device: torch.device,
) -> Dict:
    """Thực nghiệm 2B: Khảo sát độ nhạy cỡ mẫu K-shot (K in {1, 3, 5, 10, 20, 50}).

    Args:
        model (ResNet20CIFAR): Mô hình ResNet-20 đã nạp trọng số và khóa ``eval()``.
        dataset (CIFARDatasetFSCIL): Bộ quản lý dữ liệu CIFAR-100 theo phiên FSCIL.
        base_prototypes (torch.Tensor): Prototypes của 60 lớp cơ sở, shape (60, 64).
        shots_grid (List[int]): Danh sách số lượng ảnh mẫu ``K`` mỗi lớp mới cần khảo sát.
        alphas (List[float]): Danh sách cường độ hiệu chuẩn ``alpha`` (bắt đầu từ ``0.0``).
        tau (float): Hệ số nhiệt độ Cosine/Softmax (mặc định: 16.0).
        batch_size (int): Kích thước batch khi suy luận.
        device (torch.device): Thiết bị tính toán (cuda hoặc cpu).

    Returns:
        Dict: Kết quả theo từng giá trị ``K`` và từng mức ``alpha`` (gồm ``session_8``
            và ``trajectory`` qua 8 phiên).
    """
    base_norm = F.normalize(base_prototypes, p=2, dim=1)

    # Tính Acc Session 0 cố định để đo PD
    _, s0_test = dataset.get_session_data(session=0)
    model.fc.weight.data[:60] = base_norm
    s0_preds, s0_targets = predict_all(
        model=model,
        loader=DataLoader(s0_test, batch_size=batch_size, shuffle=False, num_workers=2),
        active_classes=60,
        device=device,
    )
    session0_acc = compute_fscil_metrics(s0_preds, s0_targets, num_base_classes=60)["avg_acc"]

    results_by_k = {}

    for k_shots in shots_grid:
        alpha_results = {}
        uncal_s8_nacc = 0.0
        uncal_s8_avg = 0.0

        for alpha in alphas:
            model.fc.weight.data[:60] = base_norm
            model.fc.weight.data[60:].zero_()
            session_traj = {}

            for sess in range(1, 9):
                support_set, test_set = dataset.get_session_data(
                    session=sess, ways=5, shots=k_shots
                )
                start_cls = 60 + (sess - 1) * 5
                end_cls = start_cls + 5

                support_loader = DataLoader(
                    support_set,
                    batch_size=min(250, 5 * k_shots),
                    shuffle=False,
                    num_workers=2,
                )
                raw_all = compute_raw_prototypes(
                    model=model,
                    dataloader=support_loader,
                    num_classes=end_cls,
                    device=device,
                )
                calibrated = calibrate_new_prototypes(
                    base_prototypes=base_prototypes,
                    new_raw_prototypes=raw_all[start_cls:end_cls],
                    alpha=alpha,
                    tau=tau,
                )
                model.fc.weight.data[start_cls:end_cls] = calibrated

                preds, targets = predict_all(
                    model=model,
                    loader=DataLoader(
                        test_set, batch_size=batch_size, shuffle=False, num_workers=2
                    ),
                    active_classes=end_cls,
                    device=device,
                )
                m = compute_fscil_metrics(
                    preds=preds,
                    targets=targets,
                    num_base_classes=60,
                    session0_acc=session0_acc,
                )
                session_traj[f"session_{sess}"] = m

            s8_m = session_traj["session_8"]
            if alpha == 0.0:
                uncal_s8_nacc = s8_m["new_acc"]
                uncal_s8_avg = s8_m["avg_acc"]

            alpha_results[str(alpha)] = {
                "session_8": {
                    **s8_m,
                    "delta_nacc_vs_alpha0": round(s8_m["new_acc"] - uncal_s8_nacc, 4),
                    "delta_avg_vs_alpha0": round(s8_m["avg_acc"] - uncal_s8_avg, 4),
                },
                "trajectory": session_traj,
            }

        results_by_k[str(k_shots)] = alpha_results

    return results_by_k


def main(args: argparse.Namespace) -> None:
    """Điều phối chạy Thực nghiệm 2A & 2B, log lên W&B và xuất JSON chuẩn.

    Args:
        args (argparse.Namespace): Các tham số cấu hình dòng lệnh (``data_dir``,
            ``ckpt_path``, ``output_dir``, ``batch_size``, ``tau``, ``seed``,
            ``wandb_entity``, ``wandb_project``).

    Returns:
        None
    """
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(args.ckpt_path):
        raise FileNotFoundError(f"Không tìm thấy checkpoint tại: {args.ckpt_path}")

    os.makedirs(args.output_dir, exist_ok=True)
    alphas_2a = [round(x * 0.1, 1) for x in range(10)]  # 0.0 .. 0.9
    shots_grid = [1, 3, 5, 10, 20, 50]
    alphas_2b = [0.0, 0.1, 0.5, 0.7]

    ds_key = args.dataset.lower().replace("-", "").replace("_", "")
    run_suffix = "" if ds_key == "cifar100" else f"-{ds_key}"
    file_suffix = "" if ds_key == "cifar100" else f"_{ds_key}"

    run = wandb.init(
        entity=args.wandb_entity,
        project=args.wandb_project,
        name=f"lab2-exp2-tradeoff-kshot{run_suffix}-seed{args.seed}",
        tags=["lab2", "tradeoff-kshot", ds_key],
        config={
            **vars(args),
            "dataset": ds_key,
            "alphas_2a": alphas_2a,
            "shots_grid": shots_grid,
            "alphas_2b": alphas_2b,
        },
    )

    model = build_model(ds_key, num_classes=100, tau=args.tau).to(device)
    model.load_state_dict(torch.load(args.ckpt_path, map_location=device))
    model.eval()

    dataset = build_dataset(ds_key, root=args.data_dir, seed=args.seed)
    base_clean_idx = np.where(dataset.train_targets < 60)[0]
    base_clean_loader = DataLoader(
        Subset(dataset.train_clean_set, base_clean_idx),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
    )
    base_prototypes = compute_raw_prototypes(
        model=model, dataloader=base_clean_loader, num_classes=60, device=device
    )

    print(">>> Đang chạy Exp 2A: Giải phẫu FNR/FPR, TBR/TNR & R->W vs W->R...")
    exp2a_data = run_exp2a_tradeoff_anatomy(
        model=model,
        dataset=dataset,
        base_prototypes=base_prototypes,
        alphas=alphas_2a,
        tau=args.tau,
        batch_size=args.batch_size,
        device=device,
    )

    print(">>> Đang chạy Exp 2B: Khảo sát độ nhạy cỡ mẫu K-shot (K = 1..50)...")
    exp2b_data = run_exp2b_kshot_sweep(
        model=model,
        dataset=dataset,
        base_prototypes=base_prototypes,
        shots_grid=shots_grid,
        alphas=alphas_2b,
        tau=args.tau,
        batch_size=args.batch_size,
        device=device,
    )

    # Log metrics chính lên W&B
    for alpha_str, sess_dict in exp2a_data.items():
        s8 = sess_dict["session_8"]
        wandb.log({
            "alpha": float(alpha_str),
            "exp2a_s8/fnr": s8["fnr"],
            "exp2a_s8/fpr": s8["fpr"],
            "exp2a_s8/tbr": s8["tbr"],
            "exp2a_s8/tnr": s8["tnr"],
            "exp2a_s8/base_rw_pct": s8["base_rw_pct"],
            "exp2a_s8/new_wr_pct": s8["new_wr_pct"],
        })

    for k_str, alpha_dict in exp2b_data.items():
        wandb.log({
            "k_shots": int(k_str),
            "exp2b_s8/nacc_alpha0.0": alpha_dict["0.0"]["session_8"]["new_acc"],
            "exp2b_s8/nacc_alpha0.1": alpha_dict["0.1"]["session_8"]["new_acc"],
            "exp2b_s8/nacc_alpha0.5": alpha_dict["0.5"]["session_8"]["new_acc"],
            "exp2b_s8/nacc_alpha0.7": alpha_dict["0.7"]["session_8"]["new_acc"],
        })

    meta = {
        "dataset": ds_key,
        "wandb_run_id": run.id,
        "wandb_run_url": run.url,
        "seed": args.seed,
        "tau": args.tau,
    }

    exp2a_path = os.path.join(args.output_dir, f"exp2_tradeoff_anatomy{file_suffix}.json")
    with open(exp2a_path, "w", encoding="utf-8") as f:
        json.dump(
            {"metadata": {**meta, "alphas": alphas_2a}, "results": exp2a_data},
            f,
            indent=2,
        )

    exp2b_path = os.path.join(args.output_dir, f"exp2_kshot_sweep{file_suffix}.json")
    with open(exp2b_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "metadata": {**meta, "shots_grid": shots_grid, "alphas": alphas_2b},
                "results": exp2b_data,
            },
            f,
            indent=2,
        )

    print(f"Đã xuất thành công:\n  - {exp2a_path}\n  - {exp2b_path}")
    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Lab 2 Exp 2A & 2B: Base-New Tradeoff & K-Shot Sweep for TEEN"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="cifar100",
        choices=["cifar100", "miniimagenet"],
        help="FSCIL dataset to evaluate (cifar100 or miniimagenet).",
    )
    parser.add_argument("--data_dir", type=str, default="/content/data")
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default="/content/drive/MyDrive/IntroML_TEEN/checkpoints/base_model.pth",
    )
    parser.add_argument("--output_dir", type=str, default="poster/results")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--tau", type=float, default=16.0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default="Intro2ML-Group05")
    args = parser.parse_args()
    main(args)