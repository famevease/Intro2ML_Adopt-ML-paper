import argparse
import json
import os
from typing import Dict, List, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Subset
from torchvision import datasets
import wandb

from src.calibration import calibrate_new_prototypes, compute_raw_prototypes
from src.dataset import CIFARDatasetFSCIL
from src.eval_incremental import predict_all
from src.models import ResNet20CIFAR
from src.stress_test_ood import RemappedLabelDataset
from src.utils import compute_fscil_metrics, seed_everything


def compute_adaptive_alpha(
    base_prototypes: torch.Tensor,
    new_raw_prototypes: torch.Tensor,
    k_shots: Union[int, torch.Tensor],
    alpha0: float = 0.5,
    gamma: float = 0.78,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Tính hệ số hiệu chuẩn thích nghi theo từng lớp (Similarity-Gated Adaptive alpha_n).

    Hiện thực hóa Hướng phát triển 1 (Exp 2C):
        alpha_n = alpha_0 * clip((s_n^max - gamma) / (1 - gamma), 0, 1) * min(1, sqrt(5 / K_n))
    trong đó s_n^max = max_b cos(c_n, c_b) đo độ tương đồng ngữ nghĩa cực đại với
    60 lớp cơ sở. Khi lớp mới là OOD (s_n^max <= gamma), cổng tương đồng tự động đưa
    alpha_n -> 0 để triệt tiêu negative transfer; khi K_n tăng, hệ số suy giảm theo
    quy luật 1 / sqrt(K_n) để tránh chệch hệ thống (bias).

    Args:
        base_prototypes (torch.Tensor): Prototypes của B lớp cơ sở, shape (B, D).
        new_raw_prototypes (torch.Tensor): Prototypes thô của N lớp mới, shape (N, D).
        k_shots (Union[int, torch.Tensor]): Số mẫu support mỗi lớp mới (int hoặc Tensor (N,)).
        alpha0 (float): Cường độ hiệu chuẩn tối đa khi s_n^max = 1 và K_n <= 5.
        gamma (float): Ngưỡng tương đồng cosine tối thiểu để kích hoạt hiệu chuẩn.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]:
            - alpha_n: Hệ số hiệu chuẩn theo từng lớp, shape (N, 1).
            - s_max: Độ tương đồng cosine cực đại với tập Base, shape (N,).
    """
    base_norm = F.normalize(base_prototypes, p=2, dim=1)
    new_norm = F.normalize(new_raw_prototypes, p=2, dim=1)

    cos_sim = torch.matmul(new_norm, base_norm.T)  # shape: (N, B)
    s_max = cos_sim.max(dim=1).values  # shape: (N,)

    denom = max(1e-6, 1.0 - gamma)
    sim_gate = torch.clamp((s_max - gamma) / denom, min=0.0, max=1.0)

    if isinstance(k_shots, torch.Tensor):
        k_tensor = k_shots.to(device=s_max.device, dtype=s_max.dtype).clamp(min=1.0)
    else:
        k_tensor = torch.full_like(s_max, float(max(1, k_shots)))
    shot_scale = torch.clamp(torch.sqrt(5.0 / k_tensor), max=1.0)

    alpha_n = alpha0 * sim_gate * shot_scale  # shape: (N,)
    return alpha_n.unsqueeze(1), s_max


def calibrate_adaptive_prototypes(
    base_prototypes: torch.Tensor,
    new_raw_prototypes: torch.Tensor,
    k_shots: Union[int, torch.Tensor],
    alpha0: float = 0.5,
    gamma: float = 0.78,
    tau: float = 16.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Hiệu chuẩn prototype lớp mới bằng tổ hợp lồi với hệ số thích nghi alpha_n.

    Thay thế hệ số toàn cục cố định alpha trong Eq. (7) của TEEN (NeurIPS 2023)
    bằng vector hệ số theo lớp alpha_n từ ``compute_adaptive_alpha``.

    Args:
        base_prototypes (torch.Tensor): Prototypes của B lớp cơ sở, shape (B, D).
        new_raw_prototypes (torch.Tensor): Prototypes thô của N lớp mới, shape (N, D).
        k_shots (Union[int, torch.Tensor]): Số mẫu support mỗi lớp mới.
        alpha0 (float): Cường độ hiệu chuẩn tối đa.
        gamma (float): Ngưỡng cổng tương đồng cosine.
        tau (float): Hệ số nhiệt độ Softmax (mặc định: 16.0).

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            - calibrated: Prototypes đã hiệu chuẩn và chuẩn hóa L2, shape (N, D).
            - alpha_n: Hệ số alpha_n thực tế của từng lớp, shape (N,).
            - s_max: Độ tương đồng cực đại s_n^max của từng lớp, shape (N,).
    """
    base_norm = F.normalize(base_prototypes, p=2, dim=1)
    new_norm = F.normalize(new_raw_prototypes, p=2, dim=1)

    sim_matrix = torch.matmul(new_norm, base_norm.T) * tau  # shape: (N, B)
    weights = F.softmax(sim_matrix, dim=1)  # shape: (N, B)
    delta_c = torch.matmul(weights, base_norm)  # shape: (N, D)

    alpha_n_col, s_max = compute_adaptive_alpha(
        base_prototypes=base_prototypes,
        new_raw_prototypes=new_raw_prototypes,
        k_shots=k_shots,
        alpha0=alpha0,
        gamma=gamma,
    )
    calibrated = (1.0 - alpha_n_col) * new_norm + alpha_n_col * delta_c
    return F.normalize(calibrated, p=2, dim=1), alpha_n_col.squeeze(1), s_max


def run_cifar100_adaptive_eval(
    model: ResNet20CIFAR,
    dataset: CIFARDatasetFSCIL,
    base_prototypes: torch.Tensor,
    shots_grid: List[int],
    alpha0: float,
    gamma: float,
    tau: float,
    batch_size: int,
    device: torch.device,
) -> Dict:
    """Đánh giá Adaptive Gate trên CIFAR-100 (8 sessions) qua các mức K-shot.

    So sánh đối chứng:
        - uncalibrated (alpha = 0.0)
        - fixed_teen_0.1 (alpha = 0.1)
        - fixed_teen_0.5 (alpha = 0.5)
        - adaptive_gate (alpha0, gamma)

    Args:
        model (ResNet20CIFAR): Mô hình ResNet-20 đã nạp trọng số và khóa ``eval()``.
        dataset (CIFARDatasetFSCIL): Bộ quản lý dữ liệu CIFAR-100 theo phiên FSCIL.
        base_prototypes (torch.Tensor): Prototypes của 60 lớp cơ sở, shape (60, 64).
        shots_grid (List[int]): Danh sách số lượng ảnh mẫu ``K`` mỗi lớp mới cần đánh giá.
        alpha0 (float): Cường độ hiệu chuẩn tối đa của Adaptive Gate.
        gamma (float): Ngưỡng tương đồng cosine tối thiểu để kích hoạt hiệu chuẩn.
        tau (float): Hệ số nhiệt độ Softmax (mặc định: 16.0).
        batch_size (int): Kích thước batch suy luận.
        device (torch.device): Thiết bị tính toán (cuda hoặc cpu).

    Returns:
        Dict: Kết quả đối chiếu các phương pháp theo từng mức ``K`` (gồm ``session_8``
            và ``trajectory`` qua 8 phiên).
    """
    base_norm = F.normalize(base_prototypes, p=2, dim=1)

    _, s0_test = dataset.get_session_data(session=0)
    model.fc.weight.data[:60] = base_norm
    s0_preds, s0_targets = predict_all(
        model=model,
        loader=DataLoader(s0_test, batch_size=batch_size, shuffle=False, num_workers=2),
        active_classes=60,
        device=device,
    )
    session0_acc = compute_fscil_metrics(s0_preds, s0_targets, num_base_classes=60)["avg_acc"]

    methods = [
        ("uncalibrated", 0.0),
        ("fixed_0.1", 0.1),
        ("fixed_0.5", 0.5),
        ("adaptive_gate", None),
    ]
    results_by_k = {}

    for k_shots in shots_grid:
        # Trích xuất sẵn raw prototypes và test loaders cho từng session tại K-shot
        raw_by_sess = {}
        test_loaders = {}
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
                model=model, dataloader=support_loader, num_classes=end_cls, device=device
            )
            raw_by_sess[sess] = raw_all[start_cls:end_cls]
            test_loaders[sess] = DataLoader(
                test_set, batch_size=batch_size, shuffle=False, num_workers=2
            )

        method_results = {}
        uncal_s8_nacc = 0.0
        uncal_s8_avg = 0.0

        for method_name, fixed_alpha in methods:
            model.fc.weight.data[:60] = base_norm
            model.fc.weight.data[60:].zero_()
            trajectory = {}
            alpha_n_all = []
            s_max_all = []

            for sess in range(1, 9):
                start_cls = 60 + (sess - 1) * 5
                end_cls = start_cls + 5

                if fixed_alpha is not None:
                    calibrated = calibrate_new_prototypes(
                        base_prototypes=base_prototypes,
                        new_raw_prototypes=raw_by_sess[sess],
                        alpha=fixed_alpha,
                        tau=tau,
                    )
                    alpha_n_all.extend([fixed_alpha] * 5)
                    new_norm = F.normalize(raw_by_sess[sess], p=2, dim=1)
                    s_max_sess = torch.matmul(new_norm, base_norm.T).max(dim=1).values
                    s_max_all.extend(s_max_sess.cpu().tolist())
                else:
                    calibrated, alpha_n_sess, s_max_sess = calibrate_adaptive_prototypes(
                        base_prototypes=base_prototypes,
                        new_raw_prototypes=raw_by_sess[sess],
                        k_shots=k_shots,
                        alpha0=alpha0,
                        gamma=gamma,
                        tau=tau,
                    )
                    alpha_n_all.extend(alpha_n_sess.cpu().tolist())
                    s_max_all.extend(s_max_sess.cpu().tolist())

                model.fc.weight.data[start_cls:end_cls] = calibrated
                preds, targets = predict_all(
                    model=model,
                    loader=test_loaders[sess],
                    active_classes=end_cls,
                    device=device,
                )
                m = compute_fscil_metrics(
                    preds=preds,
                    targets=targets,
                    num_base_classes=60,
                    session0_acc=session0_acc,
                )
                trajectory[f"session_{sess}"] = m

            s8 = dict(trajectory["session_8"])
            if method_name == "uncalibrated":
                uncal_s8_nacc = s8["new_acc"]
                uncal_s8_avg = s8["avg_acc"]

            s8["delta_nacc_vs_alpha0"] = round(s8["new_acc"] - uncal_s8_nacc, 4)
            s8["delta_avg_vs_alpha0"] = round(s8["avg_acc"] - uncal_s8_avg, 4)
            s8["mean_alpha_n"] = round(float(np.mean(alpha_n_all)), 4)
            s8["mean_s_max"] = round(float(np.mean(s_max_all)), 4)

            method_results[method_name] = {
                "session_8": s8,
                "trajectory": trajectory,
            }

        results_by_k[str(k_shots)] = method_results

    return results_by_k


def run_svhn_ood_adaptive_eval(
    model: ResNet20CIFAR,
    cifar_dataset: CIFARDatasetFSCIL,
    base_prototypes: torch.Tensor,
    alpha0: float,
    gamma: float,
    tau: float,
    seeds: List[int],
    data_dir: str,
    batch_size: int,
    device: torch.device,
) -> Dict:
    """Đánh giá Adaptive Gate trên kịch bản Cross-Domain SVHN OOD (2 sessions x 5-way 5-shot).

    Args:
        model (ResNet20CIFAR): Mô hình ResNet-20 đã nạp trọng số và khóa ``eval()``.
        cifar_dataset (CIFARDatasetFSCIL): Bộ quản lý dữ liệu CIFAR-100 để lấy 60 lớp Base.
        base_prototypes (torch.Tensor): Prototypes của 60 lớp cơ sở, shape (60, 64).
        alpha0 (float): Cường độ hiệu chuẩn tối đa của Adaptive Gate.
        gamma (float): Ngưỡng tương đồng cosine tối thiểu để kích hoạt hiệu chuẩn.
        tau (float): Hệ số nhiệt độ Softmax (mặc định: 16.0).
        seeds (List[int]): Danh sách hạt giống bốc mẫu 5-shot SVHN để tính mean/std.
        data_dir (str): Đường dẫn thư mục lưu dữ liệu SVHN.
        batch_size (int): Kích thước batch suy luận.
        device (torch.device): Thiết bị tính toán (cuda hoặc cpu).

    Returns:
        Dict: Thống kê ``mean``/``std``, ``mean_s_max``, ``mean_alpha_n`` và kết quả
            từng seed theo từng phương pháp đối chứng.
    """
    svhn_train = datasets.SVHN(
        root=data_dir,
        split="train",
        download=True,
        transform=cifar_dataset.test_transform,
    )
    svhn_test = datasets.SVHN(
        root=data_dir,
        split="test",
        download=True,
        transform=cifar_dataset.test_transform,
    )
    svhn_train_labels = np.array(svhn_train.labels, dtype=np.int64)

    _, cifar_base_test = cifar_dataset.get_session_data(session=0)
    svhn_remapped_test = RemappedLabelDataset(
        svhn_test, list(range(len(svhn_test))), label_offset=60
    )
    combined_test = ConcatDataset([cifar_base_test, svhn_remapped_test])
    combined_test_loader = DataLoader(
        combined_test, batch_size=batch_size, shuffle=False, num_workers=2
    )

    base_norm = F.normalize(base_prototypes, p=2, dim=1)
    methods = [
        ("uncalibrated", 0.0),
        ("fixed_0.1", 0.1),
        ("fixed_0.5", 0.5),
        ("fixed_0.7", 0.7),
        ("adaptive_gate", None),
    ]

    results_by_method = {}
    uncal_nacc_mean = 0.0
    uncal_avg_mean = 0.0

    for method_name, fixed_alpha in methods:
        seed_metrics = []
        s_max_values = []
        alpha_n_values = []

        for s in seeds:
            rng = np.random.default_rng(s)
            model.fc.weight.data[:60] = base_norm
            model.fc.weight.data[60:].zero_()

            for sess in range(1, 3):
                cls_start = (sess - 1) * 5
                cls_end = sess * 5
                support_indices = []
                for digit in range(cls_start, cls_end):
                    digit_idx = np.where(svhn_train_labels == digit)[0]
                    chosen = rng.choice(digit_idx, size=5, replace=False)
                    support_indices.extend(chosen.tolist())

                support_ds = RemappedLabelDataset(
                    svhn_train, support_indices, label_offset=60
                )
                support_loader = DataLoader(
                    support_ds, batch_size=25, shuffle=False, num_workers=2
                )
                raw_all = compute_raw_prototypes(
                    model=model,
                    dataloader=support_loader,
                    num_classes=60 + cls_end,
                    device=device,
                )
                new_raw = raw_all[60 + cls_start : 60 + cls_end]

                if fixed_alpha is not None:
                    new_norm = F.normalize(new_raw, p=2, dim=1)
                    cos_sim = torch.matmul(new_norm, base_norm.T)
                    s_max_values.extend(cos_sim.max(dim=1).values.cpu().tolist())
                    alpha_n_values.extend([fixed_alpha] * 5)
                    calibrated = calibrate_new_prototypes(
                        base_prototypes=base_prototypes,
                        new_raw_prototypes=new_raw,
                        alpha=fixed_alpha,
                        tau=tau,
                    )
                else:
                    calibrated, alpha_n_sess, s_max_sess = calibrate_adaptive_prototypes(
                        base_prototypes=base_prototypes,
                        new_raw_prototypes=new_raw,
                        k_shots=5,
                        alpha0=alpha0,
                        gamma=gamma,
                        tau=tau,
                    )
                    s_max_values.extend(s_max_sess.cpu().tolist())
                    alpha_n_values.extend(alpha_n_sess.cpu().tolist())

                model.fc.weight.data[60 + cls_start : 60 + cls_end] = calibrated

            preds, targets = predict_all(
                model=model,
                loader=combined_test_loader,
                active_classes=70,
                device=device,
            )
            metrics = compute_fscil_metrics(
                preds=preds, targets=targets, num_base_classes=60
            )
            seed_metrics.append(metrics)

        summary = {}
        for key in ["avg_acc", "base_acc", "new_acc", "hmean"]:
            vals = [m[key] for m in seed_metrics]
            summary[f"{key}_mean"] = round(float(np.mean(vals)), 4)
            summary[f"{key}_std"] = round(float(np.std(vals)), 4)

        if method_name == "uncalibrated":
            uncal_nacc_mean = summary["new_acc_mean"]
            uncal_avg_mean = summary["avg_acc_mean"]

        summary["delta_nacc_vs_alpha0"] = round(
            summary["new_acc_mean"] - uncal_nacc_mean, 4
        )
        summary["delta_avg_vs_alpha0"] = round(
            summary["avg_acc_mean"] - uncal_avg_mean, 4
        )
        summary["mean_s_max"] = round(float(np.mean(s_max_values)), 4)
        summary["mean_alpha_n"] = round(float(np.mean(alpha_n_values)), 4)
        summary["per_seed"] = {
            str(seeds[i]): seed_metrics[i] for i in range(len(seeds))
        }
        results_by_method[method_name] = summary

    return results_by_method


def main(args: argparse.Namespace) -> None:
    """Điều phối chạy Exp 2C (Similarity-Gated Adaptive alpha_n), log W&B và xuất JSON.

    Args:
        args (argparse.Namespace): Các tham số cấu hình dòng lệnh (``data_dir``,
            ``ckpt_path``, ``output_dir``, ``batch_size``, ``tau``, ``alpha0``,
            ``gamma``, ``seed``, ``wandb_entity``, ``wandb_project``, ``wandb_mode``).

    Returns:
        None
    """
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(args.ckpt_path):
        raise FileNotFoundError(f"Không tìm thấy checkpoint tại: {args.ckpt_path}")

    os.makedirs(args.output_dir, exist_ok=True)
    shots_grid = [5, 20, 50]
    ood_seeds = [args.seed, args.seed + 1, args.seed + 2]

    run = wandb.init(
        entity=args.wandb_entity,
        project=args.wandb_project,
        name=f"lab2-exp2c-adaptive-gate-seed{args.seed}",
        tags=["lab2", "adaptive-gate"],
        mode=args.wandb_mode,
        config={**vars(args), "shots_grid": shots_grid, "ood_seeds": ood_seeds},
    )

    model = ResNet20CIFAR(num_classes=100, tau=args.tau).to(device)
    model.load_state_dict(torch.load(args.ckpt_path, map_location=device))
    model.eval()

    cifar_dataset = CIFARDatasetFSCIL(root=args.data_dir, seed=args.seed)
    base_clean_idx = np.where(cifar_dataset.train_targets < 60)[0]
    base_clean_loader = DataLoader(
        Subset(cifar_dataset.train_clean_set, base_clean_idx),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
    )
    base_prototypes = compute_raw_prototypes(
        model=model, dataloader=base_clean_loader, num_classes=60, device=device
    )

    print(">>> Đang chạy Exp 2C (1/2): CIFAR-100 K-Shot Adaptive Gate (K=5, 20, 50)...")
    cifar_results = run_cifar100_adaptive_eval(
        model=model,
        dataset=cifar_dataset,
        base_prototypes=base_prototypes,
        shots_grid=shots_grid,
        alpha0=args.alpha0,
        gamma=args.gamma,
        tau=args.tau,
        batch_size=args.batch_size,
        device=device,
    )

    print(">>> Đang chạy Exp 2C (2/2): Cross-Domain SVHN OOD Adaptive Gate...")
    svhn_results = run_svhn_ood_adaptive_eval(
        model=model,
        cifar_dataset=cifar_dataset,
        base_prototypes=base_prototypes,
        alpha0=args.alpha0,
        gamma=args.gamma,
        tau=args.tau,
        seeds=ood_seeds,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        device=device,
    )

    # Log metrics lên W&B
    for k_str, methods_dict in cifar_results.items():
        log_payload = {"k_shots": int(k_str)}
        for m_name, m_data in methods_dict.items():
            s8 = m_data["session_8"]
            log_payload[f"cifar100/{m_name}_avg_acc"] = s8["avg_acc"]
            log_payload[f"cifar100/{m_name}_new_acc"] = s8["new_acc"]
            log_payload[f"cifar100/{m_name}_base_acc"] = s8["base_acc"]
            log_payload[f"cifar100/{m_name}_mean_alpha_n"] = s8["mean_alpha_n"]
        wandb.log(log_payload)

    for m_name, stats in svhn_results.items():
        wandb.log({
            "svhn_method": m_name,
            f"svhn/{m_name}_avg_acc_mean": stats["avg_acc_mean"],
            f"svhn/{m_name}_new_acc_mean": stats["new_acc_mean"],
            f"svhn/{m_name}_base_acc_mean": stats["base_acc_mean"],
            f"svhn/{m_name}_mean_alpha_n": stats["mean_alpha_n"],
        })

    output_path = os.path.join(args.output_dir, "exp2_adaptive_gate.json")
    payload = {
        "metadata": {
            "wandb_run_id": run.id if run is not None else None,
            "wandb_run_url": run.url if run is not None else None,
            "seed": args.seed,
            "tau": args.tau,
            "alpha0": args.alpha0,
            "gamma": args.gamma,
            "shots_grid": shots_grid,
            "ood_seeds": ood_seeds,
        },
        "results": {
            "cifar100": cifar_results,
            "svhn_ood": svhn_results,
        },
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Đã xuất thành công: {output_path}")
    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Lab 2 Exp 2C: Similarity-Gated Adaptive Calibration (alpha_n)"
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
    parser.add_argument("--alpha0", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.78)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--wandb_entity", type=str, default=None)
    parser.add_argument("--wandb_project", type=str, default="Intro2ML-Group05")
    parser.add_argument(
        "--wandb_mode",
        type=str,
        default=None,
        choices=["online", "offline", "disabled"],
        help="Chế độ W&B (mặc định dùng cấu hình môi trường).",
    )
    args = parser.parse_args()
    main(args)
