import argparse
import json
import os
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets
import wandb

from src.calibration import calibrate_new_prototypes, compute_raw_prototypes
from src.dataset import CIFARDatasetFSCIL
from src.eval_incremental import predict_all
from src.models import ResNet20CIFAR
from src.utils import compute_fscil_metrics, seed_everything


class RemappedLabelDataset(Dataset):
    """Bọc một Dataset gốc và ánh xạ lại nhãn sang dải lớp tăng dần (ví dụ: 60..69).

    Args:
        base_dataset (Dataset): Tập dữ liệu gốc (ví dụ: SVHN với nhãn 0..9).
        indices (List[int]): Danh sách chỉ số mẫu được chọn.
        label_offset (int): Giá trị cộng thêm vào nhãn gốc (mặc định: 60).
    """

    def __init__(
        self, base_dataset: Dataset, indices: List[int], label_offset: int = 60
    ) -> None:
        """Khởi tạo bộ bọc Dataset với danh sách chỉ số và độ dịch nhãn mục tiêu.

        Args:
            base_dataset (Dataset): Tập dữ liệu gốc (ví dụ: SVHN với nhãn 0..9).
            indices (List[int]): Danh sách chỉ số mẫu được chọn từ tập gốc.
            label_offset (int): Giá trị cộng thêm vào nhãn gốc (mặc định: 60).

        Returns:
            None
        """
        self.base_dataset = base_dataset
        self.indices = indices
        self.label_offset = label_offset

    def __len__(self) -> int:
        """Trả về tổng số lượng mẫu trong tập con đã ánh xạ.

        Returns:
            int: Số lượng phần tử của ``self.indices``.
        """
        return len(self.indices)

    def __getitem__(self, idx: int):
        """Lấy cặp (ảnh, nhãn_đã_ánh_xạ) tại vị trí ``idx``.

        Args:
            idx (int): Chỉ số phần tử cần truy xuất trong phạm vi ``[0, len - 1]``.

        Returns:
            tuple: Cặp ``(img, mapped_label)`` với nhãn đã cộng ``self.label_offset``.
        """
        img, label = self.base_dataset[self.indices[idx]]
        return img, int(label) + self.label_offset


def run_exp1a_svhn_ood(
    model: ResNet20CIFAR,
    cifar_dataset: CIFARDatasetFSCIL,
    base_prototypes: torch.Tensor,
    alphas: List[float],
    tau: float,
    seeds: List[int],
    data_dir: str,
    batch_size: int,
    device: torch.device,
) -> Dict:
    """Thực nghiệm 1A: Kiểm chứng OOD xuyên miền (Base CIFAR-100 -> Incremental SVHN).

    Kiểm chứng Hạn chế Lý thuyết 1 (Softmax sum-to-one forcing trong Eq. 6-7 của TEEN,
    Wang et al., NeurIPS 2023) khi 10 lớp chữ số SVHN trực giao ngữ nghĩa với 60 lớp
    vật thể CIFAR-100.

    Args:
        model (ResNet20CIFAR): Mô hình đã nạp checkpoint Session 0 và khóa eval().
        cifar_dataset (CIFARDatasetFSCIL): Bộ quản lý dữ liệu CIFAR-100.
        base_prototypes (torch.Tensor): Prototypes 60 lớp cơ sở, shape (60, 64).
        alphas (List[float]): Danh sách hệ số hiệu chuẩn cần khảo sát.
        tau (float): Hệ số nhiệt độ Cosine/Softmax (mặc định: 16.0).
        seeds (List[int]): Danh sách seed bốc mẫu 5-shot SVHN để tính mean/std.
        data_dir (str): Thư mục lưu dữ liệu SVHN.
        batch_size (int): Kích thước batch suy luận.
        device (torch.device): Thiết bị tính toán.

    Returns:
        Dict: Kết quả tổng hợp theo từng mức alpha qua các seed.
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

    # Tập test tích lũy: 6.000 ảnh Base CIFAR-100 + toàn bộ ảnh test SVHN (10 lớp)
    _, cifar_base_test = cifar_dataset.get_session_data(session=0)
    svhn_all_test_idx = list(range(len(svhn_test)))
    svhn_remapped_test = RemappedLabelDataset(
        svhn_test, svhn_all_test_idx, label_offset=60
    )
    combined_test = torch.utils.data.ConcatDataset([cifar_base_test, svhn_remapped_test])
    combined_test_loader = DataLoader(
        combined_test, batch_size=batch_size, shuffle=False, num_workers=2
    )

    results_by_alpha = {}
    base_norm = F.normalize(base_prototypes, p=2, dim=1)

    for alpha in alphas:
        seed_metrics = []
        s_max_values = []

        for s in seeds:
            rng = np.random.default_rng(s)
            model.fc.weight.data[:60] = base_norm

            # Chạy 2 phiên tăng dần (mỗi phiên 5 lớp SVHN, 5-shot) -> tổng 70 lớp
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

                # Ghi nhận độ tương đồng cực đại s_n^max với 60 lớp Base
                new_norm = F.normalize(new_raw, p=2, dim=1)
                cos_sim = torch.matmul(new_norm, base_norm.T)
                s_max_values.extend(cos_sim.max(dim=1).values.cpu().tolist())

                calibrated = calibrate_new_prototypes(
                    base_prototypes=base_prototypes,
                    new_raw_prototypes=new_raw,
                    alpha=alpha,
                    tau=tau,
                )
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

        summary_stats = {}
        for key in ["avg_acc", "base_acc", "new_acc", "hmean"]:
            vals = [m[key] for m in seed_metrics]
            summary_stats[f"{key}_mean"] = round(float(np.mean(vals)), 4)
            summary_stats[f"{key}_std"] = round(float(np.std(vals)), 4)

        summary_stats["mean_s_max"] = round(float(np.mean(s_max_values)), 4)
        summary_stats["per_seed"] = {
            str(seeds[i]): seed_metrics[i] for i in range(len(seeds))
        }
        results_by_alpha[str(alpha)] = summary_stats

    return results_by_alpha


def run_exp1b_semantic_split(
    model: ResNet20CIFAR,
    cifar_dataset: CIFARDatasetFSCIL,
    base_prototypes: torch.Tensor,
    alphas: List[float],
    tau: float,
    batch_size: int,
    device: torch.device,
) -> Dict:
    """Thực nghiệm 1B: Phân tầng 40 lớp mới CIFAR-100 theo khoảng cách ngữ nghĩa.

    Đo độ tương đồng cực đại s_n^max = max_b cos(c_n, c_b) của 40 lớp mới (60..99),
    chia thành 4 nhóm tứ phân vị (Q1 thấp nhất -> Q4 cao nhất) và đo độ chênh
    Delta_NAcc(alpha) = NAcc(alpha) - NAcc(0.0).

    Args:
        model (ResNet20CIFAR): Mô hình ResNet-20 đã khóa eval().
        cifar_dataset (CIFARDatasetFSCIL): Bộ quản lý dữ liệu CIFAR-100.
        base_prototypes (torch.Tensor): Prototypes 60 lớp cơ sở, shape (60, 64).
        alphas (List[float]): Danh sách hệ số hiệu chuẩn cần khảo sát.
        tau (float): Hệ số nhiệt độ Cosine/Softmax.
        batch_size (int): Kích thước batch suy luận.
        device (torch.device): Thiết bị tính toán.

    Returns:
        Dict: Kết quả theo từng tứ phân vị ngữ nghĩa và từng lớp mới.
    """
    # Rút trích raw prototypes 5-shot cho toàn bộ 40 lớp mới (60..99)
    all_new_raw = torch.zeros((40, model.feature_dim), device=device)
    for sess in range(1, 9):
        support_set, _ = cifar_dataset.get_session_data(session=sess, ways=5, shots=5)
        support_loader = DataLoader(
            support_set, batch_size=25, shuffle=False, num_workers=2
        )
        start_cls = 60 + (sess - 1) * 5
        end_cls = start_cls + 5
        raw_protos = compute_raw_prototypes(
            model=model,
            dataloader=support_loader,
            num_classes=end_cls,
            device=device,
        )
        all_new_raw[start_cls - 60 : end_cls - 60] = raw_protos[start_cls:end_cls]

    base_norm = F.normalize(base_prototypes, p=2, dim=1)
    new_norm = F.normalize(all_new_raw, p=2, dim=1)

    # Tính s_n^max và entropy trọng số Softmax (Eq. 5-6) cho từng lớp mới
    cos_matrix = torch.matmul(new_norm, base_norm.T)  # shape: (40, 60)
    s_max_per_class = cos_matrix.max(dim=1).values.cpu().numpy()
    weights = F.softmax(cos_matrix * tau, dim=1)
    entropy_per_class = (
        -(weights * torch.log(weights.clamp(min=1e-12))).sum(dim=1).cpu().numpy()
    )

    # Sắp xếp 40 lớp tăng dần theo s_n^max và chia 4 tứ phân vị (mỗi nhóm 10 lớp)
    sorted_indices = np.argsort(s_max_per_class)
    quartiles = {
        "Q1_lowest_sim": sorted_indices[0:10].tolist(),
        "Q2_low_mid_sim": sorted_indices[10:20].tolist(),
        "Q3_high_mid_sim": sorted_indices[20:30].tolist(),
        "Q4_highest_sim": sorted_indices[30:40].tolist(),
    }

    _, full_test_set = cifar_dataset.get_session_data(session=8, ways=5, shots=5)
    full_test_loader = DataLoader(
        full_test_set, batch_size=batch_size, shuffle=False, num_workers=2
    )

    results_by_alpha = {}
    uncalibrated_quartile_acc = {}

    for alpha in alphas:
        model.fc.weight.data[:60] = base_norm
        calibrated_all = calibrate_new_prototypes(
            base_prototypes=base_prototypes,
            new_raw_prototypes=all_new_raw,
            alpha=alpha,
            tau=tau,
        )
        model.fc.weight.data[60:100] = calibrated_all

        preds, targets = predict_all(
            model=model,
            loader=full_test_loader,
            active_classes=100,
            device=device,
        )
        overall_metrics = compute_fscil_metrics(
            preds=preds, targets=targets, num_base_classes=60
        )

        # Tính độ chính xác riêng trên từng lớp mới (60..99)
        per_class_acc = {}
        for rel_idx in range(40):
            cls_id = 60 + rel_idx
            mask = targets == cls_id
            acc = (preds[mask] == targets[mask]).float().mean().item() * 100.0
            per_class_acc[rel_idx] = round(acc, 4)

        quartile_summary = {}
        for q_name, rel_idx_list in quartiles.items():
            q_acc = float(np.mean([per_class_acc[i] for i in rel_idx_list]))
            q_s_max = float(np.mean([s_max_per_class[i] for i in rel_idx_list]))
            if alpha == 0.0:
                uncalibrated_quartile_acc[q_name] = q_acc
            delta_nacc = q_acc - uncalibrated_quartile_acc[q_name]

            quartile_summary[q_name] = {
                "class_ids": [60 + i for i in rel_idx_list],
                "mean_s_max": round(q_s_max, 4),
                "nacc": round(q_acc, 4),
                "delta_nacc_vs_alpha0": round(delta_nacc, 4),
            }

        results_by_alpha[str(alpha)] = {
            "overall": overall_metrics,
            "quartiles": quartile_summary,
            "per_novel_class": [
                {
                    "class_id": 60 + i,
                    "s_max": round(float(s_max_per_class[i]), 4),
                    "weight_entropy": round(float(entropy_per_class[i]), 4),
                    "acc": per_class_acc[i],
                }
                for i in range(40)
            ],
        }

    return results_by_alpha


def main(args: argparse.Namespace) -> None:
    """Điều phối chạy Thực nghiệm 1A & 1B, log lên W&B và xuất JSON chuẩn.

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
    alphas = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9]
    ood_seeds = [args.seed, args.seed + 1, args.seed + 2]

    run = wandb.init(
        entity=args.wandb_entity,
        project=args.wandb_project,
        name=f"lab2-exp1-ood-semantic-seed{args.seed}",
        tags=["lab2", "ood", "semantic-split"],
        config={**vars(args), "alphas": alphas, "ood_seeds": ood_seeds},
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

    print(">>> Đang chạy Exp 1A: Cross-Domain OOD Stress Test (CIFAR-100 -> SVHN)...")
    exp1a_data = run_exp1a_svhn_ood(
        model=model,
        cifar_dataset=cifar_dataset,
        base_prototypes=base_prototypes,
        alphas=alphas,
        tau=args.tau,
        seeds=ood_seeds,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        device=device,
    )

    print(">>> Đang chạy Exp 1B: Controlled Semantic-Distance Quartile Split...")
    exp1b_data = run_exp1b_semantic_split(
        model=model,
        cifar_dataset=cifar_dataset,
        base_prototypes=base_prototypes,
        alphas=alphas,
        tau=args.tau,
        batch_size=args.batch_size,
        device=device,
    )

    # Log metrics chính lên W&B
    for alpha_str, stats in exp1a_data.items():
        wandb.log({
            "alpha": float(alpha_str),
            "exp1a/svhn_nacc_mean": stats["new_acc_mean"],
            "exp1a/svhn_avg_acc_mean": stats["avg_acc_mean"],
            "exp1a/svhn_hmean_mean": stats["hmean_mean"],
        })
    for alpha_str, stats in exp1b_data.items():
        wandb.log({
            "alpha": float(alpha_str),
            "exp1b/Q1_delta_nacc": stats["quartiles"]["Q1_lowest_sim"]["delta_nacc_vs_alpha0"],
            "exp1b/Q4_delta_nacc": stats["quartiles"]["Q4_highest_sim"]["delta_nacc_vs_alpha0"],
        })

    meta = {
        "wandb_run_id": run.id,
        "wandb_run_url": run.url,
        "seed": args.seed,
        "tau": args.tau,
        "alphas": alphas,
    }

    exp1a_path = os.path.join(args.output_dir, "exp1_ood_svhn.json")
    with open(exp1a_path, "w", encoding="utf-8") as f:
        json.dump({"metadata": {**meta, "ood_seeds": ood_seeds}, "results": exp1a_data}, f, indent=2)

    exp1b_path = os.path.join(args.output_dir, "exp1_semantic_split.json")
    with open(exp1b_path, "w", encoding="utf-8") as f:
        json.dump({"metadata": meta, "results": exp1b_data}, f, indent=2)

    print(f"Đã xuất thành công:\n  - {exp1a_path}\n  - {exp1b_path}")
    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Lab 2 Exp 1A & 1B: OOD & Semantic-Distance Stress Test for TEEN"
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