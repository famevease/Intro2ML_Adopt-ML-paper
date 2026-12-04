import argparse
import json
import os
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from torchvision import datasets, transforms
import wandb

from src.calibration import calibrate_new_prototypes, compute_raw_prototypes
from src.dataset import CIFARDatasetFSCIL
from src.eval_incremental import predict_all
from src.models import ResNet20CIFAR
from src.utils import compute_fscil_metrics, seed_everything


class RemappedLabelDataset(Dataset):
    """Ánh xạ lại nhãn của tập OOD (0..9) sang dải nhãn tăng dần (60..69)."""

    def __init__(
        self, base_dataset: Dataset, indices: List[int], label_offset: int = 60
    ) -> None:
        """Khởi tạo bộ bọc Dataset cho tập OOD với độ dịch nhãn tăng dần.

        Args:
            base_dataset (Dataset): Tập dữ liệu gốc (FashionMNIST hoặc MNIST, nhãn 0..9).
            indices (List[int]): Danh sách chỉ số mẫu được chọn từ tập gốc.
            label_offset (int): Giá trị cộng thêm vào nhãn gốc (mặc định: 60).

        Returns:
            None
        """
        self.base_dataset = base_dataset
        self.indices = indices
        self.label_offset = label_offset

    def __len__(self) -> int:
        """Trả về số lượng mẫu trong tập con đã chọn.

        Returns:
            int: Số lượng phần tử của ``self.indices``.
        """
        return len(self.indices)

    def __getitem__(self, idx: int):
        """Lấy cặp (ảnh, nhãn_đã_ánh_xạ) tại vị trí ``idx``.

        Args:
            idx (int): Chỉ số phần tử cần truy xuất.

        Returns:
            tuple: Cặp ``(img, mapped_label)`` với nhãn đã cộng ``self.label_offset``.
        """
        img, label = self.base_dataset[self.indices[idx]]
        return img, int(label) + self.label_offset


def evaluate_grayscale_ood(
    dataset_name: str,
    train_ds: Dataset,
    test_ds: Dataset,
    cifar_dataset: CIFARDatasetFSCIL,
    model: ResNet20CIFAR,
    base_prototypes: torch.Tensor,
    alphas: List[float],
    tau: float,
    seeds: List[int],
    batch_size: int,
    device: torch.device,
) -> Dict:
    """Chạy kiểm chứng Extreme OOD trên một tập ảnh xám (FashionMNIST hoặc MNIST).

    Hiện thực hóa Equations (1), (5), (6), (7) của TEEN (Wang et al., NeurIPS 2023)
    trên thiết lập cross-domain 2 sessions (5-way 5-shot -> tổng 70 lớp active).

    Args:
        dataset_name (str): Tên tập dữ liệu OOD đang đánh giá.
        train_ds (Dataset): Tập huấn luyện OOD đã biến đổi sang chuẩn 3x32x32.
        test_ds (Dataset): Tập kiểm thử OOD đã biến đổi sang chuẩn 3x32x32.
        cifar_dataset (CIFARDatasetFSCIL): Bộ quản lý dữ liệu CIFAR-100 để lấy 60 lớp Base.
        model (ResNet20CIFAR): Mô hình ResNet-20 đã khóa trạng thái ``eval()``.
        base_prototypes (torch.Tensor): Prototypes của 60 lớp Base, shape (60, 64).
        alphas (List[float]): Danh sách cường độ hiệu chuẩn ``alpha`` cần khảo sát.
        tau (float): Hệ số nhiệt độ Cosine/Softmax (mặc định: 16.0).
        seeds (List[int]): Danh sách hạt giống bốc mẫu 5-shot để tính mean/std.
        batch_size (int): Kích thước batch suy luận.
        device (torch.device): Thiết bị tính toán (cuda hoặc cpu).

    Returns:
        Dict: Kết quả tổng hợp trung bình, độ lệch chuẩn, ``mean_s_max`` và độ chênh
            so với mốc ``alpha = 0.0`` theo từng giá trị ``alpha``.
    """
    train_labels = np.array(train_ds.targets, dtype=np.int64)
    _, cifar_base_test = cifar_dataset.get_session_data(session=0)

    ood_remapped_test = RemappedLabelDataset(
        test_ds, list(range(len(test_ds))), label_offset=60
    )
    combined_test = ConcatDataset([cifar_base_test, ood_remapped_test])
    combined_test_loader = DataLoader(
        combined_test, batch_size=batch_size, shuffle=False, num_workers=2
    )

    base_norm = F.normalize(base_prototypes, p=2, dim=1)
    results_by_alpha = {}

    uncal_nacc = 0.0
    uncal_bacc = 0.0
    uncal_avg = 0.0

    for alpha in alphas:
        seed_metrics = []
        s_max_values = []

        for s in seeds:
            rng = np.random.default_rng(s)
            model.fc.weight.data[:60] = base_norm
            model.fc.weight.data[60:].zero_()

            # 2 incremental sessions (mỗi phiên 5 lớp x 5 ảnh) -> 10 lớp mới (60..69)
            for sess in range(1, 3):
                cls_start = (sess - 1) * 5
                cls_end = sess * 5
                support_indices = []
                for cls_id in range(cls_start, cls_end):
                    idx_pool = np.where(train_labels == cls_id)[0]
                    chosen = rng.choice(idx_pool, size=5, replace=False)
                    support_indices.extend(chosen.tolist())

                support_ds = RemappedLabelDataset(
                    train_ds, support_indices, label_offset=60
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

        stats = {}
        for key in ["avg_acc", "base_acc", "new_acc", "hmean"]:
            vals = [m[key] for m in seed_metrics]
            stats[f"{key}_mean"] = round(float(np.mean(vals)), 4)
            stats[f"{key}_std"] = round(float(np.std(vals)), 4)

        if alpha == 0.0:
            uncal_nacc = stats["new_acc_mean"]
            uncal_bacc = stats["base_acc_mean"]
            uncal_avg = stats["avg_acc_mean"]

        stats["delta_nacc_vs_alpha0"] = round(stats["new_acc_mean"] - uncal_nacc, 4)
        stats["delta_bacc_vs_alpha0"] = round(stats["base_acc_mean"] - uncal_bacc, 4)
        stats["delta_avg_vs_alpha0"] = round(stats["avg_acc_mean"] - uncal_avg, 4)
        stats["mean_s_max"] = round(float(np.mean(s_max_values)), 4)
        results_by_alpha[str(alpha)] = stats

    return results_by_alpha


def main(args: argparse.Namespace) -> None:
    """Chạy thí nghiệm Extreme OOD (FashionMNIST & MNIST), log W&B và xuất JSON.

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
        name=f"lab2-draft-extreme-ood-seed{args.seed}",
        tags=["lab2", "extreme-ood-draft"],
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

    # Biến đổi ảnh xám 28x28 -> 3x32x32 chuẩn hóa theo phân phối CIFAR-100
    gray_to_cifar_transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(cifar_dataset.mean, cifar_dataset.std),
    ])

    print(">>> Đang tải & chạy Extreme OOD 1: FashionMNIST...")
    fmnist_train = datasets.FashionMNIST(
        root=args.data_dir, train=True, download=True, transform=gray_to_cifar_transform
    )
    fmnist_test = datasets.FashionMNIST(
        root=args.data_dir, train=False, download=True, transform=gray_to_cifar_transform
    )
    fmnist_res = evaluate_grayscale_ood(
        dataset_name="FashionMNIST",
        train_ds=fmnist_train,
        test_ds=fmnist_test,
        cifar_dataset=cifar_dataset,
        model=model,
        base_prototypes=base_prototypes,
        alphas=alphas,
        tau=args.tau,
        seeds=ood_seeds,
        batch_size=args.batch_size,
        device=device,
    )

    print(">>> Đang tải & chạy Extreme OOD 2: MNIST...")
    mnist_train = datasets.MNIST(
        root=args.data_dir, train=True, download=True, transform=gray_to_cifar_transform
    )
    mnist_test = datasets.MNIST(
        root=args.data_dir, train=False, download=True, transform=gray_to_cifar_transform
    )
    mnist_res = evaluate_grayscale_ood(
        dataset_name="MNIST",
        train_ds=mnist_train,
        test_ds=mnist_test,
        cifar_dataset=cifar_dataset,
        model=model,
        base_prototypes=base_prototypes,
        alphas=alphas,
        tau=args.tau,
        seeds=ood_seeds,
        batch_size=args.batch_size,
        device=device,
    )

    for a in alphas:
        a_str = str(a)
        wandb.log({
            "alpha": a,
            "fmnist/nacc_mean": fmnist_res[a_str]["new_acc_mean"],
            "fmnist/delta_nacc": fmnist_res[a_str]["delta_nacc_vs_alpha0"],
            "fmnist/bacc_mean": fmnist_res[a_str]["base_acc_mean"],
            "mnist/nacc_mean": mnist_res[a_str]["new_acc_mean"],
            "mnist/delta_nacc": mnist_res[a_str]["delta_nacc_vs_alpha0"],
            "mnist/bacc_mean": mnist_res[a_str]["base_acc_mean"],
        })

    out_path = os.path.join(args.output_dir, "exp1_ood_extreme.json")
    payload = {
        "metadata": {
            "wandb_run_id": run.id,
            "wandb_run_url": run.url,
            "seed": args.seed,
            "tau": args.tau,
            "alphas": alphas,
            "ood_seeds": ood_seeds,
        },
        "FashionMNIST": fmnist_res,
        "MNIST": mnist_res,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Đã xuất kết quả nháp Hướng 2 tại: {out_path}")
    wandb.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Draft Test (Direction 2): Extreme OOD Stress Test on FashionMNIST & MNIST"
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