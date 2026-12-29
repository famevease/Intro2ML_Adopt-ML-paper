import os

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms


class CIFARDatasetFSCIL:
    """Quản lý và chia tập dữ liệu CIFAR-100 theo chuẩn FSCIL (60 base + 8x5 incremental).

    Attributes:
        root (str): Thư mục lưu trữ dữ liệu CIFAR-100.
        seed (int): Hạt giống ngẫu nhiên dùng để bốc 5 mẫu/lớp ở các incremental session.
    """

    def __init__(self, root: str = "./data", seed: int = 2026) -> None:
        """Khởi tạo bộ quản lý dữ liệu CIFAR-100 theo giao thức FSCIL (Section 3.1 & 6.1.1).

        Hiện thực hóa giao thức chia dữ liệu FSCIL trên CIFAR-100 (60 lớp cơ sở +
        8 phiên 5-way 5-shot rời nhãn) theo Section 3.1 & Section 6.1.1 của bài báo
        TEEN (Wang et al., NeurIPS 2023). Các chi tiết không nêu rõ trong bài báo
        (thứ tự nhãn 0..99 của torchvision, hằng số chuẩn hóa và phép biến đổi
        RandomCrop(32, padding=4) + RandomHorizontalFlip()) được cài đặt theo thông lệ
        PyTorch.

        Args:
            root (str): Đường dẫn thư mục lưu trữ dữ liệu CIFAR-100 (mặc định: "./data").
            seed (int): Hạt giống ngẫu nhiên cố định việc bốc mẫu 5-shot (mặc định: 2026).

        Returns:
            None
        """
        self.root = root
        self.seed = seed

        # Chuẩn hóa theo mean và std tiêu chuẩn của CIFAR-100
        self.mean = (0.5071, 0.4867, 0.4408)
        self.std = (0.2675, 0.2565, 0.2761)

        self.train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std),
        ])

        self.test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(self.mean, self.std),
        ])

        # Tải bộ dữ liệu gốc (train có augmentation, train_raw không augmentation để rút trích prototype)
        self.train_aug_set = datasets.CIFAR100(
            root=self.root, train=True, download=True, transform=self.train_transform
        )
        self.train_clean_set = datasets.CIFAR100(
            root=self.root, train=True, download=False, transform=self.test_transform
        )
        self.test_set = datasets.CIFAR100(
            root=self.root, train=False, download=True, transform=self.test_transform
        )

        self.train_targets = np.array(self.train_clean_set.targets)
        self.test_targets = np.array(self.test_set.targets)

    def get_session_data(
        self, session: int, ways: int = 5, shots: int = 5
    ) -> tuple[Dataset, Dataset]:
        """Lấy tập dữ liệu huấn luyện (support) và kiểm thử (query) cho từng session.

        Args:
            session (int): Chỉ số session từ 0 (Base) đến 8 (Incremental cuối).
            ways (int): Số lớp mới mỗi incremental session. Mặc định là 5.
            shots (int): Số ảnh mẫu mỗi lớp mới. Mặc định là 5.

        Returns:
            tuple[Dataset, Dataset]: (train_subset, test_subset) tương ứng của session.
        """
        if session == 0:
            # Session 0: Toàn bộ 500 ảnh train và 100 ảnh test của 60 lớp đầu (0..59)
            train_idx = np.where(self.train_targets < 60)[0]
            test_idx = np.where(self.test_targets < 60)[0]
            return Subset(self.train_aug_set, train_idx), Subset(self.test_set, test_idx)

        # Incremental Session (1..8): Mỗi session thêm 5 lớp mới, mỗi lớp 5 ảnh
        start_class = 60 + (session - 1) * ways
        end_class = start_class + ways
        rng = np.random.default_rng(self.seed + session)

        support_indices = []
        for cls_id in range(start_class, end_class):
            cls_indices = np.where(self.train_targets == cls_id)[0]
            chosen = rng.choice(cls_indices, size=shots, replace=False)
            support_indices.extend(chosen.tolist())

        # Tập test đánh giá trên TOÀN BỘ các lớp đã gặp từ Session 0 đến hiện tại
        test_idx = np.where(self.test_targets < end_class)[0]

        return Subset(self.train_clean_set, support_indices), Subset(self.test_set, test_idx)


class _CachedNumpyImageDataset(Dataset):
    """Dataset đọc ảnh 84x84 uint8 đã cache sẵn trong RAM (tránh giải mã JPEG lặp lại)."""

    def __init__(self, images: np.ndarray, targets: np.ndarray, transform=None) -> None:
        self.images = images
        self.targets = targets
        self.transform = transform

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, idx: int):
        img = Image.fromarray(self.images[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.targets[idx])


def _load_or_build_hf_cache(cache_dir: str, image_size: int = 84):
    """Tải ``timm/mini-imagenet`` và cache mảng uint8 (N, H, W, 3) ra đĩa 1 lần duy nhất."""
    os.makedirs(cache_dir, exist_ok=True)
    train_img_p = os.path.join(cache_dir, f"train_imgs_{image_size}.npy")
    train_lbl_p = os.path.join(cache_dir, f"train_lbls_{image_size}.npy")
    test_img_p = os.path.join(cache_dir, f"test_imgs_{image_size}.npy")
    test_lbl_p = os.path.join(cache_dir, f"test_lbls_{image_size}.npy")

    if all(os.path.exists(p) for p in (train_img_p, train_lbl_p, test_img_p, test_lbl_p)):
        print(f">>> Đang nạp miniImageNet cache {image_size}x{image_size} từ {cache_dir}...", flush=True)
        return (
            np.load(train_img_p),
            np.load(train_lbl_p),
            np.load(test_img_p),
            np.load(test_lbl_p),
        )

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Không tìm thấy thư mục local 'mini_imagenet/{train,test}' và chưa cài gói "
            "'datasets' của HuggingFace. Hãy chạy `pip install datasets` để tự động tải "
            "'timm/mini-imagenet'."
        ) from exc

    hf_ds = load_dataset("timm/mini-imagenet", cache_dir=cache_dir)
    eval_split_name = "test" if "test" in hf_ds else "validation"

    def _pack_split(split, name: str):
        n = len(split)
        print(f">>> Đang resize & cache {name} ({n} ảnh -> {image_size}x{image_size})...", flush=True)
        imgs = np.empty((n, image_size, image_size, 3), dtype=np.uint8)
        lbls = np.empty(n, dtype=np.int64)
        for i, item in enumerate(split):
            im = item["image"].convert("RGB").resize((image_size, image_size), Image.BILINEAR)
            imgs[i] = np.asarray(im, dtype=np.uint8)
            lbls[i] = int(item["label"])
        return imgs, lbls

    tr_imgs, tr_lbls = _pack_split(hf_ds["train"], "train")
    te_imgs, te_lbls = _pack_split(hf_ds[eval_split_name], eval_split_name)

    np.save(train_img_p, tr_imgs)
    np.save(train_lbl_p, tr_lbls)
    np.save(test_img_p, te_imgs)
    np.save(test_lbl_p, te_lbls)
    print(f">>> Đã lưu xong miniImageNet cache tại {cache_dir}.", flush=True)
    return tr_imgs, tr_lbls, te_imgs, te_lbls


class MiniImageNetDatasetFSCIL:
    """Quản lý và chia tập dữ liệu miniImageNet theo chuẩn FSCIL (60 base + 8x5 incremental).

    Hiện thực hóa giao thức miniImageNet tại Section 6.1.1 của bài báo TEEN (NeurIPS 2023):
    - 100 lớp ảnh RGB kích thước 84x84 (500 ảnh train / 50-100 ảnh test mỗi lớp).
    - Session 0: 60 lớp cơ sở (0..59).
    - Session 1..8: mỗi phiên thêm 5 lớp mới (5-way K-shot), đánh giá tích lũy trên 60 + 5*s lớp.

    Hỗ trợ hai nguồn nạp dữ liệu tự động:
    1. Thư mục cục bộ ``<root>/mini_imagenet/{train,test}`` (hoặc ``{train,val}``) theo chuẩn ImageFolder.
    2. Tải tự động từ HuggingFace ``timm/mini-imagenet`` và cache mảng uint8 84x84 để huấn luyện nhanh.
    """

    def __init__(self, root: str = "./data", seed: int = 2026) -> None:
        self.root = root
        self.seed = seed

        self.mean = (0.485, 0.456, 0.406)
        self.std = (0.229, 0.224, 0.225)

        local_root = os.path.join(self.root, "mini_imagenet")
        local_train = os.path.join(local_root, "train")
        local_test = os.path.join(local_root, "test")
        if not os.path.isdir(local_test):
            local_test = os.path.join(local_root, "val")

        if os.path.isdir(local_train) and os.path.isdir(local_test):
            self.train_transform = transforms.Compose([
                transforms.Resize((84, 84)),
                transforms.RandomCrop(84, padding=8),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(self.mean, self.std),
            ])
            self.test_transform = transforms.Compose([
                transforms.Resize((84, 84)),
                transforms.ToTensor(),
                transforms.Normalize(self.mean, self.std),
            ])
            self.train_aug_set = datasets.ImageFolder(
                local_train, transform=self.train_transform
            )
            self.train_clean_set = datasets.ImageFolder(
                local_train, transform=self.test_transform
            )
            self.test_set = datasets.ImageFolder(
                local_test, transform=self.test_transform
            )
            self.train_targets = np.array(self.train_clean_set.targets)
            self.test_targets = np.array(self.test_set.targets)
        else:
            # Ảnh đã được resize sẵn về 84x84 trong cache uint8
            self.train_transform = transforms.Compose([
                transforms.RandomCrop(84, padding=8),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize(self.mean, self.std),
            ])
            self.test_transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(self.mean, self.std),
            ])
            cache_dir = os.path.join(self.root, "hf_mini_imagenet")
            tr_imgs, tr_lbls, te_imgs, te_lbls = _load_or_build_hf_cache(cache_dir, image_size=84)
            self.train_aug_set = _CachedNumpyImageDataset(
                tr_imgs, tr_lbls, transform=self.train_transform
            )
            self.train_clean_set = _CachedNumpyImageDataset(
                tr_imgs, tr_lbls, transform=self.test_transform
            )
            self.test_set = _CachedNumpyImageDataset(
                te_imgs, te_lbls, transform=self.test_transform
            )
            self.train_targets = tr_lbls
            self.test_targets = te_lbls

    def get_session_data(
        self, session: int, ways: int = 5, shots: int = 5
    ) -> tuple[Dataset, Dataset]:
        """Lấy tập dữ liệu huấn luyện (support) và kiểm thử (query) cho từng session (0..8)."""
        if session == 0:
            train_idx = np.where(self.train_targets < 60)[0]
            test_idx = np.where(self.test_targets < 60)[0]
            return Subset(self.train_aug_set, train_idx), Subset(self.test_set, test_idx)

        start_class = 60 + (session - 1) * ways
        end_class = start_class + ways
        rng = np.random.default_rng(self.seed + session)

        support_indices = []
        for cls_id in range(start_class, end_class):
            cls_indices = np.where(self.train_targets == cls_id)[0]
            chosen = rng.choice(cls_indices, size=shots, replace=False)
            support_indices.extend(chosen.tolist())

        test_idx = np.where(self.test_targets < end_class)[0]
        return Subset(self.train_clean_set, support_indices), Subset(self.test_set, test_idx)


def build_dataset(dataset_name: str, root: str = "./data", seed: int = 2026):
    """Khởi tạo bộ quản lý dữ liệu FSCIL theo tên bộ dữ liệu."""
    name = dataset_name.lower().replace("-", "").replace("_", "")
    if name == "cifar100":
        return CIFARDatasetFSCIL(root=root, seed=seed)
    if name == "miniimagenet":
        return MiniImageNetDatasetFSCIL(root=root, seed=seed)
    raise ValueError(f"Unsupported dataset '{dataset_name}'. Expected 'cifar100' or 'miniimagenet'.")