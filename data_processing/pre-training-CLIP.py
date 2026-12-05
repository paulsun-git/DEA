import os
import torch
import open_clip

import numpy as np
import torch.nn.functional as F

from tqdm import tqdm
from sklearn.manifold import TSNE
from matplotlib import pyplot as plt


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ---------- 1. 加载 CLIP ----------
clip_model, _, clip_preprocess = (
    open_clip.create_model_and_transforms("ViT-B-16",
                                          pretrained="./pretrained/CLIP/open_clip_model.safetensors"))

clip_model = clip_model.to(device)
clip_model.eval()
for p in clip_model.parameters():
    p.requires_grad = False


# ---------- 2. 把 0-1 numpy -> [-1,1] tensor ----------
def numpy_to_tensor(x):
    """x: (N,3,224,224) 0.0-1.0 -> tensor [-1,1] on device"""
    x = torch.from_numpy(x).float() * 2.0 - 1.0        # 归一化到 [-1,1]
    # DINOv2 训练时用的是 ImageNet 均值方差，但官方 Demo 显示 *直接输入 [-1,1] 即可

    return x.to(device)


# ---------- 3. 提取函数 ----------
def extract_clip(imgs_np, labs_np, batch_size=200):
    """
    imgs_np: (N,3,224,224) float32 0.0~1.0
    labs_np: (N,)
    return: feats_np (N,512), labs_np
    """
    N = imgs_np.shape[0]
    feats = []

    for i in tqdm(range(0, N, batch_size), desc='CLIP extract'):
        xb = numpy_to_tensor(imgs_np[i:i+batch_size]).to(device)
        if xb.size(2) != 224 or xb.size(3) != 224:
            xb = F.interpolate(xb, size=(224, 224), mode='bilinear', align_corners=False)

        with torch.no_grad():
            # print('xb', xb.size())
            feat = clip_model.encode_image(xb)  # (B,512)
            feat = feat / feat.norm(dim=-1, keepdim=True)
            # print('feat', feat.size())

        feats.append(feat.cpu().numpy())

    feats_np = np.concatenate(feats, axis=0).astype(np.float32)

    return feats_np, labs_np


def get_feats_labs(dir_dataset, name_dataset):
    features, labels = [], []

    batch_dirs = os.listdir(os.path.join(dir_dataset, 'train'))
    for batch_dir in batch_dirs:
        file_names = os.listdir(os.path.join(dir_dataset, 'train', batch_dir))
        for file_name in file_names:
            file_path = os.path.join(dir_dataset, 'train', batch_dir, file_name)
            data = np.load(file_path)
            train_X = data['data']
            train_Y = data['labels']
            if name_dataset in ["spots-10"]:
                train_X = np.concatenate([train_X] * 3, axis=1)

            feats, labs = extract_clip(train_X, train_Y)

            features.append(feats)
            labels.append(labs)

    features = np.concatenate(features, axis=0)
    labels = np.concatenate(labels, axis=0)

    return features, labels


def feats_distribution(feats, labs, file_name):
    # 初始化 TSNE 对象
    tsne = TSNE(n_components=2)

    # 执行 t-SNE 降维
    tsne_results = tsne.fit_transform(feats)

    # 可视化 t-SNE 结果
    colors = ['#FF0000', '#00FF00', '#0000FF', '#FFA500', '#A52A2A', '#5F9EA0', '#D2691E', '#FF4500', '#2E8B57', '#11E2A6']

    # 绘制每一个类别散点结果
    plt.figure(figsize=(10, 10))
    unique_labs = np.unique(labs)
    num_cls = len(unique_labs)
    for i, lab in enumerate(unique_labs):
        mask = labs == lab
        plt.scatter(tsne_results[mask, 0], tsne_results[mask, 1], c=[colors[i]], s=15, label=f"class {lab}", alpha=0.7)

    plt.legend()
    plt.title(f"t-SNE-features")
    plt.savefig(f'./results/{file_name}.svg', format='svg')
    plt.savefig(f'./results/{file_name}.png')
    plt.show()


if __name__ == '__main__':
    # ------------------------------- cifar-10    -------------------------------
    print("---------------- cifar-10 ----------------")
    dir_dataset = "D:\\datasets\\imbalanced-dataset\\cifar-10\\imbalance\\"
    features, labels = get_feats_labs(dir_dataset, name_dataset="cifar-10")
    print("features  :", features.shape, features.dtype)
    print("labels    :", labels.shape, labels.dtype)
    feats_distribution(features, labels, 'clip_features_cifar-10')
    np.savez_compressed(os.path.join('./results/clip_features_cifar-10.npz'), features=features, labels=labels)

    # ------------------------------- spots-10    -------------------------------
    print("---------------- spots-10 ----------------")
    dir_dataset = "D:\\datasets\\imbalanced-dataset\\spots-10\\imbalance\\"
    features, labels = get_feats_labs(dir_dataset, name_dataset="spots-10")
    print("features  :", features.shape, features.dtype)
    print("labels    :", labels.shape, labels.dtype)
    feats_distribution(features, labels, 'clip_features_spots-10')
    np.savez_compressed(os.path.join('./results/clip_features_spots-10.npz'), features=features, labels=labels)

    # ------------------------------- caltech-101 -------------------------------
    print("---------------- caltech-101 ----------------")
    dir_dataset = "D:\\datasets\\imbalanced-dataset\\caltech-101\\imbalance\\"
    features, labels = get_feats_labs(dir_dataset, name_dataset="caltech-101")
    print("features  :", features.shape, features.dtype)
    print("labels    :", labels.shape, labels.dtype)
    np.savez_compressed(os.path.join('./results/clip_features_caltech-101.npz'), features=features, labels=labels)

    # ------------------------------- caltech-256 -------------------------------
    print("---------------- caltech-256 ----------------")
    dir_dataset = "D:\\datasets\\imbalanced-dataset\\caltech-256\\imbalance\\"
    features, labels = get_feats_labs(dir_dataset, name_dataset="caltech-256")
    print("features  :", features.shape, features.dtype)
    print("labels    :", labels.shape, labels.dtype)
    np.savez_compressed(os.path.join('./results/clip_features_caltech-256.npz'), features=features, labels=labels)

