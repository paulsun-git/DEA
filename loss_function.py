import json
import torch
import numpy as np
import torch.nn.functional as F


def compute_intra_trace(feats, labs):
    """
    计算每个类的类内协方差矩阵的迹（trace）

    参数
    ----
    feats : ndarray, shape (N, d)
        样本特征矩阵
    labs : ndarray, shape (N,)
        样本标签（0 ~ K-1）

    返回
    ----
    intra_trace : ndarray, shape (K,)
        每个类的类内协方差矩阵的迹
    """
    labs = np.asarray(labs, dtype=int)
    K = labs.max() + 1
    intra_trace = np.zeros(K, dtype=np.float32)

    for k in range(K):
        idx = labs == k
        if idx.sum() < 2:  # 样本数不足，无法计算协方差
            intra_trace[k] = 0.0
            continue
        X_k = feats[idx]
        cov_k = np.cov(X_k, rowvar=False, bias=False)
        intra_trace[k] = np.trace(cov_k)

    return intra_trace


def compute_inter_centroid(feats, labs, mode='euclidean'):
    """
    计算以类中心（原型向量）为基础的类间距离矩阵

    参数
    ----
    feats : ndarray, shape (N, d)
        样本特征矩阵
    labs : ndarray, shape (N,)
        样本标签（0 ~ K-1）

    返回
    ----
    inter_centroid : ndarray, shape (K, K)
        对称矩阵，inter_centroid[i, j] 为类 i 与类 j 中心之间的欧氏距离
    """
    labs = np.asarray(labs, dtype=int)
    K = labs.max() + 1
    centroids = np.zeros((K, feats.shape[1]), dtype=feats.dtype)
    inter_centroid = np.zeros((K, K), dtype=np.float32)

    # 计算各类中心
    for k in range(K):
        centroids[k] = feats[labs == k].mean(axis=0)

    for i in range(K):
        for j in range(i, K):
            if mode == 'euclidean':
                # 计算类中心之间的欧氏距离
                d = np.linalg.norm(centroids[i] - centroids[j])
            elif mode == 'cosine':
                # 计算类中心之间的余弦距离
                dot = np.dot(centroids[i], centroids[j])
                norm_i = np.linalg.norm(centroids[i])
                norm_j = np.linalg.norm(centroids[j])
                if norm_i == 0 or norm_j == 0:
                    d = 0.0 if i == j else 1.0
                else:
                    cosine_sim = dot / (norm_i * norm_j)
                    cosine_sim = np.clip(cosine_sim, -1.0, 1.0)
                    d = 1.0 - cosine_sim
            elif mode == 'manhattan':
                # 计算类中心之间的曼哈顿距离
                d = np.sum(np.abs(centroids[i] - centroids[j]))
            else:
                raise ValueError(f"不支持的 mode 参数: '{mode}'，可选值为 'euclidean', 'cosine', 'manhattan'")

            inter_centroid[i, j] = inter_centroid[j, i] = d

    return inter_centroid


def compute_difficulty(intra_trace, inter_centroid):
    """
    综合类内迹与类中心距离，计算每个类的分类难度

    难度指标：
        difficulty[k] = intra_trace[k] / min_{j≠k} inter_centroid[k, j]

    参数
    ----
    feats, labs : 同上

    返回
    ----
    difficulty : ndarray, shape (K,)
        每个类的分类难度（越大越难分）
    """
    K = intra_trace.shape[0]
    difficulty = np.zeros(K, dtype=np.float32)

    for k in range(K):
        # 去掉对角线后取最小类中心距离
        inter_k = inter_centroid[k]
        inter_k = np.delete(inter_k, k)
        min_inter = inter_k.min() if len(inter_k) else 1.0  # 避免除零
        difficulty[k] = (intra_trace[k] / min_inter)

    return difficulty


def get_dc(data_name, pretrained, mode):
    # 从JSON文件加载所有dc值
    try:
        with open(f"./config/dc_{pretrained}_{mode}.json", "r", encoding="utf-8") as f:
            dc_data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        raise RuntimeError(f'Read File \'./config/dc_{pretrained}_{mode}.json\' Error: {e}')

    # 检查数据集名称是否有效
    if data_name not in dc_data:
        raise ValueError(f'Key-data_name = \'{data_name}\' not in \'dc_{pretrained}_{mode}.json\'')

    # 转换为torch tensor返回
    dc = torch.tensor(dc_data[data_name])
    return dc


def get_eta(data_name):
    try:
        with open('./config/eta.json', 'r', encoding='utf-8') as f:
            data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError) as e:
        raise RuntimeError(f'Read File \'./config/eta.json\' Error: {e}')

    if data_name not in data:
        raise KeyError(f'Key-data_name = \'{data_name}\' not in \'eta.json\'')

    num = torch.tensor(data[data_name])
    eta = torch.sum(num) / num
    return eta


def get_device():
    """
    Get the Current Device
    """
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def get_loss(dcc, alpha, w, xi, label, epoch_num, mu, sigma, dataset_name, pretrained, mode):
    """
    Loss of Model
    """
    device = get_device()

    if dcc is not None:
        dcc = dcc.to(device)
    alpha = alpha.to(device)
    xi = xi.to(device)
    label = label.to(device)

    evidence = alpha - 1.0
    num_classes = evidence.shape[-1]

    # CE 损失
    prob = (evidence + 1.0) / (torch.sum(evidence, dim=-1, keepdim=True) + num_classes)
    A = - (label * torch.log(prob + 1e-7)).sum(-1)
    all_loss = A

    # 类损失加权
    labels = torch.argmax(label, dim=1)
    labels = labels.to(torch.int32)
    unique_labels = torch.unique(labels)

    dc = get_dc(dataset_name, pretrained, mode).to(device)

    sigma = torch.tensor(sigma, dtype=torch.float32)
    annealing_coef = torch.min(
        torch.tensor(1.0, dtype=torch.float32),
        torch.tensor(epoch_num / 20, dtype=torch.float32),
    )
    t = (torch.exp(annealing_coef * sigma) - 1) / (torch.exp(sigma) - 1)

    if dcc is not None:
        Dc = (dc * (1 - t) + dcc * t)
    else:
        Dc = (dc * (1 - t))

    # Dc = Dc ** 2
    # Dc = Dc / Dc.sum()

    loss = 0.0
    for lab in unique_labels:
        index = labels == lab
        item_loss = all_loss[index]
        it = torch.mean(item_loss)

        loss += (Dc[lab]) * it

    loss = loss / len(unique_labels)

    # 记忆校准模块约束项
    w_sum = torch.sum(w * label, dim=0)
    denom = label.sum(0).long()
    w_mean = w_sum[denom != 0] / denom[denom != 0]

    kl_w = (w_mean / torch.sum(w_mean)) + 1e-8
    kl_xi = (xi[denom != 0] / torch.sum(xi[denom != 0])) + 1e-8
    kl_ecm = F.kl_div(kl_w.log(), kl_xi, reduction='sum')

    # 总损失
    loss += mu * kl_ecm

    return loss
