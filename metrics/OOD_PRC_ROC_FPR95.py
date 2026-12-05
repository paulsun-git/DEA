import os.path
import warnings

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn import metrics
from scipy.stats import gaussian_kde

warnings.filterwarnings('ignore')


def get_macro_auc_ood(un_test, un_ood):
    # 判断分类是否正确
    label = np.concatenate((np.array([0] * un_test.shape[0]), np.array([1] * un_ood.shape[0])))
    score = np.concatenate((un_test, un_ood))

    fpr, tpr, _ = metrics.roc_curve(label, score, pos_label=1)
    au_roc = metrics.auc(fpr, tpr)
    au_prc = metrics.average_precision_score(label, score)

    return au_roc, au_prc


if __name__ == '__main__':
    # 文件路径
    file_path_test = f"../B-EDL/results/mnist/seed925/test/"
    file_path_ood = f"../B-EDL/results/mnist/seed925/ood/"

    # 读取测试集推理结果
    label_test = np.load(os.path.join(file_path_test, 'label_test.npy'))
    pred_test = np.load(os.path.join(file_path_test, 'pred_test.npy'))
    un_test = np.load(os.path.join(file_path_test, 'uncertainty_test.npy'))
    un_ood = np.load(os.path.join(file_path_ood, 'uncertainty_ood.npy'))

    roc_un, prc_un = get_macro_auc_ood(un_test, un_ood)

    print(f"PRC-un = {prc_un}")
    print(f"ROC-un = {roc_un}")
