import os.path
import warnings

import numpy as np

from sklearn import metrics

warnings.filterwarnings('ignore')


def get_macro_auc_id(label_test, prob_test, num_classes):
    label_test = np.squeeze(label_test)
    prob_test = np.squeeze(prob_test)

    prc_true_p = []
    roc_true_p = []

    # 计算每一个类别的 PRC-ROC-FPR95
    label_ones = np.eye(num_classes)[label_test]
    for c in range(num_classes):
        # 真实标签位置的分类概率-对实际类 c 的打分（正例）与非类 c 的打分（负例）
        c_label = label_ones[:, c]
        c_score = prob_test[:, c]

        au_prc = metrics.average_precision_score(c_label, c_score)
        prc_true_p.append(au_prc)

        fpr, tpr, thresholds = metrics.roc_curve(c_label, c_score, pos_label=1)
        au_roc = metrics.auc(fpr, tpr)
        roc_true_p.append(au_roc)

    return prc_true_p, roc_true_p


if __name__ == '__main__':
    # 文件路径
    file_path_test = f"../results/IM-EDL/seed925/mnist/test/"

    # 读取测试集推理结果
    label_test = np.load(os.path.join(file_path_test, 'label_test.npy'))
    pred_test = np.load(os.path.join(file_path_test, 'pred_test.npy'))
    prob_test = np.load(os.path.join(file_path_test, 'prob_test.npy'))
    un_test = np.load(os.path.join(file_path_test, 'uncertainty_test.npy'))
    num_classes = prob_test.shape[1]

    # 类平均 auc
    prc_true_p, roc_true_p = get_macro_auc_id(label_test, prob_test, num_classes)

    print(f"PRC-trueP-mean = {np.mean(prc_true_p)}")
    print(f"ROC-trueP-mean = {np.nanmean(roc_true_p)}")
