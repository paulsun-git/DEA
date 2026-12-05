import os
import warnings

import numpy as np

from matplotlib import pyplot as plt
from sklearn import metrics

warnings.filterwarnings('ignore')


def get_brier(label_test, prob_test):
    N, C = prob_test.shape

    # 1. 整体 Brier 分数
    y_true_1hot = np.eye(C)[label_test]  # (N,C)
    overall = float(np.mean(np.sum((prob_test - y_true_1hot) ** 2, axis=1)))

    # 2. 每个类别的 Brier 分数
    per_class = []
    for c in range(C):
        # 该类样本掩码
        mask = (label_test == c)  # (N,)
        if mask.sum() == 0:  # 该类无样本
            per_class.append(np.nan)
            continue
        # 提取对应概率
        prob_c = prob_test[mask, c]  # (Nc,)
        # Brier 分数 = (1 - prob_c)^2 的均值
        brier_c = float(np.mean((1 - prob_c) ** 2))
        per_class.append(brier_c)

    # 3. 组装输出
    overall_brier = overall

    return per_class, overall_brier


def ece(prob, pred, label, nBin):
    """
    计算 ECE 所需数据

    :param prob: 测试数据置信度列表
    :param pred: 测试数据预测结果
    :param label: 测试数据实际标签
    :param nBin: 置信度分区数量
    :return: bars, num_bars, acc_bars, conf_bars, ECE
    """
    # Confidence 分区间
    bars = np.linspace(0, 1, nBin + 1)

    acc_bars = []
    num_bars = []
    conf_bars = []
    ECE = 0.0

    # 求 acc 和 conf
    for i in range(1, len(bars)):
        y_label = []
        y_pred = []
        y_prob = []
        for j in range(len(label)):
            conf = max(prob[j, :])
            if bars[i - 1] < conf <= bars[i]:
                y_label.append(label[j])
                y_pred.append(pred[j])
                y_prob.append(conf)

        if len(y_label) == 0:
            acc_bars.append(0.0)
            conf_bars.append(0.0)
            num_bars.append(0)
        else:
            acc_bars.append(metrics.accuracy_score(y_label, y_pred))
            conf_bars.append(sum(y_prob) / len(y_prob))
            num_bars.append(len(y_label))

    # 求 ECE
    for i in range(nBin):
        ECE += (num_bars[i] / len(label)) * (np.abs(acc_bars[i] - conf_bars[i]))

    return bars, num_bars, acc_bars, conf_bars, ECE


def get_ece(label_test, pred_test, prob_test, nBin, num_classes):
    # 初始化字典，用于存储每个类别 ECE 值
    ece_dict = {}
    for c in range(num_classes):
        indices = np.where(label_test == c)[0]
        c_label = label_test[indices]
        c_pred = pred_test[indices]
        c_prob = prob_test[indices]

        _, _, _, _, ECE = ece(c_prob, c_pred, c_label, nBin)
        ece_dict[c] = ECE

    # 结果转列表
    ece_list = list(ece_dict.values())

    # 整体的 ECE 值
    bars, num_bars, acc_bars, conf_bars, ECE = ece(prob_test, pred_test, label_test, nBin)
    ece_overall = {
        'bars': bars,
        'num_bars': num_bars,
        'acc_bars': acc_bars,
        'conf_bars': conf_bars,
        'ECE': ECE,
    }

    return ece_overall, ece_list


def plot_ece(bars, num_bars, acc_bars, num_samples, ECE, is_save=False, save_name='ECE', save_dir='./', is_show=False):
    """
    # 绘制 ECE 结果图

    :param bars: 置信度分区区间
    :param num_bars: 置信度分区数量
    :param acc_bars: 分区内正确率列表
    :param conf_bars: 分区内置信度列表
    :param ECE: ECE 值
    :param dataset_name: 数据集名称
    :param save: 是否保存结果图像
    :param c: 置否存在类别选择
    :return:
    """
    # 计算每个区间的宽度
    bar_widths = np.diff(bars)  # 计算相邻值之间的差值

    # 计算每个条形的中心位置
    bar_centers = bars[:-1] + bar_widths / 2

    # 创建绘图
    fig, axes = plt.subplots(nrows=2, ncols=1, figsize=(15, 10), gridspec_kw={'height_ratios': [3, 1]})

    axes[0].bar(bar_centers, bar_centers, width=bar_widths, color='#00d2fc', label='acc-expectation',
                align='center', edgecolor='black', alpha=0.8)
    axes[0].bar(bar_centers, acc_bars, width=bar_widths, color='#ff9671', label='acc-prediction',
                align='center', edgecolor='black', alpha=0.7)
    axes[0].plot(bar_centers, bar_centers, color='red', linestyle='--')

    axes[0].set_title(f'Expected Calibration Error, ece = {ECE:.5f}')
    axes[0].set_xticks(bars)
    axes[0].set_xlabel('Confidence')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()

    axes[1].bar(bar_centers, np.array(num_bars) / num_samples, width=bar_widths, color='#2c73d2', label='confidence',
                align='center', edgecolor='black', alpha=0.9)

    axes[1].set_title(f'Distribution of Confidence')
    axes[1].set_xticks(bars)
    axes[1].set_xlabel('Confidence')
    axes[1].set_ylabel('Proportion')
    axes[1].legend()

    # 显示图形
    plt.tight_layout()
    plt.legend()

    if is_save:
        plt.savefig(os.path.join(save_dir, f'{save_name}.svg'), format='svg')
        plt.savefig(os.path.join(save_dir, f'{save_name}.png'))
    if is_show:
        plt.show()


def plot_ece_brier_class(brier_list, ece_list, brier_overall, is_save=False, save_name='auc_scatter', save_dir='./', is_show=False):
    fig, axes = plt.subplots(1, 1, figsize=(5, 4))

    # 颜色和标记定义
    colors = ['tab:blue', 'tab:orange']
    markers = ['o', 's']
    labels = ['Brier', 'ECE']

    # 辅助函数：绘制散点图和趋势线
    def plot_single_series(ax, x_data, y_data, color, marker, label):
        n = len(y_data)
        x = np.arange(n) if x_data is None else x_data

        # 获取非nan的索引
        mask = ~np.isnan(y_data)
        valid_x = x[mask]
        valid_y = np.array(y_data)[mask]

        # 绘制散点
        ax.scatter(valid_x, valid_y, s=20, color=color, marker=marker, label=label, zorder=3)

        # 一阶线性回归趋势线（只在非nan数据上拟合）
        if len(valid_x) > 1:
            coeffs = np.polyfit(valid_x, valid_y, 1)
            trend_line = np.polyval(coeffs, x)
            ax.plot(x, trend_line, '--', linewidth=1.5, color=color, alpha=0.7, zorder=2)

    # 子图1: PRC散点图
    ax = axes
    plot_single_series(ax, None, brier_list, colors[0], markers[0], labels[0])
    plot_single_series(ax, None, ece_list, colors[1], markers[1], labels[1])
    ax.set_title(f'C-Brier={np.mean(brier_list):.4f},C-ECE={np.mean(ece_list):.4f},Overall-Brier={brier_overall:.4f}')
    ax.set_ylabel('Score')
    ax.set_xlabel('Class Label from \'0\' to \'C-1\'')
    ax.grid(True, linestyle='--', alpha=0.6)
    ax.set_xticks([])
    ax.legend()

    plt.tight_layout()
    if is_save:
        plt.savefig(os.path.join(save_dir, f'{save_name}.svg'), format='svg')
        plt.savefig(os.path.join(save_dir, f'{save_name}.png'))
    if is_show:
        plt.show()


if __name__ == '__main__':
    # 文件路径
    file_path_test = f"../results/IM-EDL/seed925/mnist/test/"

    # 读取测试集推理结果
    label_test = np.load(os.path.join(file_path_test, 'label_test.npy'))
    pred_test = np.load(os.path.join(file_path_test, 'pred_test.npy'))
    prob_test = np.load(os.path.join(file_path_test, 'prob_test.npy'))
    num_classes = prob_test.shape[1]

    # 计算整体 Brier 和各个类别的 Brier 分数
    brier, brier_overall = get_brier(label_test, prob_test)
    print(f'Brier-overall = {brier_overall}')
    print(f'Brier-mean = {np.mean(brier)}')

    # 计算整体 ECE 和各个类别的 ECE
    nBin = 30
    ece_overall, ece_list = get_ece(label_test, pred_test, prob_test, nBin, num_classes)

    bars = ece_overall['bars']
    num_bars = ece_overall['num_bars']
    acc_bars = ece_overall['acc_bars']
    conf_bars = ece_overall['conf_bars']
    ECE = ece_overall['ECE']

    print(f'ECE-overall = {ECE}')
    print(f'ECE-mean = {np.mean(ece_list)}')

    # 绘制结果图
    num_samples = len(label_test)
    plot_ece(bars, num_bars, acc_bars, num_samples, ECE, is_save=False, save_name='', save_dir='')
    plot_ece_brier_class(brier, ece_list, brier_overall, is_save=False, save_name='', save_dir='')

