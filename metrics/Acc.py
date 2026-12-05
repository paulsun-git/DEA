import warnings
import os.path

import numpy as np
import matplotlib.pyplot as plt

from sklearn import metrics
from matplotlib import gridspec

warnings.filterwarnings('ignore')


def get_acc(label, pred, p, un, num_classes):
    """
    计算绘制分类结果所需数据

    :param label: 样本标签
    :param pred: 样本分类结果
    :param p: 样本分类概率
    :param un: 样本分类不确定性
    """
    # 去除非必要维度防止广播
    label = np.squeeze(label)
    pred = np.squeeze(pred)
    p = np.squeeze(p)
    un = np.squeeze(un)

    # 计算整体正确率
    acc_overall = metrics.accuracy_score(label, pred)

    # 创建字典存储结果
    acc_dict = {}
    p_correct_dict = {}
    p_incorrect_dict = {}
    un_correct_dict = {}
    un_incorrect_dict = {}

    # 获取每个类别的信息
    for c in range(num_classes):
        c_indices = np.where(label == c)[0]
        c_label = label[c_indices]
        c_pred = pred[c_indices]
        c_p = p[c_indices]
        c_un = un[c_indices]

        # 判断分类是否正确
        is_correct = c_label == c_pred

        # 计算分类正确率
        acc = np.mean(is_correct)

        # 存储结果
        acc_dict[c] = acc
        p_correct_dict[c] = c_p[is_correct]
        p_incorrect_dict[c] = c_p[~is_correct]
        un_correct_dict[c] = c_un[is_correct]
        un_incorrect_dict[c] = c_un[~is_correct]

    return acc_overall, acc_dict, p_correct_dict, p_incorrect_dict, un_correct_dict, un_incorrect_dict


def plot_acc(acc_overall, acc_dict, p_correct_dict, p_incorrect_dict, un_correct_dict, un_incorrect_dict, is_save=False,
             save_name='Acc', save_dir='./', is_show=False):
    """
    绘制分类结果 样本-正确率-分类概率-不可信度 情况
    包含5个子图：
    1. p值各类散点分布
    2. p值各类箱型分布
    3. un值各类散点分布
    4. un值各类箱型分布
    5. accuracy柱状图 + 数值标签
    """
    # ---------- 0. 准备数据 ----------
    classes = sorted(acc_dict.keys())
    num_classes = len(classes)

    # --- 自适应尺寸：根据类别数动态计算图像宽度和散点/箱体宽度 ---
    base_fig_width = 10  # 基础宽度（类别较少时基本宽度）
    width_per_class = 0.6  # 每个类别额外增加的宽度
    fig_width = base_fig_width + num_classes * width_per_class
    fig_height = 15  # 高度保持不变（也可以适当增加）

    # ---------- 1. 建立画布 ----------
    fig = plt.figure(figsize=(fig_width, fig_height))
    gs = gridspec.GridSpec(5, 1, height_ratios=[2, 2, 2, 2, 1], hspace=0.2,
                           left=0.08, right=0.92, top=0.97, bottom=0.05)

    # --- 等宽区域划分：每个类别占据相同宽度的横轴区间 ---
    total_span = 1.0
    class_width = total_span / num_classes
    # 每个类别的左边界和右边界
    edges = np.linspace(0, 1, num_classes + 1)
    # 每个类别的中心位置
    class_centers = (edges[:-1] + edges[1:]) / 2

    # ---------- 2. 子图1: p值散点分布 ----------
    ax_prob = fig.add_subplot(gs[0])
    correct_x, correct_y = [], []
    incorrect_x, incorrect_y = [], []
    for idx, c in enumerate(classes):
        left, right = edges[idx], edges[idx + 1]
        # 正确样本
        y_vals = p_correct_dict[c]
        x_vals = left + (right - left) * np.random.rand(len(y_vals))
        if len(y_vals) > 0:
            correct_x.append(np.mean(x_vals))
            correct_y.append(np.mean(y_vals))
        ax_prob.scatter(x_vals, y_vals, c='blue', s=15, alpha=0.6, label='correct' if idx == 0 else "")
        # 错误样本
        y_vals = p_incorrect_dict[c]
        x_vals = left + (right - left) * np.random.rand(len(y_vals))
        if len(y_vals) > 0:
            incorrect_x.append(np.mean(x_vals))
            incorrect_y.append(np.mean(y_vals))
        ax_prob.scatter(x_vals, y_vals, c='red', s=15, alpha=0.9, label='incorrect' if idx == 0 else "")

    # 分隔虚线
    for x in edges[1:-1]:
        ax_prob.axvline(x, color='gray', linestyle='--', linewidth=0.8)

    ax_prob.set_title(f'Acc={acc_overall:.4f}, Acc_={np.mean(list(acc_dict.values())):.4f}')
    ax_prob.set_xlim(0, 1)
    ax_prob.set_ylim(-0.05, 1.05)
    ax_prob.set_ylabel('Probability')
    ax_prob.legend(loc='upper right')
    ax_prob.set_xticks(class_centers)
    ax_prob.set_xticklabels(classes, rotation=45 if num_classes > 8 else 0, ha='right')  # 类别多时旋转标签

    # ---------- 3. 子图2: p值箱型分布 ----------
    ax_box_p = fig.add_subplot(gs[1])
    q_top = 95
    q_bottom = 5
    for idx, c in enumerate(classes):
        left, right = edges[idx], edges[idx + 1]
        class_center = (left + right) / 2
        box_width = class_width * 0.35

        # p_correct_dict箱型
        if len(p_correct_dict[c]) > 0:
            p_correct_vals = np.array(p_correct_dict[c])
            p_correct_top = np.percentile(p_correct_vals, q_top)
            p_correct_bottom = np.percentile(p_correct_vals, q_bottom)
            p_correct_mean = p_correct_vals.mean()

            box_x = class_center - box_width / 2
            ax_box_p.bar(box_x, p_correct_top - p_correct_bottom, box_width,
                         bottom=p_correct_bottom, color='lightblue', alpha=0.7, zorder=2)
            ax_box_p.plot([box_x - box_width / 2, box_x + box_width / 2], [p_correct_mean, p_correct_mean],
                          color='darkblue', linewidth=2, zorder=3)

        # p_incorrect_dict箱型
        if len(p_incorrect_dict[c]) > 0:
            p_incorrect_vals = np.array(p_incorrect_dict[c])
            p_incorrect_top = np.percentile(p_incorrect_vals, q_top)
            p_incorrect_bottom = np.percentile(p_incorrect_vals, q_bottom)
            p_incorrect_mean = p_incorrect_vals.mean()

            box_x = class_center + box_width / 2
            ax_box_p.bar(box_x, p_incorrect_top - p_incorrect_bottom, box_width,
                         bottom=p_incorrect_bottom, color='lightcoral', alpha=0.7, zorder=1)
            ax_box_p.plot([box_x - box_width / 2, box_x + box_width / 2], [p_incorrect_mean, p_incorrect_mean],
                          color='darkred', linewidth=2, zorder=3)

    for x in edges[1:-1]:
        ax_box_p.axvline(x, color='gray', linestyle='--', linewidth=0.8)

    ax_box_p.set_xlim(0, 1)
    ax_box_p.set_ylim(-0.05, 1.05)
    ax_box_p.set_ylabel('Probability')
    ax_box_p.set_xticks(class_centers)
    ax_box_p.set_xticklabels(classes, rotation=45 if num_classes > 8 else 0, ha='right')
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='lightblue', alpha=0.7, label='correct'),
                       Patch(facecolor='lightcoral', alpha=0.7, label='incorrect')]
    ax_box_p.legend(handles=legend_elements, loc='upper right')

    # ---------- 4. 子图3: un值散点分布 ----------
    ax_un = fig.add_subplot(gs[2])
    for idx, c in enumerate(classes):
        left, right = edges[idx], edges[idx + 1]
        # 正确样本
        y_vals = un_correct_dict[c]
        x_vals = left + (right - left) * np.random.rand(len(y_vals))
        ax_un.scatter(x_vals, y_vals, c='blue', s=15, alpha=0.6, label='correct' if idx == 0 else "")
        # 错误样本
        y_vals = un_incorrect_dict[c]
        x_vals = left + (right - left) * np.random.rand(len(y_vals))
        ax_un.scatter(x_vals, y_vals, c='red', s=15, alpha=0.9, label='incorrect' if idx == 0 else "")

    for x in edges[1:-1]:
        ax_un.axvline(x, color='gray', linestyle='--', linewidth=0.8)

    ax_un.set_xlim(0, 1)
    ax_un.set_ylim(-0.05, 1.05)
    ax_un.set_ylabel('Uncertainty')
    ax_un.legend(loc='upper right')
    ax_un.set_xticks(class_centers)
    ax_un.set_xticklabels(classes, rotation=45 if num_classes > 8 else 0, ha='right')

    # ---------- 5. 子图4: un值箱型分布 ----------
    ax_box_un = fig.add_subplot(gs[3])
    for idx, c in enumerate(classes):
        left, right = edges[idx], edges[idx + 1]
        class_center = (left + right) / 2
        box_width = class_width * 0.35

        # un_correct_dict箱型
        if len(un_correct_dict[c]) > 0:
            un_correct_vals = np.array(un_correct_dict[c])
            un_correct_top = np.percentile(un_correct_vals, q_top)
            un_correct_bottom = np.percentile(un_correct_vals, q_bottom)
            un_correct_mean = un_correct_vals.mean()

            box_x = class_center - box_width / 2
            ax_box_un.bar(box_x, un_correct_top - un_correct_bottom, box_width,
                          bottom=un_correct_bottom, color='lightblue', alpha=0.7, zorder=2)
            ax_box_un.plot([box_x - box_width / 2, box_x + box_width / 2], [un_correct_mean, un_correct_mean],
                           color='darkblue', linewidth=2, zorder=3)

        # un_incorrect_dict箱型
        if len(un_incorrect_dict[c]) > 0:
            un_incorrect_vals = np.array(un_incorrect_dict[c])
            un_incorrect_top = np.percentile(un_incorrect_vals, q_top)
            un_incorrect_bottom = np.percentile(un_incorrect_vals, q_bottom)
            un_incorrect_mean = un_incorrect_vals.mean()

            box_x = class_center + box_width / 2
            ax_box_un.bar(box_x, un_incorrect_top - un_incorrect_bottom, box_width,
                          bottom=un_incorrect_bottom, color='lightcoral', alpha=0.7, zorder=1)
            ax_box_un.plot([box_x - box_width / 2, box_x + box_width / 2], [un_incorrect_mean, un_incorrect_mean],
                           color='darkred', linewidth=2, zorder=3)

    for x in edges[1:-1]:
        ax_box_un.axvline(x, color='gray', linestyle='--', linewidth=0.8)

    ax_box_un.set_xlim(0, 1)
    ax_box_un.set_ylim(-0.05, 1.05)
    ax_box_un.set_ylabel('Uncertainty')
    ax_box_un.set_xticks(class_centers)
    ax_box_un.set_xticklabels(classes, rotation=45 if num_classes > 8 else 0, ha='right')
    ax_box_un.legend(handles=legend_elements, loc='upper right')

    # ---------- 6. 子图5: accuracy 散点图+标签 ----------
    ax_acc = fig.add_subplot(gs[4])

    # 绘制散点
    ax_acc.scatter(class_centers, [acc_dict[c] for c in classes],
                   color='steelblue', marker='o', s=80, label='accuracy')

    # 在每个点正上方/正下方添加文本标签
    y_vals_acc = [acc_dict[c] for c in classes]
    y_min = min(y_vals_acc)
    y_max = max(y_vals_acc)
    mid_y = (y_min + y_max) / 2
    for c, acc_val in zip(classes, y_vals_acc):
        text = f'{acc_val * 100:.2f}%'
        # 根据y值相对中点的位置决定垂直偏移方向
        offset_y = 15 if acc_val < mid_y else -15
        ax_acc.annotate(text, (class_centers[classes.index(c)], acc_val),
                        textcoords="offset points", xytext=(0, offset_y),
                        ha='center', fontsize=9)

    y_min = max(y_min - 0.1, 0.0)
    y_max = min(y_max + 0.1, 1.0)
    margin = 0.01
    ax_acc.set_xlim(-margin, 1 + margin)
    ax_acc.set_ylim(y_min, y_max)
    ax_acc.set_ylabel('Accuracy')
    ax_acc.set_xlabel('Class')
    ax_acc.set_xticks(class_centers)
    ax_acc.set_xticklabels(classes, rotation=45 if num_classes > 8 else 0, ha='right')
    ax_acc.legend(loc='best')

    plt.tight_layout()
    if is_save:
        plt.savefig(os.path.join(save_dir, f'{save_name}.svg'), format='svg')
        plt.savefig(os.path.join(save_dir, f'{save_name}.png'))
    if is_show:
        plt.show()


def plot_acc_class(acc_dict, is_save=False, save_name='acc_scatter', save_dir='./', is_show=False):
    acc = list(acc_dict.values())

    fig, axes = plt.subplots(1, 1, figsize=(5, 3))

    # 颜色和标记定义
    colors = ['tab:blue', 'tab:orange', 'tab:green']
    markers = ['o', 's', '^']
    labels = ['acc', 'acc', 'acc']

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

    # 子图1: Acc 散点图
    ax = axes
    plot_single_series(ax, None, acc, colors[0], markers[0], labels[0])
    ax.set_title('Acc')
    ax.set_ylabel('accuracy')
    ax.set_xlabel('Class Label from \'0\' to \'C-1\'')
    ax.set_ylim(min(acc) - 0.1, max(acc) + 0.1)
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
    un_test = np.load(os.path.join(file_path_test, 'uncertainty_test.npy'))
    p_test = np.max(prob_test, axis=1)
    num_classes = prob_test.shape[1]

    # 计算整体分布所需数据
    acc_overall, acc_dict, p_correct_dict, p_incorrect_dict, un_correct_dict, un_incorrect_dict = (
        get_acc(label_test, pred_test, p_test, un_test, num_classes))
    print(f'Acc-overall = {acc_overall}')
    print(f'Acc-mean = {np.mean(list(acc_dict.values()))}')

    # 绘制结果图
    plot_acc(acc_overall, acc_dict, p_correct_dict, p_incorrect_dict, un_correct_dict, un_incorrect_dict, is_save=False,
             save_name='', save_dir='')
    plot_acc_class(acc_dict, is_save=False, save_name='', save_dir='')
