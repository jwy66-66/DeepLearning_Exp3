"""实验三：可视化与工具函数"""
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
import os

# 设置中文字体
def setup_chinese_font():
    """尝试设置中文字体"""
    fonts = ['SimHei', 'Microsoft YaHei', 'STSong', 'WenQuanYi Micro Hei', 'Noto Sans CJK SC']
    for f in fonts:
        try:
            fm.findfont(f, fallback_to_default=False)
            plt.rcParams['font.sans-serif'] = [f, 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            return True
        except Exception:
            continue
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    return False

setup_chinese_font()


def plot_loss_curves(train_losses, val_losses, save_path='loss_curve.png'):
    """绘制训练和验证损失曲线"""
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))

    ax[0].plot(train_losses, label='Train Loss', color='#2E86AB', linewidth=1.5)
    ax[0].plot(val_losses, label='Validation Loss', color='#A23B72', linewidth=1.5)
    ax[0].set_xlabel('Epoch')
    ax[0].set_ylabel('Loss')
    ax[0].set_title('Training and Validation Loss')
    ax[0].legend()
    ax[0].grid(True, alpha=0.3)

    ax[1].plot(train_losses, label='Train Loss', color='#2E86AB', linewidth=1.5)
    ax[1].set_xlabel('Epoch')
    ax[1].set_ylabel('Loss (log scale)')
    ax[1].set_title('Training Loss (Log Scale)')
    ax[1].set_yscale('log')
    ax[1].legend()
    ax[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    return save_path


def plot_gradient_histogram(grad_norms, save_path='grad_hist.png'):
    """绘制梯度范数分布"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(grad_norms, linewidth=0.5, alpha=0.7, color='#F18F01')
    axes[0].set_xlabel('Training Step')
    axes[0].set_ylabel('Gradient Norm')
    axes[0].set_title('Gradient Norm over Training Steps')
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=np.mean(grad_norms), color='red', linestyle='--',
                    label=f'Mean: {np.mean(grad_norms):.4f}')
    axes[0].legend()

    axes[1].hist(grad_norms, bins=50, color='#C73E1D', alpha=0.7, edgecolor='black')
    axes[1].set_xlabel('Gradient Norm')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Gradient Norm Distribution')
    axes[1].axvline(x=np.mean(grad_norms), color='blue', linestyle='--',
                    label=f'Mean: {np.mean(grad_norms):.4f}')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    return save_path


def plot_hyperparameter_comparison(results, param_name, save_path='hp_compare.png'):
    """绘制超参数对比条形图"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    labels = [str(r['value']) for r in results]
    val_losses = [r['val_loss'] for r in results]
    perplexities = [r['perplexity'] for r in results]

    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(results)))

    axes[0].bar(labels, val_losses, color=colors, edgecolor='black')
    axes[0].set_xlabel(param_name)
    axes[0].set_ylabel('Best Validation Loss')
    axes[0].set_title(f'Validation Loss vs {param_name}')
    for i, v in enumerate(val_losses):
        axes[0].text(i, v + 0.01, f'{v:.4f}', ha='center', fontsize=9)

    axes[1].bar(labels, perplexities, color=colors, edgecolor='black')
    axes[1].set_xlabel(param_name)
    axes[1].set_ylabel('Perplexity')
    axes[1].set_title(f'Perplexity vs {param_name}')
    for i, v in enumerate(perplexities):
        axes[1].text(i, v + max(perplexities) * 0.01, f'{v:.1f}', ha='center', fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    return save_path
