"""快速训练 LSTM 模型（CPU ~8分钟，30 epochs）"""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import PoetryDataset, create_dataloaders, load_or_download_poetry
from src.model import PoetryLSTM
from src.train import Trainer
from src.generate import generate_multiple, compute_perplexity
from src.utils import plot_loss_curves, plot_gradient_histogram

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEVICE = 'cpu'

config = {
    'data_dir': os.path.join(BASE_DIR, 'data'),
    'checkpoint_dir': os.path.join(BASE_DIR, 'checkpoints'),
    'log_dir': os.path.join(BASE_DIR, 'logs'),
    'output_dir': os.path.join(BASE_DIR, 'outputs'),
    'model_type': 'lstm',
    'seq_length': 48,
    'batch_size': 128,
    'embed_dim': 256,
    'hidden_dim': 512,
    'num_layers': 2,
    'dropout': 0.3,
    'lr': 1e-3,
    'weight_decay': 1e-5,
    'grad_clip': 5.0,
    'val_split': 0.05,
    'sample_every': 5,
    'checkpoint_every': 10,
    'seed_text': '春风',
    'device': DEVICE,
}

print('=' * 60)
print('快速训练 LSTM 基础模型（30 epochs）')
print(f'设备: {DEVICE}')
print('=' * 60)

# 1. 加载数据
print('\n[Step 1/4] 加载数据集...')
poems = load_or_download_poetry(config['data_dir'])
dataset = PoetryDataset(poems, seq_length=config['seq_length'], min_freq=3)
train_loader, val_loader = create_dataloaders(dataset, batch_size=config['batch_size'], val_split=config['val_split'])
print(f'  词汇表大小: {dataset.vocab_size}')
print(f'  训练样本数: {len(train_loader.dataset)}')
print(f'  验证样本数: {len(val_loader.dataset)}')

# 保存词汇表
dataset.save_vocab(os.path.join(config['checkpoint_dir'], 'vocab.json'))

# 2. 构建模型
print('\n[Step 2/4] 构建 LSTM 模型...')
model = PoetryLSTM(
    vocab_size=dataset.vocab_size,
    embed_dim=config['embed_dim'],
    hidden_dim=config['hidden_dim'],
    num_layers=config['num_layers'],
    dropout=config['dropout'],
)
n_params = sum(p.numel() for p in model.parameters())
print(f'  参数量: {n_params:,}')

# 3. 训练
print('\n[Step 3/4] 开始训练...')
trainer = Trainer(model, train_loader, val_loader, config, DEVICE)

# 创建简易 vocab 对象用于 generate callback
class Vocab:
    def __init__(self, dataset):
        self.char2idx = dataset.char2idx
        self.idx2char = dataset.idx2char
        self.vocab_size = dataset.vocab_size
vocab = Vocab(dataset)

result = trainer.train(config.get('num_epochs', 30), generate_fn=generate_multiple, vocab=vocab)

# 4. 评估 & 可视化
print('\n[Step 4/4] 评估与可视化...')
ppl = compute_perplexity(model, val_loader, trainer.criterion, DEVICE)
print(f'  验证集困惑度 (Perplexity): {ppl:.2f}')

# 画损失曲线
plot_loss_curves(result['train_losses'], result['val_losses'],
                 os.path.join(config['output_dir'], 'loss_curve_lstm.png'))
print(f'  损失曲线已保存: outputs/loss_curve_lstm.png')

# 画梯度直方图
if result['grad_norms']:
    plot_gradient_histogram(result['grad_norms'],
                           os.path.join(config['output_dir'], 'grad_hist_lstm.png'))
    print(f'  梯度直方图已保存: outputs/grad_hist_lstm.png')

# 生成诗歌示例
print('\n' + '=' * 60)
print('诗歌生成示例')
print('=' * 60)
seeds = ['春风', '秋月', '山河', '花落', '云深', '明月', '江南']
for temp in [0.6, 0.8, 1.0]:
    print(f'\n--- Temperature = {temp} ---')
    poems = generate_multiple(model, vocab, DEVICE, seeds=seeds, length=40, temperature=temp)
    for i, p in enumerate(poems):
        print(f'  [{seeds[i]}] {p}')

print('\n训练完成！')
print(f'最佳模型已保存至: {config["checkpoint_dir"]}/best_model.pt')
