"""实验三：中文古诗词 LSTM 文本生成 —— 主入口
用法:
    python main.py --mode train          # 训练模型
    python main.py --mode generate       # 生成诗歌
    python main.py --mode tune           # 超参数调优
    python main.py --mode all            # 完整流程
"""
import os, sys, argparse, json, time
import torch

# 将 src 加入 Python 路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import PoetryDataset, create_dataloaders, load_or_download_poetry
from src.model import PoetryLSTM, PoetryBiLSTMAttention, create_model
from src.train import Trainer
from src.generate import (generate_poetry, generate_multiple,
                            beam_search_poetry, beam_search_multiple,
                            compute_perplexity)
from src.utils import plot_loss_curves, plot_gradient_histogram, plot_hyperparameter_comparison

# ---------- 配置 ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG = {
    'data_dir': os.path.join(BASE_DIR, 'data'),
    'checkpoint_dir': os.path.join(BASE_DIR, 'checkpoints'),
    'log_dir': os.path.join(BASE_DIR, 'logs'),
    'output_dir': os.path.join(BASE_DIR, 'outputs'),
    'model_type': 'lstm',          # 'lstm' 或 'attention'
    'decode': 'sample',             # 'sample' 或 'beam'
    'seq_length': 48,
    'batch_size': 128,
    'embed_dim': 256,
    'hidden_dim': 512,
    'num_layers': 2,
    'dropout': 0.3,
    'attn_dim': 512,                # Attention 模型专用
    'beam_size': 5,                 # Beam Search 束宽
    'lr': 1e-3,
    'weight_decay': 1e-5,
    'grad_clip': 5.0,
    'num_epochs': 40,
    'val_split': 0.05,
    'sample_every': 2,
    'checkpoint_every': 10,
    'seed_text': '春风',
    'device': 'cuda' if torch.cuda.is_available() else 'cpu',
}


def train_mode(config):
    """训练流程"""
    print('=' * 60)
    print(f'实验三：中文古诗词 LSTM 文本生成 —— 训练模式')
    print(f'设备: {config["device"]}')
    print('=' * 60)

    # 1. 加载数据
    print('\n[Step 1/4] 加载数据集...')
    poems = load_or_download_poetry(config['data_dir'])
    dataset = PoetryDataset(poems, seq_length=config['seq_length'], min_freq=3)
    train_loader, val_loader = create_dataloaders(
        dataset, batch_size=config['batch_size'], val_split=config['val_split'])
    print(f'  词汇表大小: {dataset.vocab_size}')
    print(f'  训练样本数: {len(train_loader.dataset)}')
    print(f'  验证样本数: {len(val_loader.dataset)}')

    # 2. 构建模型
    print('\n[Step 2/4] 构建模型...')
    model_type = config.get('model_type', 'lstm')
    model_kwargs = {
        'embed_dim': config['embed_dim'],
        'hidden_dim': config['hidden_dim'],
        'num_layers': config['num_layers'],
        'dropout': config['dropout'],
    }
    if model_type == 'attention':
        model_kwargs['attn_dim'] = config.get('attn_dim', 512)
    model = create_model(model_type, dataset.vocab_size, **model_kwargs)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'  模型类型: {model_type}')
    print(f'  模型参数量: {n_params:,}')
    print(f'  嵌入维度: {config["embed_dim"]}')
    print(f'  隐藏维度: {config["hidden_dim"]}')
    print(f'  LSTM 层数: {config["num_layers"]}')
    print(f'  Dropout: {config["dropout"]}')

    # 保存词汇表
    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    dataset.save_vocab(os.path.join(config['checkpoint_dir'], 'vocab.json'))

    # 3. 训练
    print('\n[Step 3/4] 开始训练...')
    trainer = Trainer(model, train_loader, val_loader, config, config['device'])
    results = trainer.train(config['num_epochs'],
                            generate_fn=generate_poetry, vocab=dataset)

    # 4. 可视化
    print('\n[Step 4/4] 生成可视化...')
    os.makedirs(config['output_dir'], exist_ok=True)
    plot_loss_curves(results['train_losses'], results['val_losses'],
                     os.path.join(config['output_dir'], 'loss_curve.png'))
    plot_gradient_histogram(results['grad_norms'],
                            os.path.join(config['output_dir'], 'grad_hist.png'))
    print(f'  可视化图片已保存至 {config["output_dir"]}')

    # 最终生成
    print('\n最终生成示例:')
    poems = generate_multiple(model, dataset, config['device'],
                              seeds=['春风', '秋月', '山河', '花落', '云深'],
                              length=40, temperature=0.8)
    for i, poem in enumerate(poems):
        print(f'  [{i+1}] {poem}')

    # 计算困惑度
    ppl = compute_perplexity(model, val_loader, trainer.criterion, config['device'])
    print(f'\n  验证集困惑度 (Perplexity): {ppl:.2f}')
    print('训练完成！')


def generate_mode(config):
    """生成模式 - 加载已训练模型并生成诗歌"""
    print('=' * 60)
    print('实验三：中文古诗词 LSTM 文本生成 —— 诗歌生成')
    print('=' * 60)

    # 加载词汇表
    vocab_path = os.path.join(config['checkpoint_dir'], 'vocab.json')
    if not os.path.exists(vocab_path):
        print('错误: 词汇表未找到，请先训练模型。')
        return
    from src.dataset import PoetryDataset
    vocab_data = PoetryDataset.load_vocab(vocab_path)
    char2idx, idx2char = vocab_data['char2idx'], vocab_data['idx2char']
    vocab_size = len(char2idx)

    # 简易词汇表对象
    class Vocab:
        def __init__(self, c2i, i2c):
            self.char2idx = c2i
            self.idx2char = i2c
            self.vocab_size = len(c2i)
    vocab = Vocab(char2idx, idx2char)

    # 加载模型
    ckpt_path = os.path.join(config['checkpoint_dir'], 'best_model.pt')
    if not os.path.exists(ckpt_path):
        print(f'错误: 模型检查点未找到: {ckpt_path}')
        return
    ckpt = torch.load(ckpt_path, map_location=config['device'])
    ckpt_config = ckpt.get('config', {})
    saved_model_type = ckpt_config.get('model_type', 'lstm')
    print(f'  检查点模型类型: {saved_model_type}')

    # 使用 create_model 工厂重建模型
    model_kwargs = {
        'embed_dim': ckpt_config.get('embed_dim', 256),
        'hidden_dim': ckpt_config.get('hidden_dim', 512),
        'num_layers': ckpt_config.get('num_layers', 2),
        'dropout': ckpt_config.get('dropout', 0.3),
    }
    if saved_model_type == 'attention':
        model_kwargs['attn_dim'] = ckpt_config.get('attn_dim', 512)
    model = create_model(saved_model_type, vocab_size, **model_kwargs)
    model.load_state_dict(ckpt['model_state_dict'])
    model.to(config['device'])
    model.eval()
    print(f'已加载模型 (Epoch {ckpt["epoch"]}, Val Loss: {ckpt["val_loss"]:.4f})')

    # 1. 温度采样生成
    seeds = ['春风', '秋月', '山河', '花落', '云深', '明月', '江南', '飞花']
    decode_type = config.get('decode', 'sample')

    if decode_type == 'sample':
        print('\n========== 温度采样生成 ==========')
        for temp in [0.6, 0.8, 1.0, 1.2]:
            print(f'\n--- Temperature = {temp} ---')
            poems = generate_multiple(model, vocab, config['device'], seeds[:4], 40, temp)
            for i, p in enumerate(poems):
                print(f'  [{seeds[i]}] {p}')

    elif decode_type == 'beam':
        beam_size = config.get('beam_size', 5)
        print(f'\n========== Beam Search (beam_size={beam_size}) ==========')
        poems = beam_search_multiple(model, vocab, config['device'],
                                     seeds=seeds[:6], length=40,
                                     beam_size=beam_size, temperature=1.0)
        for i, p in enumerate(poems):
            print(f'  [{seeds[i]}] {p}')

    else:  # both
        print('\n========== 温度采样生成 ==========')
        for temp in [0.8]:
            print(f'\n--- Temperature = {temp} ---')
            poems = generate_multiple(model, vocab, config['device'], seeds[:4], 40, temp)
            for i, p in enumerate(poems):
                print(f'  [{seeds[i]}] {p}')

        beam_size = config.get('beam_size', 5)
        print(f'\n========== Beam Search (beam_size={beam_size}) ==========')
        poems = beam_search_multiple(model, vocab, config['device'],
                                     seeds=seeds[:6], length=40,
                                     beam_size=beam_size, temperature=1.0)
        for i, p in enumerate(poems):
            print(f'  [{seeds[i]}] {p}')


def tune_mode(config):
    """超参数调优模式"""
    print('=' * 60)
    print('实验三：超参数对比实验')
    print('=' * 60)

    poems = load_or_download_poetry(config['data_dir'])
    dataset = PoetryDataset(poems, seq_length=config['seq_length'], min_freq=3)
    train_loader, val_loader = create_dataloaders(
        dataset, batch_size=config['batch_size'], val_split=config['val_split'])
    print(f'词汇表大小: {dataset.vocab_size}')
    os.makedirs(config['output_dir'], exist_ok=True)

    # 实验1: 不同嵌入维度
    print('\n--- 实验1: 嵌入维度对比 ---')
    embed_results = []
    for ed in [128, 256, 512]:
        cfg = {**config, 'embed_dim': ed, 'hidden_dim': ed * 2, 'num_epochs': 15}
        print(f'\n训练 embed_dim={ed}, hidden_dim={cfg["hidden_dim"]}...')
        m = create_model(config.get('model_type', 'lstm'), dataset.vocab_size,
                        embed_dim=ed, hidden_dim=ed*2,
                        num_layers=cfg['num_layers'], dropout=cfg['dropout'])
        t = Trainer(m, train_loader, val_loader, cfg, cfg['device'])
        r = t.train(cfg['num_epochs'])
        ppl = compute_perplexity(m, val_loader, t.criterion, cfg['device'])
        embed_results.append({'value': ed, 'val_loss': min(r['val_losses']), 'perplexity': ppl})
        print(f'  Best Val Loss: {min(r["val_losses"]):.4f}, Perplexity: {ppl:.2f}')

    plot_hyperparameter_comparison(embed_results, 'Embedding Dimension',
                                   os.path.join(config['output_dir'], 'hp_embed_dim.png'))

    # 实验2: 不同 Dropout
    print('\n--- 实验2: Dropout 对比 ---')
    drop_results = []
    for dp in [0.1, 0.3, 0.5, 0.7]:
        cfg = {**config, 'dropout': dp, 'num_epochs': 15}
        print(f'\n训练 dropout={dp}...')
        m = create_model(config.get('model_type', 'lstm'), dataset.vocab_size,
                        embed_dim=config['embed_dim'],
                        hidden_dim=config['hidden_dim'], num_layers=cfg['num_layers'],
                        dropout=dp)
        t = Trainer(m, train_loader, val_loader, cfg, cfg['device'])
        r = t.train(cfg['num_epochs'])
        ppl = compute_perplexity(m, val_loader, t.criterion, cfg['device'])
        drop_results.append({'value': dp, 'val_loss': min(r['val_losses']), 'perplexity': ppl})
        print(f'  Best Val Loss: {min(r["val_losses"]):.4f}, Perplexity: {ppl:.2f}')

    plot_hyperparameter_comparison(drop_results, 'Dropout',
                                   os.path.join(config['output_dir'], 'hp_dropout.png'))

    # 实验3: 不同学习率
    print('\n--- 实验3: 学习率对比 ---')
    lr_results = []
    for lr in [5e-4, 1e-3, 3e-3]:
        cfg = {**config, 'lr': lr, 'num_epochs': 15}
        print(f'\n训练 lr={lr}...')
        m = create_model(config.get('model_type', 'lstm'), dataset.vocab_size,
                        embed_dim=config['embed_dim'],
                        hidden_dim=config['hidden_dim'], num_layers=cfg['num_layers'],
                        dropout=cfg['dropout'])
        t = Trainer(m, train_loader, val_loader, cfg, cfg['device'])
        r = t.train(cfg['num_epochs'])
        ppl = compute_perplexity(m, val_loader, t.criterion, cfg['device'])
        lr_results.append({'value': lr, 'val_loss': min(r['val_losses']), 'perplexity': ppl})
        print(f'  Best Val Loss: {min(r["val_losses"]):.4f}, Perplexity: {ppl:.2f}')

    plot_hyperparameter_comparison(lr_results, 'Learning Rate',
                                   os.path.join(config['output_dir'], 'hp_lr.png'))

    # 保存结果
    result_summary = {
        'embed_dim': embed_results,
        'dropout': drop_results,
        'learning_rate': lr_results
    }
    with open(os.path.join(config['output_dir'], 'hp_results.json'), 'w', encoding='utf-8') as f:
        json.dump(result_summary, f, ensure_ascii=False, indent=2)
    print(f'\n超参数对比结果已保存至 {config["output_dir"]}/hp_results.json')


def main():
    parser = argparse.ArgumentParser(description='实验三：中文古诗词 LSTM 文本生成')
    parser.add_argument('--mode', type=str, default='train',
                        choices=['train', 'generate', 'tune', 'all'],
                        help='运行模式')
    parser.add_argument('--model_type', type=str, default='lstm',
                        choices=['lstm', 'attention'],
                        help='模型类型: lstm (基础) 或 attention (BiLSTM+Attention)')
    parser.add_argument('--decode', type=str, default='sample',
                        choices=['sample', 'beam', 'both'],
                        help='解码策略: sample (温度采样) / beam (束搜索) / both (两者)')
    parser.add_argument('--beam_size', type=int, default=5,
                        help='Beam Search 束宽 (默认 5)')
    parser.add_argument('--epochs', type=int, default=40)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--embed_dim', type=int, default=256)
    parser.add_argument('--hidden_dim', type=int, default=512)
    parser.add_argument('--num_layers', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')

    args = parser.parse_args()
    config = {**DEFAULT_CONFIG,
              'model_type': args.model_type,
              'decode': args.decode,
              'beam_size': args.beam_size,
              'num_epochs': args.epochs,
              'batch_size': args.batch_size,
              'embed_dim': args.embed_dim,
              'hidden_dim': args.hidden_dim,
              'num_layers': args.num_layers,
              'dropout': args.dropout,
              'lr': args.lr,
              'device': args.device}

    os.makedirs(config['checkpoint_dir'], exist_ok=True)
    os.makedirs(config['log_dir'], exist_ok=True)
    os.makedirs(config['output_dir'], exist_ok=True)

    if args.mode == 'train':
        train_mode(config)
    elif args.mode == 'generate':
        generate_mode(config)
    elif args.mode == 'tune':
        tune_mode(config)
    elif args.mode == 'all':
        train_mode(config)
        generate_mode(config)
        tune_mode(config)


if __name__ == '__main__':
    main()
