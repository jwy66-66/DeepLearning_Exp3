"""生成诗歌样本并保存到文件"""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.dataset import PoetryDataset, load_or_download_poetry
from src.model import create_model
from src.generate import generate_multiple, beam_search_multiple, compute_perplexity

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEVICE = 'cpu'

# 加载词汇表
vocab_path = os.path.join(BASE_DIR, 'checkpoints', 'vocab.json')
vocab_data = PoetryDataset.load_vocab(vocab_path)
char2idx, idx2char = vocab_data['char2idx'], vocab_data['idx2char']

class Vocab:
    def __init__(self, c2i, i2c):
        self.char2idx = c2i
        self.idx2char = i2c
        self.vocab_size = len(c2i)

vocab = Vocab(char2idx, idx2char)

# 加载模型
ckpt_path = os.path.join(BASE_DIR, 'checkpoints', 'best_model.pt')
ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
ckpt_config = ckpt.get('config', {})
saved_model_type = ckpt_config.get('model_type', 'lstm')

model_kwargs = {
    'embed_dim': ckpt_config.get('embed_dim', 256),
    'hidden_dim': ckpt_config.get('hidden_dim', 512),
    'num_layers': ckpt_config.get('num_layers', 2),
    'dropout': ckpt_config.get('dropout', 0.3),
}
if saved_model_type == 'attention':
    model_kwargs['attn_dim'] = ckpt_config.get('attn_dim', 512)

model = create_model(saved_model_type, vocab.vocab_size, **model_kwargs)
model.load_state_dict(ckpt['model_state_dict'])
model.to(DEVICE)
model.eval()

n_params = sum(p.numel() for p in model.parameters())
print(f"模型类型: {saved_model_type}")
print(f"参数量: {n_params:,}")
print(f"检查点 Epoch: {ckpt['epoch']}, Val Loss: {ckpt['val_loss']:.4f}")

output_lines = []
output_lines.append(f"# 实验三：诗歌生成样例")
output_lines.append(f"")
output_lines.append(f"- 模型类型: {saved_model_type}")
output_lines.append(f"- 参数量: {n_params:,}")
output_lines.append(f"- 词汇表大小: {vocab.vocab_size}")
output_lines.append(f"")
output_lines.append(f"## 温度采样生成 (Temperature=0.8)")
output_lines.append(f"")

seeds = ['春风', '秋月', '山河', '花落', '云深', '明月', '江南', '飞花']
poems = generate_multiple(model, vocab, DEVICE, seeds=seeds, length=48, temperature=0.8)
for i, p in enumerate(poems):
    output_lines.append(f"- **[{seeds[i]}]** {p}")
    print(f"[{seeds[i]}] {p}")

# 不同温度对比
output_lines.append(f"")
output_lines.append(f"## 不同温度参数对比")
output_lines.append(f"")

for temp in [0.6, 0.8, 1.0, 1.2]:
    output_lines.append(f"### Temperature = {temp}")
    poems = generate_multiple(model, vocab, DEVICE, seeds=seeds[:4], length=48, temperature=temp)
    for i, p in enumerate(poems):
        output_lines.append(f"- **[{seeds[i]}]** {p}")
        print(f"[T={temp}][{seeds[i]}] {p}")
    output_lines.append(f"")

# Beam Search
output_lines.append(f"")
output_lines.append(f"## Beam Search 生成 (Beam Size=5)")
output_lines.append(f"")

poems = beam_search_multiple(model, vocab, DEVICE, seeds=seeds[:6], length=48, beam_size=5, temperature=1.0)
for i, p in enumerate(poems):
    output_lines.append(f"- **[{seeds[:6][i]}]** {p}")
    print(f"[Beam-5][{seeds[:6][i]}] {p}")

# 写入文件
output_path = os.path.join(BASE_DIR, 'outputs', 'generated_poems.md')
with open(output_path, 'w', encoding='utf-8') as f:
    f.write('\n'.join(output_lines))

print(f"\n结果已保存至: {output_path}")
