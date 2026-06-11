"""实验三：古诗词生成模块

支持两种模型架构：
  - PoetryLSTM：自回归生成（传入完整历史 + hidden state）
  - PoetryBiLSTMAttention：encoder-decoder 生成（先编码 seed，再逐步解码）
"""

import torch
import torch.nn.functional as F
import numpy as np


def _is_attention_model(model) -> bool:
    """检测是否为 BiLSTM+Attention 模型（有 generate 方法）。"""
    return hasattr(model, 'generate') and callable(getattr(model, 'generate', None))


def generate_poetry(model, vocab, device='cuda', start_text='春',
                    length=40, temperature=0.8, top_k=10):
    """生成古诗 —— 自动适配模型类型。

    Args:
        model: 训练好的模型 (PoetryLSTM 或 PoetryBiLSTMAttention)
        vocab: 词汇表对象（含 char2idx / idx2char / vocab_size）
        device: 设备
        start_text: 起始文本（1-2 个汉字）
        length: 生成总长度（字符数）
        temperature: 温度参数（<1 更保守，>1 更多样）
        top_k: Top-K 采样
    Returns:
        生成的诗歌字符串
    """
    if _is_attention_model(model):
        return _generate_attention(model, vocab, device, start_text, length,
                                   temperature, top_k)
    else:
        return _generate_lstm(model, vocab, device, start_text, length,
                              temperature, top_k)


def _generate_lstm(model, vocab, device, start_text, length, temperature, top_k):
    """PoetryLSTM 自回归生成。"""
    model.eval()
    chars = list(start_text)
    input_seq = torch.tensor([[vocab.char2idx.get(c, 0) for c in chars]],
                             dtype=torch.long).to(device)
    hidden = None

    with torch.no_grad():
        for _ in range(length - len(chars)):
            output, hidden = model(input_seq, hidden)
            logits = output[0, -1, :] / temperature

            # Top-K filtering
            if top_k > 0:
                top_k_vals, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < top_k_vals[-1]] = -float('Inf')

            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, 1).item()
            next_char = vocab.idx2char.get(next_idx, '<UNK>')
            if next_char in ('<EOS>', '<UNK>', '<PAD>'):
                break
            chars.append(next_char)
            input_seq = torch.tensor([[next_idx]], dtype=torch.long).to(device)

    return ''.join(chars)


def _generate_attention(model, vocab, device, start_text, length,
                        temperature, top_k):
    """PoetryBiLSTMAttention encoder-decoder 生成。

    流程：将 seed 文本编码为上下文向量，然后逐步解码生成后续字符。
    """
    model.eval()

    # 编码 seed（需要 char2idx 映射）
    seed_indices = [vocab.char2idx.get(c, vocab.char2idx.get('<UNK>', 0))
                    for c in start_text]

    with torch.no_grad():
        generated = model.generate(
            seed_indices=seed_indices,
            max_length=length,
            temperature=temperature,
            top_k=top_k,
            device=device,
        )

    # 解码为字符串
    chars = [vocab.idx2char.get(idx, '<UNK>') for idx in generated
             if vocab.idx2char.get(idx, '<UNK>') not in ('<PAD>', '<EOS>', '<UNK>')]
    return ''.join(chars)


def beam_search_poetry(model, vocab, device='cuda', start_text='春',
                        length=40, beam_size=5, temperature=1.0):
    """Beam Search 生成 —— 自动适配模型类型。

    Args:
        model:      PoetryLSTM 或 PoetryBiLSTMAttention
        vocab:      词汇表
        device:     设备
        start_text: 起始文本
        length:     最大总长度
        beam_size:  束宽
        temperature: 温度

    Returns:
        最佳诗歌字符串
    """
    model.eval()

    # 编码 seed
    seed_indices = [vocab.char2idx.get(c, vocab.char2idx.get('<UNK>', 0))
                    for c in start_text]

    with torch.no_grad():
        indices = model.beam_search(
            seed_indices=seed_indices,
            max_length=length,
            beam_size=beam_size,
            temperature=temperature,
            device=device,
        )

    # 解码：过滤特殊 token
    chars = [vocab.idx2char.get(idx, '<UNK>') for idx in indices
             if vocab.idx2char.get(idx, '<UNK>') not in ('<PAD>', '<EOS>', '<UNK>')]
    return ''.join(chars)


def beam_search_multiple(model, vocab, device='cuda', seeds=None,
                         length=40, beam_size=5, temperature=1.0):
    """批量 Beam Search 生成多首诗歌。"""
    if seeds is None:
        seeds = ['春风', '秋月', '山河', '花落', '云深']
    poems = []
    for seed in seeds:
        poem = beam_search_poetry(model, vocab, device, seed, length,
                                  beam_size, temperature)
        poems.append(poem)
    return poems


def generate_multiple(model, vocab, device='cuda', seeds=None,
                      length=40, temperature=0.8):
    """批量生成多首诗歌，返回字符串列表。"""
    if seeds is None:
        seeds = ['春', '秋', '山', '水', '明', '花', '风', '云']
    poems = []
    for seed in seeds:
        poem = generate_poetry(model, vocab, device, seed, length, temperature)
        poems.append(poem)
    return poems


def compute_perplexity(model, data_loader, criterion, device='cuda'):
    """计算困惑度 (Perplexity)。

    注意：BiLSTM+Attention 的 forward 输出形状与 LSTM 一致，此处无需区分。
    """
    model.eval()
    total_loss, total_tokens = 0, 0
    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            output, _ = model(batch_x)
            loss = criterion(output.view(-1, output.size(-1)), batch_y.view(-1))
            total_loss += loss.item() * batch_y.numel()
            total_tokens += batch_y.numel()
    avg_loss = total_loss / total_tokens if total_tokens > 0 else 0
    return np.exp(avg_loss)
