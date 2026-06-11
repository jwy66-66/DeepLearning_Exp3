# Experiment 3: EDA Data Analysis Script
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from dataset import load_or_download_poetry, PoetryDataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np
from collections import Counter

# Setup font
for f in ['SimHei', 'Microsoft YaHei', 'STSong', 'WenQuanYi Micro Hei', 'DejaVu Sans']:
    try:
        fm.findfont(f, fallback_to_default=False)
        plt.rcParams['font.sans-serif'] = [f]
        break
    except Exception:
        continue
plt.rcParams['axes.unicode_minus'] = False

OUTPUT_DIR = 'outputs'
os.makedirs(OUTPUT_DIR, exist_ok=True)

print('=' * 60)
print('Experiment 3 EDA: Chinese Poetry Dataset Analysis')
print('=' * 60)

# 1. Load data
print('\n[1/6] Loading dataset...')
text = load_or_download_poetry('data')
chars = list(text)
total_chars = len(chars)
unique_chars = sorted(set(chars))
vocab_size = len(unique_chars)

poems = [p.strip() for p in text.split('\n\n') if p.strip() and len(p.strip()) > 10]
print(f'  Total characters: {total_chars:,}')
print(f'  Unique characters: {vocab_size:,}')
print(f'  Valid poems: {len(poems):,}')

# 2. Poem length analysis
print('[2/6] Analyzing poem length distribution...')
poem_lengths = [len(p) for p in poems]
print(f'  Min: {min(poem_lengths)}, Max: {max(poem_lengths)}')
print(f'  Mean: {np.mean(poem_lengths):.1f}, Median: {np.median(poem_lengths):.1f}')

# 3. Character frequency
print('[3/6] Analyzing character frequency...')
char_counter = Counter(chars)
most_common = char_counter.most_common(30)

# 4. Dataset samples
print('[4/6] Dataset samples...')
with open(os.path.join(OUTPUT_DIR, 'eda_report.txt'), 'w', encoding='utf-8') as f:
    f.write(f'Experiment 3 EDA Report\n')
    f.write(f'{"="*60}\n')
    f.write(f'Total characters: {total_chars:,}\n')
    f.write(f'Unique characters: {vocab_size:,}\n')
    f.write(f'Valid poems: {len(poems):,}\n')
    f.write(f'Mean poem length: {np.mean(poem_lengths):.1f}\n')
    f.write(f'Median poem length: {np.median(poem_lengths):.1f}\n')
    f.write(f'\nTop 20 most common characters:\n')
    for i, (c, cnt) in enumerate(most_common[:20]):
        f.write(f'  {i+1}. "{c}": {cnt:,}\n')
    f.write(f'\nSample poems:\n')
    for i, p in enumerate(poems[:3]):
        f.write(f'\n--- Poem {i+1} ---\n')
        for line in p.replace('\n', ' / ').split(' / '):
            f.write(f'  {line.strip()}\n')

# 5. Create Dataset & get vocab stats
print('[5/6] Building vocabulary...')
ds = PoetryDataset(text, seq_length=48, min_freq=2)
print(f'  Filtered vocab size (min_freq=2): {ds.vocab_size}')
print(f'  Training samples: {len(ds)}')

# 6. Generate visualizations
print('[6/6] Generating visualizations...')

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Poem length histogram
axes[0, 0].hist(poem_lengths, bins=30, color='steelblue', edgecolor='black', alpha=0.7)
axes[0, 0].axvline(np.mean(poem_lengths), color='red', linestyle='--',
                   label=f'Mean: {np.mean(poem_lengths):.0f}')
axes[0, 0].set_xlabel('Poem Length (characters)')
axes[0, 0].set_ylabel('Frequency')
axes[0, 0].set_title('Distribution of Poem Lengths')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Character frequency top 30
chars_list, counts = zip(*most_common)
axes[0, 1].bar(range(len(chars_list)), counts, color='forestgreen', edgecolor='black')
axes[0, 1].set_xticks(range(len(chars_list)))
axes[0, 1].set_xticklabels(chars_list, rotation=60, fontsize=8)
axes[0, 1].set_xlabel('Character')
axes[0, 1].set_ylabel('Frequency')
axes[0, 1].set_title('Top 30 Most Common Characters')
axes[0, 1].grid(True, alpha=0.3, axis='y')

# Zipf's law
freqs = sorted(char_counter.values(), reverse=True)
ranks = range(1, len(freqs) + 1)
axes[1, 0].loglog(ranks, freqs, linewidth=1, color='purple')
axes[1, 0].set_xlabel('Rank (log scale)')
axes[1, 0].set_ylabel('Frequency (log scale)')
axes[1, 0].set_title("Zipf's Law: Character Frequency vs Rank")
axes[1, 0].grid(True, alpha=0.3)

# Vocab coverage
cumulative = np.cumsum(sorted(char_counter.values(), reverse=True))
cumulative_pct = cumulative / cumulative[-1] * 100
axes[1, 1].plot(cumulative_pct, color='darkorange', linewidth=1.5)
axes[1, 1].set_xlabel('Number of Unique Characters')
axes[1, 1].set_ylabel('Cumulative Coverage (%)')
axes[1, 1].set_title('Vocabulary Coverage Curve')
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].axhline(y=90, color='red', linestyle='--', alpha=0.7, label='90% coverage')
axes[1, 1].axhline(y=95, color='blue', linestyle='--', alpha=0.7, label='95% coverage')
axes[1, 1].legend()

plt.tight_layout()
save_path = os.path.join(OUTPUT_DIR, 'eda_overview.png')
plt.savefig(save_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'  Saved: {save_path}')

print('\n' + '=' * 60)
print('EDA Complete!')
print(f'  Report: outputs/eda_report.txt')
print(f'  Figure: outputs/eda_overview.png')
print('=' * 60)
