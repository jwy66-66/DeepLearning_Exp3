# Experiment 3: Chinese Poetry Dataset Module
import os, json, requests, pickle
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from collections import Counter

SAMPLE_POEMS = [
    "床前明月光疑是地上霜举头望明月低头思故乡",
    "春眠不觉晓处处闻啼鸟夜来风雨声花落知多少",
    "白日依山尽黄河入海流欲穷千里目更上一层楼",
    "千山鸟飞绝万径人踪灭孤舟蓑笠翁独钓寒江雪",
    "锄禾日当午汗滴禾下土谁知盘中餐粒粒皆辛苦",
    "松下问童子言师采药去只在此山中云深不知处",
    "红豆生南国春来发几枝愿君多采撷此物最相思",
    "国破山河在城春草木深感时花溅泪恨别鸟惊心",
    "离离原上草一岁一枯荣野火烧不尽春风吹又生",
    "好雨知时节当春乃发生随风潜入夜润物细无声",
    "月落乌啼霜满天江枫渔火对愁眠姑苏城外寒山寺夜半钟声到客船",
    "朝辞白帝彩云间千里江陵一日还两岸猿声啼不住轻舟已过万重山",
    "故人西辞黄鹤楼烟花三月下扬州孤帆远影碧空尽唯见长江天际流",
    "远上寒山石径斜白云生处有人家停车坐爱枫林晚霜叶红于二月花",
    "日照香炉生紫烟遥看瀑布挂前川飞流直下三千尺疑是银河落九天",
    "两个黄鹂鸣翠柳一行白鹭上青天窗含西岭千秋雪门泊东吴万里船",
    "独在异乡为异客每逢佳节倍思亲遥知兄弟登高处遍插茱萸少一人",
    "渭城朝雨浥轻尘客舍青青柳色新劝君更尽一杯酒西出阳关无故人",
    "黄河远上白云间一片孤城万仞山羌笛何须怨杨柳春风不度玉门关",
    "秦时明月汉时关万里长征人未还但使龙城飞将在不教胡马度阴山",
]

class PoetryDataset(Dataset):
    def __init__(self, poems, seq_length=64, min_freq=2, vocab_size=None):
        self.seq_length = seq_length
        self.min_freq = min_freq
        if isinstance(poems, str):
            poems_list = [p.strip() for p in poems.split("\n\n") if p.strip() and len(p.strip()) > 10]
            if len(poems_list) < 2:
                poems_list = [poems]
        elif isinstance(poems, list):
            poems_list = [p for p in poems if len(p) > 10]
        else:
            raise ValueError(f"Expected str or list, got {type(poems)}")
        self.raw_text = "\n".join(poems_list)
        char_counter = Counter(self.raw_text)
        if min_freq > 1:
            chars = [c for c, cnt in char_counter.items() if cnt >= min_freq]
        else:
            chars = list(char_counter.keys())
        chars = sorted(set(chars))
        specials = ["<PAD>", "<UNK>", "<EOS>"]
        self.char2idx = {c: i for i, c in enumerate(specials + chars)}
        self.idx2char = {i: c for c, i in self.char2idx.items()}
        self.vocab_size = len(self.char2idx)
        valid_chars = set(self.char2idx.keys())
        filtered = [c if c in valid_chars else "<UNK>" for c in self.raw_text]
        self.data = [self.char2idx[c] for c in filtered]
        self.samples = []
        stride = max(1, seq_length // 2)
        for i in range(0, len(self.data) - seq_length, stride):
            x = self.data[i : i + seq_length]
            y = self.data[i + 1 : i + seq_length + 1]
            self.samples.append((x, y))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)

    def decode(self, indices):
        return "".join([self.idx2char.get(i, "<UNK>") for i in indices])

    def encode(self, text):
        return [self.char2idx.get(c, self.char2idx["<UNK>"]) for c in text]

    def save_vocab(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"char2idx": self.char2idx, "idx2char": {str(k): v for k, v in self.idx2char.items()}}, f, ensure_ascii=False)

    @staticmethod
    def load_vocab(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        data["idx2char"] = {int(k): v for k, v in data["idx2char"].items()}
        return data

def load_or_download_poetry(data_dir="./data", min_poems=1000):
    os.makedirs(data_dir, exist_ok=True)
    txt_path = os.path.join(data_dir, "tang_poetry.txt")
    if os.path.exists(txt_path):
        with open(txt_path, "r", encoding="utf-8") as f:
            return f.read()
    import requests
    # 注意：chinese-poetry 仓库已更新目录结构，使用中文路径
    # 如需更多数据，可下载 poet.tang.0.json ~ poet.tang.4.json
    urls = [
        "https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/master/%E5%85%A8%E5%94%90%E8%AF%97/poet.tang.0.json",
    ]
    poems_data = None
    for url in urls:
        try:
            print(f"Trying {url}...")
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            poems_data = resp.json()
            break
        except Exception:
            continue
    if poems_data is not None:
        try:
            poems = []
            for item in poems_data:
                paragraphs = item.get("paragraphs", [])
                poem = "".join(paragraphs)
                if len(poem) > 10:
                    poems.append(poem)
            text = "\n\n".join(poems)
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(text)
            print(f"Downloaded {len(poems)} poems, saved to {txt_path}")
            return text
        except Exception as e:
            pass
    print("Download failed, using built-in sample dataset.")
    text = "\n\n".join(SAMPLE_POEMS)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(text)
    return text

def create_dataloaders(dataset, batch_size=128, val_split=0.05):
    n_total = len(dataset)
    n_val = max(1, int(n_total * val_split))
    n_train = n_total - n_val
    train_data, val_data = torch.utils.data.random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader
