"""实验三：模型训练与验证模块"""
import os, json, time, torch, torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm

class Trainer:
    def __init__(self, model, train_loader, val_loader, config, device='cuda'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'],
            weight_decay=config.get('weight_decay', 1e-5))
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6)
        self.writer = SummaryWriter(config['log_dir'])
        self.best_val_loss = float('inf')
        self.train_losses, self.val_losses = [], []
        self.grad_norms = []

    def train_epoch(self, epoch):
        self.model.train()
        total_loss, n_batches = 0, 0
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch}')
        for batch_x, batch_y in pbar:
            batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
            self.optimizer.zero_grad()
            output, _ = self.model(batch_x)
            loss = self.criterion(output.view(-1, output.size(-1)), batch_y.view(-1))
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), self.config['grad_clip'])
            self.grad_norms.append(grad_norm.item())
            self.optimizer.step()
            total_loss += loss.item()
            n_batches += 1
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        return total_loss / n_batches

    def validate(self):
        self.model.eval()
        total_loss, n_batches = 0, 0
        with torch.no_grad():
            for batch_x, batch_y in self.val_loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                output, _ = self.model(batch_x)
                loss = self.criterion(output.view(-1, output.size(-1)), batch_y.view(-1))
                total_loss += loss.item()
                n_batches += 1
        return total_loss / n_batches

    def train(self, num_epochs, generate_fn=None, vocab=None):
        for epoch in range(1, num_epochs + 1):
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate()
            self.scheduler.step(val_loss)
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.writer.add_scalars('Loss', {'train': train_loss, 'val': val_loss}, epoch)
            print(f'Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}')

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint(os.path.join(self.config['checkpoint_dir'], 'best_model.pt'), epoch, val_loss)

            if epoch % self.config.get('sample_every', 2) == 0 and generate_fn and vocab:
                # 尝试多个 seed 展示多样性
                from src.generate import generate_multiple
                seeds = [self.config.get('seed_text', '春'), '秋', '山']
                samples = generate_multiple(self.model, vocab, self.device,
                                           seeds=seeds, length=40, temperature=0.8)
                print(f'\n--- Samples at epoch {epoch} ---')
                for s in samples:
                    print(f'  {s}')
                print()

            if epoch % self.config.get('checkpoint_every', 10) == 0:
                self.save_checkpoint(os.path.join(self.config['checkpoint_dir'], f'ckpt_epoch_{epoch}.pt'), epoch, val_loss)

        self.writer.close()
        return {'train_losses': self.train_losses, 'val_losses': self.val_losses, 'grad_norms': self.grad_norms}

    def save_checkpoint(self, path, epoch, val_loss):
        torch.save({'epoch': epoch, 'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(), 'val_loss': val_loss,
            'config': self.config}, path)

    @staticmethod
    def load_checkpoint(path, model, optimizer=None, device='cuda'):
        ckpt = torch.load(path, map_location=device)
        model.load_state_dict(ckpt['model_state_dict'])
        if optimizer:
            optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        return ckpt['epoch'], ckpt['val_loss']
