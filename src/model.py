# Experiment 3: Chinese Poetry Generation Model
# Architecture: Char-level LSTM + BiLSTM with Bahdanau Attention

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================================
# Baseline: Unidirectional LSTM Language Model
# ============================================================================

class PoetryLSTM(nn.Module):
    """Character-level LSTM for poetry generation (autoregressive)."""

    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512,
                 num_layers=2, dropout=0.3):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0,
                            bidirectional=False)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, hidden=None):
        """Training forward. Returns (logits, hidden)."""
        emb = self.embedding(x)                     # (B, T, E)
        out, hidden = self.lstm(emb, hidden)         # (B, T, H)
        out = self.dropout(out)
        logits = self.fc(out)                        # (B, T, V)
        return logits, hidden

    def init_hidden(self, batch_size, device='cpu'):
        h0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        c0 = torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)
        return (h0, c0)

    @staticmethod
    def _detach_hidden(hidden):
        """Detach and clone a hidden state tuple."""
        h, c = hidden
        return (h.detach().clone(), c.detach().clone())

    @staticmethod
    def _expand_hidden(hidden, beam_size):
        """Expand hidden state from batch=1 to batch=beam_size."""
        h, c = hidden
        # (num_layers, 1, hidden_dim) → (num_layers, beam_size, hidden_dim)
        return (h.expand(-1, beam_size, -1).contiguous(),
                c.expand(-1, beam_size, -1).contiguous())

    @staticmethod
    def _reorder_hidden(hidden, indices):
        """Reorder hidden state by beam indices."""
        h, c = hidden
        # indices: (beam_size,) — which parent beam each new beam came from
        return (h[:, indices, :].contiguous(), c[:, indices, :].contiguous())

    @staticmethod
    def _n_gram_penalty(seq, candidate_token, n=3, penalty=-5.0):
        """If adding candidate_token creates a repeated n-gram, return penalty."""
        if n <= 0 or len(seq) < n - 1:
            return 0.0
        gram = tuple(seq[-(n-1):] + [candidate_token]) if n > 1 else (candidate_token,)
        for i in range(len(seq) - n + 1):
            if tuple(seq[i:i+n]) == gram:
                return penalty
        return 0.0

    @torch.no_grad()
    def beam_search(self, seed_indices, max_length, beam_size=5,
                    temperature=1.0, device='cpu'):
        """Beam search with n-gram repetition penalty + length normalization.

        Args:
            seed_indices: list[int]  seed token indices
            max_length:   int       max total length (seed included)
            beam_size:   int       number of beams
            temperature: float     temperature scaling on logits
            device:      str

        Returns:
            list[int]  best token sequence (including seed)
        """
        self.eval()
        B = beam_size
        V = self.vocab_size

        # ── Phase 1: feed seed to get initial state ──
        seed_t = torch.tensor([seed_indices], dtype=torch.long).to(device)  # (1, S)
        output, hidden = self.forward(seed_t)                                # out: (1, S, V)
        logits = output[0, -1, :] / temperature                              # (V,)
        log_probs = F.log_softmax(logits, dim=-1)                            # (V,)

        # Top-B initial next tokens (skip PAD=0)
        top_scores, top_tokens = torch.topk(log_probs, B + 1)
        mask = top_tokens != 0
        top_scores = top_scores[mask][:B]
        top_tokens = top_tokens[mask][:B]

        # Expand hidden state to B beams
        hidden = self._expand_hidden(hidden, B)

        # Initialize beam sequences: each beam = [seed..., first_token]
        beam_seqs = [seed_indices + [top_tokens[i].item()] for i in range(B)]
        beam_scores = top_scores.clone()                                 # (B,) cumulative log-prob

        finished_seqs = []   # (seq, score/length)
        finished_scores = []

        # ── Phase 2: iterative beam expansion ──
        remaining_steps = max_length - len(seed_indices) - 1
        for _step in range(remaining_steps):
            if len(beam_seqs) == 0:
                break

            # Last token of each beam → (B, 1)
            last_tokens = torch.tensor([[s[-1]] for s in beam_seqs],
                                       dtype=torch.long).to(device)
            output, hidden = self.forward(last_tokens, hidden)           # out: (B, 1, V)
            logits = output[:, -1, :] / temperature                       # (B, V)
            log_probs = F.log_softmax(logits, dim=-1)                     # (B, V)

            # Candidate scores: broadcast beam_scores (B,) + log_probs (B, V)
            candidate_scores = beam_scores.unsqueeze(1) + log_probs       # (B, V)

            # ── N-gram repetition penalty (tri-gram blocking) ──
            for b in range(len(beam_seqs)):
                for t in range(1, V):
                    p = self._n_gram_penalty(beam_seqs[b], t, n=3, penalty=-5.0)
                    if p != 0:
                        candidate_scores[b, t] += p

            # Flatten and pick top-B
            flat = candidate_scores.view(-1)                               # (B*V,)
            top_scores, top_pos = torch.topk(flat, B * 2)                 # get 2× to allow EOS filtering

            beam_parents = top_pos // V                                    # (B*2,) which old beam
            token_ids    = top_pos % V                                     # (B*2,) which token

            # Build new beams, separating finished from active
            new_beams = []
            new_scores_list = []
            new_h_list = []
            new_c_list = []
            h_all, c_all = hidden

            for i in range(B * 2):
                if len(new_beams) >= B:
                    break

                p = beam_parents[i].item()
                t = token_ids[i].item()
                score = top_scores[i].item()

                if t == 0:   # <PAD> — discard
                    continue

                new_seq = beam_seqs[p] + [t]

                # EOS check (treat idx 2 as <EOS>)
                if t == 2:   # <EOS>
                    if len(new_seq) > 8:   # require min 8+ chars
                        finished_seqs.append(new_seq)
                        finished_scores.append(score / (len(new_seq) ** 0.7))
                else:
                    new_beams.append(new_seq)
                    new_scores_list.append(score)
                    new_h_list.append(h_all[:, p:p+1, :])
                    new_c_list.append(c_all[:, p:p+1, :])

            if len(new_beams) == 0:
                break

            beam_seqs = new_beams
            beam_scores = torch.tensor(new_scores_list, device=device)
            hidden = (torch.cat(new_h_list, dim=1), torch.cat(new_c_list, dim=1))

        # ── Phase 3: select best ──
        # Add remaining active beams as finished
        for seq, score in zip(beam_seqs, beam_scores.tolist()):
            finished_seqs.append(seq)
            finished_scores.append(score / (len(seq) ** 0.7))

        if not finished_seqs:
            return seed_indices

        best_idx = max(range(len(finished_scores)), key=lambda i: finished_scores[i])
        return finished_seqs[best_idx]


# ============================================================================
# Bahdanau (Additive) Attention
# ============================================================================

class BahdanauAttention(nn.Module):
    """Bahdanau additive attention: score(h_dec, h_enc) = v^T tanh(W [h_dec; h_enc])."""

    def __init__(self, encoder_dim, decoder_dim, attn_dim):
        super().__init__()
        self.attn = nn.Linear(encoder_dim + decoder_dim, attn_dim)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, encoder_outputs, decoder_hidden):
        """
        Args:
            encoder_outputs: (batch, src_len, encoder_dim)
            decoder_hidden:  (batch, decoder_dim)   -- last layer's h
        Returns:
            attn_weights:    (batch, src_len)  softmax over source positions
        """
        src_len = encoder_outputs.size(1)
        # Repeat decoder hidden across source positions
        dec_h = decoder_hidden.unsqueeze(1).repeat(1, src_len, 1)   # (B, src_len, dec_dim)
        energy = torch.tanh(self.attn(torch.cat((dec_h, encoder_outputs), dim=2)))  # (B, src_len, attn_dim)
        scores = self.v(energy).squeeze(2)                           # (B, src_len)
        return F.softmax(scores, dim=1)


# ============================================================================
# Advanced: BiLSTM Encoder + Attention Decoder
# ============================================================================

class PoetryBiLSTMAttention(nn.Module):
    """BiLSTM encoder + Bahdanau-attention decoder for poetry generation.

    Encoding  : bidirectional LSTM over the input (seed) sequence.
    Decoding  : unidirectional LSTM that attends over encoder outputs,
                generating one character at a time.
    Training  : teacher forcing (ground-truth embeddings fed at each step).
    Inference : autoregressive (own prediction fed back).
    """

    def __init__(self, vocab_size, embed_dim=256, hidden_dim=512,
                 num_layers=2, dropout=0.5, attn_dim=512):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        enc_dim = hidden_dim * 2   # bidirectional concatenation
        dec_dim = hidden_dim * 2   # decoder hidden = encoder output dim for attention compatibility

        # ---- Embedding (shared) ----
        self.embedding = nn.Embedding(vocab_size, embed_dim)

        # ---- Encoder: BiLSTM ----
        self.encoder_lstm = nn.LSTM(embed_dim, hidden_dim, num_layers,
                                    batch_first=True, bidirectional=True,
                                    dropout=dropout if num_layers > 1 else 0)

        # Project bidirectional final states → decoder initial state
        self.enc_to_dec_h = nn.Linear(enc_dim, dec_dim)
        self.enc_to_dec_c = nn.Linear(enc_dim, dec_dim)

        # ---- Attention ----
        self.attention = BahdanauAttention(enc_dim, dec_dim, attn_dim)

        # ---- Decoder: unidirectional LSTM ----
        self.decoder_lstm = nn.LSTM(embed_dim + enc_dim,    # [prev_emb; context]
                                    dec_dim, num_layers,
                                    batch_first=True,
                                    dropout=dropout if num_layers > 1 else 0)

        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(dec_dim, vocab_size)

    # ------------------------------------------------------------------
    # Core building blocks
    # ------------------------------------------------------------------

    def encode(self, x):
        """Run BiLSTM encoder, return outputs + decoder-compatible initial state.

        Returns:
            encoder_outputs: (batch, src_len, enc_dim)
            dec_init_state:  (h, c) each (num_layers, batch, dec_dim)
        """
        batch_size = x.size(0)
        emb = self.embedding(x)                              # (B, T, E)
        encoder_outputs, (h_n, c_n) = self.encoder_lstm(emb) # out: (B,T,2H)  h/c: (2*L, B, H)

        # Combine forward & backward for each layer:
        # (2*L, B, H) → (L, 2, B, H) → cat → (L, B, 2H) → project → (L, B, dec_dim)
        h_n = h_n.view(self.num_layers, 2, batch_size, self.hidden_dim)
        h_n = torch.cat([h_n[:, 0], h_n[:, 1]], dim=-1)      # (L, B, 2H)
        h_n = self.enc_to_dec_h(h_n)                          # (L, B, dec_dim)

        c_n = c_n.view(self.num_layers, 2, batch_size, self.hidden_dim)
        c_n = torch.cat([c_n[:, 0], c_n[:, 1]], dim=-1)
        c_n = self.enc_to_dec_c(c_n)

        return encoder_outputs, (h_n.contiguous(), c_n.contiguous())

    def decode_step(self, prev_emb, encoder_outputs, decoder_hidden):
        """One decoding step with attention.

        Args:
            prev_emb:         (batch, 1, embed_dim)
            encoder_outputs:  (batch, src_len, enc_dim)
            decoder_hidden:   (h, c) each (num_layers, batch, dec_dim)

        Returns:
            logits:           (batch, 1, vocab_size)
            new_decoder_hidden: (h, c)
        """
        # Attention weights
        attn_weights = self.attention(encoder_outputs, decoder_hidden[0][-1])   # (B, src_len)
        context = torch.bmm(attn_weights.unsqueeze(1), encoder_outputs)          # (B, 1, enc_dim)

        # Decoder input: [previous embedding; context]
        dec_input = torch.cat([prev_emb, context], dim=2)                        # (B, 1, E+enc_dim)

        dec_out, decoder_hidden = self.decoder_lstm(dec_input, decoder_hidden)   # out: (B, 1, dec_dim)
        dec_out = self.dropout(dec_out)
        logits = self.fc(dec_out)                                                # (B, 1, V)
        return logits, decoder_hidden

    # ------------------------------------------------------------------
    # Training  (teacher forcing)
    # ------------------------------------------------------------------

    def forward(self, x, hidden=None):
        """Training forward – encode full sequence, decode with teacher forcing.

        Args:
            x: (batch, seq_len)  input character indices
        Returns:
            logits:  (batch, seq_len, vocab_size)
            hidden:  final decoder state (unused by trainer, kept for API compatibility)
        """
        batch_size, seq_len = x.shape
        encoder_outputs, decoder_hidden = self.encode(x)
        emb = self.embedding(x)                              # (B, T, E)

        outputs = []
        dec_input = emb[:, 0:1, :]                            # start with first-token embedding

        for t in range(seq_len):
            logits, decoder_hidden = self.decode_step(dec_input, encoder_outputs, decoder_hidden)
            outputs.append(logits)

            if t < seq_len - 1:
                dec_input = emb[:, t+1:t+2, :]                # teacher forcing

        output = torch.cat(outputs, dim=1)                    # (B, T, V)
        return output, decoder_hidden

    # ------------------------------------------------------------------
    # Inference  (autoregressive generation)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate(self, seed_indices, max_length, temperature=0.8, top_k=10, device='cpu'):
        """Generate poetry from seed character indices.

        Args:
            seed_indices: list[int]  seed character indices (e.g. encode("春风"))
            max_length:   int       total desired length (including seed)
            temperature:  float     <1 more conservative, >1 more diverse
            top_k:        int       top-k sampling (0 = disabled)

        Returns:
            list[int]  generated character indices (seed + continuation)
        """
        self.eval()
        seed_tensor = torch.tensor([seed_indices], dtype=torch.long).to(device)

        # Encode seed once
        encoder_outputs, decoder_hidden = self.encode(seed_tensor)

        generated = list(seed_indices)
        # Next input: embedding of the last seed token
        current_emb = self.embedding(seed_tensor[:, -1:])     # (1, 1, E)

        for _ in range(max_length - len(seed_indices)):
            logits, decoder_hidden = self.decode_step(current_emb, encoder_outputs, decoder_hidden)
            logits = logits[0, -1, :] / temperature            # (V,)

            # Top-K filtering
            if top_k > 0:
                k = min(top_k, logits.size(-1))
                top_k_vals, _ = torch.topk(logits, k)
                logits[logits < top_k_vals[-1]] = -float('Inf')

            probs = F.softmax(logits, dim=-1)
            next_idx = torch.multinomial(probs, 1).item()

            if next_idx == 0:   # <PAD> — stop
                break

            generated.append(next_idx)
            current_emb = self.embedding(torch.tensor([[next_idx]], dtype=torch.long).to(device))

        return generated

    @torch.no_grad()
    def beam_search(self, seed_indices, max_length, beam_size=5,
                    temperature=1.0, device='cpu'):
        """Beam search for PoetryBiLSTMAttention.

        Encoder runs once; decoder hidden states are maintained per beam.

        Args:
            seed_indices: list[int]  seed token indices
            max_length:   int       max total length (seed included)
            beam_size:   int       number of beams
            temperature: float     temperature scaling on logits
            device:      str

        Returns:
            list[int]  best token sequence (including seed)
        """
        self.eval()
        B = beam_size
        V = self.vocab_size

        # ── Phase 1: encode seed once ──
        seed_t = torch.tensor([seed_indices], dtype=torch.long).to(device)  # (1, S)
        encoder_outputs, dec_hidden = self.encode(seed_t)
        # encoder_outputs: (1, src_len, enc_dim)
        # dec_hidden: (h, c) each (num_layers, 1, dec_dim)

        # First decode step from last seed token
        last_emb = self.embedding(seed_t[:, -1:])           # (1, 1, E)
        logits, dec_hidden = self.decode_step(last_emb, encoder_outputs, dec_hidden)
        logits = logits[0, -1, :] / temperature              # (V,)
        log_probs = F.log_softmax(logits, dim=-1)            # (V,)

        # Top-B initial next tokens
        top_scores, top_tokens = torch.topk(log_probs, B)  # (B,)

        # ── Expand for B beams ──
        # encoder_outputs: (1, src_len, enc_dim) → (B, src_len, enc_dim)
        enc_outputs_B = encoder_outputs.expand(B, -1, -1).contiguous()

        # decoder hidden: (num_layers, 1, dec_dim) → (num_layers, B, dec_dim)
        h, c = dec_hidden
        h_B = h.expand(-1, B, -1).contiguous()
        c_B = c.expand(-1, B, -1).contiguous()
        dec_hidden_B = (h_B, c_B)

        # Initialize beam state
        beam_seqs = [seed_indices + [top_tokens[i].item()] for i in range(B)]
        beam_scores = top_scores.clone()  # (B,)

        finished_seqs = []
        finished_scores = []

        # ── Phase 2: iterative beam expansion ──
        remaining_steps = max_length - len(seed_indices) - 1
        for _step in range(remaining_steps):
            if len(beam_seqs) == 0:
                break

            # Embed last token of each beam → (B, 1, E)
            last_tokens = torch.tensor([[s[-1]] for s in beam_seqs],
                                       dtype=torch.long).to(device)
            prev_emb = self.embedding(last_tokens)                    # (B, 1, E)

            # Decode step: batched over B beams
            logits, dec_hidden_B = self.decode_step(prev_emb, enc_outputs_B, dec_hidden_B)
            logits = logits[:, -1, :] / temperature                    # (B, V)
            log_probs = F.log_softmax(logits, dim=-1)                  # (B, V)

            # Candidate scores
            candidate_scores = beam_scores.unsqueeze(1) + log_probs    # (B, V)
            flat = candidate_scores.view(-1)                           # (B*V,)
            top_scores, top_pos = torch.topk(flat, B * 2)

            beam_parents = top_pos // V
            token_ids    = top_pos % V

            # Build new beams
            new_beams = []
            new_scores_list = []
            new_h_list, new_c_list = [], []
            h_all, c_all = dec_hidden_B

            for i in range(B * 2):
                if len(new_beams) >= B:
                    break

                p = beam_parents[i].item()
                t = token_ids[i].item()
                score = top_scores[i].item()

                if t == 0:   # <PAD>
                    continue

                new_seq = beam_seqs[p] + [t]

                if t == 2:   # <EOS>
                    finished_seqs.append(new_seq)
                    finished_scores.append(score / len(new_seq))
                else:
                    new_beams.append(new_seq)
                    new_scores_list.append(score)
                    new_h_list.append(h_all[:, p:p+1, :])
                    new_c_list.append(c_all[:, p:p+1, :])

            if len(new_beams) == 0:
                break

            beam_seqs = new_beams
            beam_scores = torch.tensor(new_scores_list, device=device)
            dec_hidden_B = (torch.cat(new_h_list, dim=1),
                            torch.cat(new_c_list, dim=1))

        # ── Phase 3: select best ──
        for seq, score in zip(beam_seqs, beam_scores.tolist()):
            finished_seqs.append(seq)
            finished_scores.append(score / len(seq))

        if not finished_seqs:
            return seed_indices

        best_idx = max(range(len(finished_scores)), key=lambda i: finished_scores[i])
        return finished_seqs[best_idx]


# ============================================================================
# Factory
# ============================================================================

def create_model(model_type='lstm', vocab_size=5000, **kwargs):
    """Factory function for model creation.

    Args:
        model_type: 'lstm' | 'attention' | 'bilstm_attn'
        vocab_size: int
        **kwargs:   forwarded to model constructor

    Returns:
        nn.Module
    """
    if model_type == 'lstm':
        return PoetryLSTM(vocab_size, **kwargs)
    elif model_type in ('attention', 'bilstm_attn'):
        return PoetryBiLSTMAttention(vocab_size, **kwargs)
    else:
        raise ValueError(f"Unknown model type: {model_type}. Use 'lstm' or 'attention'.")
