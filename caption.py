"""Train a visual decoder, select by validation loss and score free-running captions."""

import sys, json, re, time
from pathlib import Path
from collections import Counter
import torch, numpy as np
from torch import nn
from torch.nn import functional as F
from nltk.translate.bleu_score import corpus_bleu


def tokens(s):
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.lower())


class Decoder(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.project = nn.Linear(512, 192)
        self.word = nn.Embedding(n, 192, padding_idx=0)
        self.lstm = nn.LSTM(192, 192, batch_first=True)
        self.head = nn.Linear(192, n)
        self.drop = nn.Dropout(0.25)

    def start(self, x):
        h = self.project(x).tanh().unsqueeze(0)
        return (h, h)

    def forward(self, x, ids):
        h, _ = self.lstm(self.drop(self.word(ids)), self.start(x))
        return self.head(self.drop(h))

    @torch.no_grad()
    def predict(self, x, vocab):
        state = self.start(x)
        ids = torch.ones(len(x), 1, dtype=torch.long)
        outputs = []
        for t in range(24):
            h, state = self.lstm(self.word(ids), state)
            scores = self.head(h)
            scores[:, :, [0, 1, 3]] = -torch.inf
            ids = scores.argmax(2)
            outputs.append(ids)
        return [
            [vocab[i] for i in row[: row.index(2) if 2 in row else len(row)]]
            for row in torch.cat(outputs, 1).tolist()
        ]


def load(root, split):
    x, refs = torch.load(root / (split + ".pt"), weights_only=True)
    return x, [[tokens(s) for s in group] for group in refs]


def score(refs, hyp):
    return {
        "bleu1": corpus_bleu(refs, hyp, weights=(1.0,)),
        "bleu4": corpus_bleu(refs, hyp),
        "distinct": len(set(map(tuple, hyp))),
        "mean_words": float(np.mean(list(map(len, hyp)))),
    }


def main(root, seed=451):
    torch.set_num_threads(4)
    torch.manual_seed(seed)
    x, train = load(root, "train")
    v, valid = load(root, "validation")
    mu = x.mean(0)
    sd = x.std(0).clamp(min=0.01)
    counts = Counter(w for g in train for s in g for w in s)
    vocab = ["<pad>", "<bos>", "<eos>", "<unk>"] + sorted(
        k for k, c in counts.items() if c >= 6
    )
    print(len(vocab), "tokens")
    ids = {w: i for i, w in enumerate(vocab)}

    def encode(refs):
        return nn.utils.rnn.pad_sequence(
            [
                torch.tensor([1] + [ids.get(w, 3) for w in s[:23]] + [2])
                for g in refs
                for s in g
            ],
            batch_first=True,
        )

    yt, yv = encode(train), encode(valid)
    model = Decoder(len(vocab))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)

    def epoch(x, y, training):
        model.train(training)
        ix = torch.randperm(len(y)) if training else torch.arange(len(y))
        loss_total, n = 0.0, 0
        for batch in ix.split(160):
            z = y[batch]
            target = z[:, 1:]
            count = target.ne(0).sum().item()
            pred = model((x[batch // 5] - mu) / sd, z[:, :-1])
            loss = F.cross_entropy(pred.flatten(0, 1), target.flatten(), ignore_index=0)
            if training:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            loss_total += loss.item() * count
            n += count
        return loss_total / n

    best = float("inf")
    history = []
    for e in range(1, 11):
        t = time.time()
        tr = epoch(x, yt, True)
        with torch.no_grad():
            val = epoch(v, yv, False)
        history.append([e, tr, val])
        print(e, tr, val, round(time.time() - t, 2), flush=True)
        if val < best:
            best = val
            chosen = e
            torch.save((model.state_dict(), mu, sd, vocab), root / "decoder.pt")
        elif e - chosen >= 2:
            break
    model.load_state_dict(torch.load(root / "decoder.pt", weights_only=True)[0])
    model.eval()
    test, refs = load(root, "test")
    t = time.perf_counter()
    idx = (F.normalize(test) @ F.normalize(x).T).argmax(1).tolist()
    retrieval = [train[i][0] for i in idx]
    base_time = time.perf_counter() - t
    t = time.perf_counter()
    pred = model.predict((test - mu) / sd, vocab)
    gen_time = time.perf_counter() - t
    shuffled = model.predict((test.roll(1, 0) - mu) / sd, vocab)
    result = dict(
        train=len(train),
        validation=len(valid),
        test=len(refs),
        vocabulary=len(vocab),
        selected_epoch=chosen,
        history=history,
        seed=seed,
        nearest=score(refs, retrieval),
        decoder=score(refs, pred),
        shifted=score(refs, shuffled),
        seconds_for_1000_cached_images={"retrieval": base_time, "decoder": gen_time},
    )
    (root / "captions.json").write_text(json.dumps([refs, retrieval, pred, shuffled]))
    print(result)
    Path("metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        main(Path(sys.argv[1]))
    else:
        from PIL import Image
        from features import encoder

        weights, mu, sd, vocab = torch.load(
            sys.argv[1], map_location="cpu", weights_only=True
        )
        model = Decoder(len(vocab))
        model.load_state_dict(weights)
        model.eval()
        net, prep = encoder()
        with torch.no_grad():
            vector = net(
                prep(Image.open(sys.argv[2]).convert("RGB"))[None].to(
                    next(net.parameters()).device
                )
            ).cpu()
            print(" ".join(model.predict((vector - mu) / sd, vocab)[0]))
