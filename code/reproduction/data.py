import hashlib
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import torch


REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
SPLIT_COUNTS = {"train": 600, "validation": 60, "test": 60}
RAW_SHA256 = {
    "train": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    "test": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
}
TITLE = re.compile(r"=\s+[^=].*?\s+=")
IGNORE_INDEX = -100


def sha256_file(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def atomic_write(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}-", delete=False) as handle:
        temp = Path(handle.name)
    try:
        writer(temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def save_json(path, value):
    atomic_write(path, lambda temp: temp.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    ))


def save_torch(path, value):
    def write(temp):
        with temp.open("wb") as handle:
            torch.save(value, handle)

    atomic_write(path, write)


def articles_from_rows(rows):
    rows = [row.strip() for row in rows]
    starts = [
        index for index, row in enumerate(rows)
        if TITLE.fullmatch(row)
        and row.split()[1] != "="
        and row.split()[-2] != "="
        and (index == 0 or not rows[index - 1])
        and (index == len(rows) - 1 or not rows[index + 1])
    ]
    if not starts or any(rows[:starts[0]]):
        raise ValueError("WikiText split has text outside recognized article boundaries")
    return ["\n".join(rows[start:end]).strip()
            for start, end in zip(starts, starts[1:] + [len(rows)])]


def download_files(directory):
    for split in SPLIT_COUNTS:
        path = directory / f"{split}-00000-of-00001.parquet"
        if not path.exists():
            url = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REVISION}/wikitext-2-raw-v1/{path.name}"

            def download(temp):
                with urlopen(url, timeout=60) as response, temp.open("wb") as target:
                    shutil.copyfileobj(response, target)

            atomic_write(path, download)


def prepare(out, raw, *, fetch, vocab_size=8192):
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer, __version__, decoders, models, pre_tokenizers, trainers

    if vocab_size < 259:
        raise ValueError("Byte-level BPE requires space for 256 bytes and three specials")
    if fetch:
        download_files(raw)
    articles = {}
    raw_hashes = {}
    for split, expected in SPLIT_COUNTS.items():
        path = raw / f"{split}-00000-of-00001.parquet"
        raw_hashes[split] = sha256_file(path)
        if raw_hashes[split] != RAW_SHA256[split]:
            raise ValueError(f"{path} does not match the pinned WikiText-2 raw release")
        rows = pq.read_table(path, columns=["text"])["text"].to_pylist()
        articles[split] = articles_from_rows(rows)
        if len(articles[split]) != expected:
            raise ValueError(f"Expected {expected} articles in {split}, got {len(articles[split])}")
    seen = {}
    for split, docs in articles.items():
        for doc in docs:
            digest = hashlib.sha256(doc.encode()).hexdigest()
            if digest in seen and seen[digest] != split:
                raise ValueError(f"Duplicate article across {split} and {seen[digest]}")
            seen[digest] = split

    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.train_from_iterator(articles["train"], trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=2, special_tokens=["<pad>", "<bos>", "<eos>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False,
    ), length=len(articles["train"]))
    splits = {
        split: [torch.tensor(item.ids, dtype=torch.int32) for item in
                tokenizer.encode_batch(docs, add_special_tokens=False)]
        for split, docs in articles.items()
    }
    encoder_hash = hashlib.sha256(tokenizer.to_str().encode()).hexdigest()
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer_json = tokenizer.to_str()
    metadata = {
        "dataset": "Salesforce/wikitext",
        "variant": "wikitext-2-raw-v1",
        "revision": REVISION,
        "raw_sha256": raw_hashes,
        "tokenizers_version": __version__,
        "encoder_sha256": encoder_hash,
        "tokenizer_sha256": hashlib.sha256(tokenizer_json.encode()).hexdigest(),
        "vocab_size": tokenizer.get_vocab_size(),
        "pad_id": tokenizer.token_to_id("<pad>"),
        "splits": {
            split: {"articles": len(docs), "tokens": sum(len(doc) for doc in docs)}
            for split, docs in splits.items()
        },
    }
    save_torch(out, {"splits": splits, "tokenizer": tokenizer_json, "metadata": metadata})
    return metadata


def load_corpus(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def block_indices(docs, context):
    return [
        (article, start, min(start + context, len(doc) - 1))
        for article, doc in enumerate(docs)
        for start in range(0, len(doc) - 1, context)
    ]


def batch_blocks(docs, refs, pad_id):
    width = max(end - start for _, start, end in refs)
    inputs = torch.full((len(refs), width), pad_id, dtype=torch.long)
    labels = torch.full_like(inputs, IGNORE_INDEX)
    for row, (article, start, end) in enumerate(refs):
        tokens = docs[article][start:end + 1]
        inputs[row, :end - start] = tokens[:-1]
        labels[row, :end - start] = tokens[1:]
    return inputs, labels


class TrainingBlocks:
    def __init__(self, docs, context, microbatch, pad_id, seed, order_context=None):
        self.docs = docs
        self.context = context
        self.refs = block_indices(docs, order_context or context)
        if not self.refs:
            raise ValueError("Training corpus has no next-token targets")
        self.microbatch = microbatch
        self.pad_id = pad_id
        self.seed = seed
        self.epoch = 0
        self.cursor = 0
        self.used = 0
        self._pending = None
        self._shuffle()

    def _shuffle(self):
        spans = self.refs.copy()
        random.Random(self.seed + self.epoch).shuffle(spans)
        self.order = [(article, left, min(end, left + self.context))
                      for article, start, end in spans
                      for left in range(start, end, self.context)]

    def state_dict(self):
        return {"epoch": self.epoch, "cursor": self.cursor, "used": self.used}

    def load_state_dict(self, state):
        self.epoch, self.cursor, self.used = (state[key] for key in ("epoch", "cursor", "used"))
        self._pending = None
        self._shuffle()

    def take(self, remaining):
        if self._pending is None:
            refs = self.order[self.cursor:self.cursor + self.microbatch]
            inputs, labels = batch_blocks(self.docs, refs, self.pad_id)
            self._pending = inputs, labels, labels.reshape(-1).ne(IGNORE_INDEX).nonzero().flatten()
        inputs, labels, valid = self._pending
        stop = min(self.used + remaining, len(valid))
        rows = valid[self.used:stop]
        count = len(rows)
        self.used = stop
        if stop == len(valid):
            self.cursor += self.microbatch
            self.used = 0
            self._pending = None
            if self.cursor >= len(self.order):
                self.epoch += 1
                self.cursor = 0
                self._shuffle()
        # Keep all original input tokens when a quota cuts a block in two.
        return inputs, rows, labels.reshape(-1)[rows], count


def target_panel(docs, split, max_context, *, stride=64, cap=32, seed=57, limit=None):
    refs = []
    for article, doc in enumerate(docs):
        choices = list(range(max_context, len(doc), stride))
        if len(choices) > cap:
            choices = sorted(choices, key=lambda t: hashlib.sha256(
                f"{split}:{article}:{t}:{seed}".encode()
            ).digest())[:cap]
        refs.extend((article, t) for t in sorted(choices))
    if limit is not None and limit < len(refs):
        # Small smoke panels use different articles before revisiting an article.
        by_article = Counter()
        ranked = []
        for article, target in refs:
            ranked.append((by_article[article], article, target))
            by_article[article] += 1
        refs = [(a, t) for _, a, t in sorted(ranked)[:limit]]
    if not refs:
        raise ValueError(f"No {split} targets with at least {max_context} preceding tokens")
    return refs
