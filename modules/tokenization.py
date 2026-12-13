import re
from collections import Counter
from typing import ClassVar


class BPETokenizer:
    END_OF_WORD = "</w>"

    def __init__(self) -> None:
        self._vocab: dict[str, int] = {}
        self._id_to_token: dict[int, str] = {}
        self._merges: list[tuple[str, str]] = []
        self._fitted = False

    def _split_word(self, word: str) -> list[str]:
        return [*word[:-1], word[-1] + self.END_OF_WORD]

    @staticmethod
    def _merge(tokens: list[str], pair: tuple[str, str]) -> list[str]:
        left, right = pair
        merged = []
        index = 0

        while index < len(tokens):
            if (
                index + 1 < len(tokens)
                and tokens[index] == left
                and tokens[index + 1] == right
            ):
                merged.append(left + right)
                index += 2
            else:
                merged.append(tokens[index])
                index += 1
        return merged

    def fit(self, corpus: list[str], vocab_size: int) -> None:
        if vocab_size < 1:
            raise ValueError("vocab_size must be positive")

        word_counts = Counter(word for line in corpus for word in line.split())
        splits = {word: self._split_word(word) for word in word_counts}
        base_tokens = dict.fromkeys(
            token for tokens in splits.values() for token in tokens
        )
        vocab = {token: index for index, token in enumerate(base_tokens)}
        merges = []

        while len(vocab) < vocab_size:
            pair_counts: Counter[tuple[str, str]] = Counter()
            for word, tokens in splits.items():
                for pair in zip(tokens, tokens[1:]):
                    pair_counts[pair] += word_counts[word]

            if not pair_counts:
                break

            pair, _ = pair_counts.most_common(1)[0]
            merges.append(pair)
            vocab.setdefault("".join(pair), len(vocab))
            splits = {
                word: self._merge(tokens, pair)
                for word, tokens in splits.items()
            }

        self._vocab = vocab
        self._id_to_token = {index: token for token, index in vocab.items()}
        self._merges = merges
        self._fitted = True

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit before encoding or decoding")

    def encode(self, text: str) -> list[int]:
        self._check_fitted()
        token_ids = []
        for word in text.split():
            tokens = self._split_word(word)
            for pair in self._merges:
                tokens = self._merge(tokens, pair)
            token_ids.extend(self._vocab[token] for token in tokens)
        return token_ids

    def decode(self, token_ids: list[int]) -> str:
        self._check_fitted()
        text = "".join(self._id_to_token[index] for index in token_ids)
        return text.replace(self.END_OF_WORD, " ").strip()

    @property
    def vocab(self) -> dict[str, int]:
        return self._vocab.copy()


class SmilesTokenizer:
    SPECIAL_TOKENS: ClassVar[list[str]] = ["<pad>", "<unk>", "<bos>", "<eos>"]
    _SMILES_REGEX = re.compile(r"\[[^\]]+\]|Br|Cl|[A-Za-z0-9@#%=\\/+\.()\-]")

    def __init__(self) -> None:
        self._token_to_idx: dict[str, int] = {}
        self._idx_to_token: dict[int, str] = {}

    def tokenize(self, smiles: str) -> list[str]:
        return self._SMILES_REGEX.findall(smiles)

    def fit(self, smiles_list: list[str]) -> None:
        tokens = {
            token for smiles in smiles_list for token in self.tokenize(smiles)
        }
        vocabulary = self.SPECIAL_TOKENS + sorted(tokens)
        self._token_to_idx = {
            token: index for index, token in enumerate(vocabulary)
        }
        self._idx_to_token = dict(enumerate(vocabulary))

    def _check_fitted(self) -> None:
        if not self._token_to_idx:
            raise RuntimeError("Call fit before encoding or decoding")

    def encode(self, smiles: str, add_special: bool = True) -> list[int]:
        self._check_fitted()
        vocab = self._token_to_idx
        tokens = self.tokenize(smiles)
        if add_special:
            tokens = ["<bos>", *tokens, "<eos>"]
        return [vocab.get(token, vocab["<unk>"]) for token in tokens]

    def decode(self, token_ids: list[int], skip_special: bool = True) -> str:
        self._check_fitted()
        tokens = []
        for index in token_ids:
            token = self._idx_to_token.get(index)
            if token is not None:
                if not skip_special or token not in self.SPECIAL_TOKENS:
                    tokens.append(token)
        return "".join(tokens)

    @property
    def vocab(self) -> dict[str, int]:
        return self._token_to_idx.copy()

    @property
    def vocab_size(self) -> int:
        return len(self._token_to_idx)
