import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace
import random

import nltk
from nltk import word_tokenize, pos_tag
from nltk.corpus import wordnet
from nltk.stem import WordNetLemmatizer

nltk.download('punkt_tab')  # 替换原punkt，适配新版本NLTK
nltk.download('averaged_perceptron_tagger_eng')  # 用于pos_tag
nltk.download('wordnet')  # 用于同义词替换

class CNNDailyMailDataset(Dataset):
    def __init__(self, seq_len=512, subset_size=15000):
        # 加载CNN/DailyMail数据集（精简版），并截取子集
        self.dataset = load_dataset("cnn_dailymail", "3.0.0", split="train")
        # 随机截取15000个样本（可调整为10K-20K）
        random.seed(42)  # 固定种子保证可复现
        self.dataset = self.dataset.select(random.sample(range(len(self.dataset)), subset_size))
        
        self.seq_len = seq_len
        self.tokenizer = self._train_tokenizer()  # 基于文章和摘要训练tokenizer
        self.vocab_size = self.tokenizer.get_vocab_size()
        self.pad_token_id = self.tokenizer.token_to_id("[PAD]")
        self.bos_token_id = self.tokenizer.token_to_id("[BOS]")  # 摘要起始符
        self.eos_token_id = self.tokenizer.token_to_id("[EOS]")  # 摘要结束符

        # 验证特殊token
        for token in ["[PAD]", "[BOS]", "[EOS]", "[UNK]"]:
            if self.tokenizer.token_to_id(token) is None:
                raise ValueError(f"Tokenizer missing special token: {token}")

    def _train_tokenizer(self):
        # 初始化tokenizer
        tokenizer = Tokenizer(WordLevel(unk_token="[UNK]"))
        tokenizer.pre_tokenizer = Whitespace()
        # 训练tokenizer：合并文章和摘要的文本
        trainer = WordLevelTrainer(
            special_tokens=["[UNK]", "[PAD]", "[BOS]", "[EOS]"],
            min_frequency=2
        )
        # 提取所有文章和摘要文本用于训练
        texts = []
        for item in self.dataset:
            texts.append(item["article"].strip())
            texts.append(item["highlights"].strip())
        # 过滤空文本
        texts = [t for t in texts if t]
        tokenizer.train_from_iterator(texts, trainer=trainer)
        return tokenizer

    def __len__(self):
        return len(self.dataset)

    def _encode_text(self, text, add_bos_eos=False):
        # 编码文本，可选添加BOS/EOS
        tokens = self.tokenizer.encode(text).ids
        if add_bos_eos:
            tokens = [self.bos_token_id] + tokens + [self.eos_token_id]
        # 截断或填充
        if len(tokens) > self.seq_len:
            tokens = tokens[:self.seq_len]
        else:
            tokens = tokens + [self.pad_token_id] * (self.seq_len - len(tokens))
        return torch.tensor(tokens, dtype=torch.long)

    def _augment_text(self, text):
        """文本数据增强：同义替换部分词汇（修复词性标签不匹配问题）"""
        # 1. NLTK pos_tag 标签 → WordNet 支持标签的映射字典
        pos_map = {
            # 名词
            'NN': 'n', 'NNS': 'n', 'NNP': 'n', 'NNPS': 'n',
            # 动词
            'VB': 'v', 'VBD': 'v', 'VBG': 'v', 'VBN': 'v', 'VBP': 'v', 'VBZ': 'v',
            # 形容词
            'JJ': 'a', 'JJR': 'a', 'JJS': 'a',
            # 副词
            'RB': 'r', 'RBR': 'r', 'RBS': 'r'
        }
        
        tokens = word_tokenize(text)
        tagged = pos_tag(tokens)
        lemmatizer = WordNetLemmatizer()
        new_tokens = []
        
        for word, pos in tagged:
            # 2. 提取词性标签的前两位（如 'NN'→'NN'，'N'→'N'），尝试映射
            pos_short = pos[:2]  # 处理如 'N' 这类短标签的情况
            wn_pos = pos_map.get(pos_short, None)
            
            # 3. 仅对 WordNet 支持的词性进行同义替换（避免 KeyError）
            if random.random() < 0.1 and wn_pos is not None:
                synsets = wordnet.synsets(word, pos=wn_pos)
                if synsets:
                    # 取第一个同义词（避免歧义）
                    synonym = synsets[0].lemmas()[0].name()
                    # 处理同义词中的下划线（如 'machine_learning'→'machine learning'）
                    synonym = synonym.replace('_', ' ')
                    new_tokens.append(synonym)
                    continue
            
            # 不支持的词性或无同义词，保留原词
            new_tokens.append(word)
        
        return ' '.join(new_tokens)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        article = item["article"].strip()
        highlights = item["highlights"].strip()

        if random.random() < 0.5:
            article = self._augment_text(article)
            highlights = self._augment_text(highlights)
        
        src = self._encode_text(article, add_bos_eos=False)
        tgt = self._encode_text(highlights, add_bos_eos=True)
        
        return src, tgt

def get_data_loader(batch_size=16, seq_len=512, subset_size=15000):
    """获取训练数据加载器"""
    dataset = CNNDailyMailDataset(seq_len=seq_len, subset_size=subset_size)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True), dataset.vocab_size, dataset.pad_token_id