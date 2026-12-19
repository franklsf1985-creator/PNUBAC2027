"""加载“官方 Laya 多语言底座 + 我们微调过的权重”，计算评论由 AI 生成的概率。"""
import json
from pathlib import Path

import laya
import torch
from safetensors.torch import load_file

from text_rules import normalize_text

QUESTION_ID = "source"


class HalfPrecisionEmbedding(torch.nn.Module):
    """用半精度存放词表，计算时再转回单精度。

    词表占了模型一半以上的参数，在 Linux 云服务器上这样约省 400MB 内存。
    官方发布的权重本来就是半精度，所以检测结果不变。
    """

    def __init__(self, embedding):
        super().__init__()
        self.weight = torch.nn.Parameter(embedding.weight.detach().half(), requires_grad=False)

    def forward(self, token_ids):
        return torch.nn.functional.embedding(token_ids, self.weight).float()


class AverageTokens(torch.nn.Module):
    """对一条评论所有 token 的向量求平均，得到代表整条评论的一个向量。

    Laya 读到的内容是“问题 + 选项 + 评论”。前面的问题和选项每次都一样，不参与平均。
    """

    def __init__(self, question_tokens):
        super().__init__()
        self.question_tokens = question_tokens

    def forward(self, states, src_key_padding_mask):   # states 的形状：[评论数, token 数, 向量长度]
        keep = (~src_key_padding_mask).to(states.dtype)   # 补齐用的空位不参与平均
        keep[:, :self.question_tokens] = 0
        average = (states * keep[:, :, None]).sum(1) / keep.sum(1, keepdim=True)
        return average[:, None].expand_as(states)


class OptionClassifier(torch.nn.Module):
    """给“真人”和“AI”两个选项分别打分，每个选项有自己的一套参数。"""

    def __init__(self, width, options=2):
        super().__init__()
        self.norm = torch.nn.LayerNorm(width)
        self.dropout = torch.nn.Dropout(0.1)   # 训练时随机忽略一部分信息，避免死记硬背；预测时不起作用
        self.weight = torch.nn.Parameter(torch.zeros(options, width))
        self.bias = torch.nn.Parameter(torch.zeros(options))

    def forward(self, states):   # 形状：[评论数, 选项数, 向量长度]
        return ((self.dropout(self.norm(states)) * self.weight).sum(-1) + self.bias).unsqueeze(-1)


def use_review_classifier(model, layers, question_tokens):
    """把 Laya 改成专门区分真人和 AI 评论的模型。

    1. 只保留编码器的前 layers 层。AI 评论常常是把真人评论换个说法，意思一样，差别在用词和语气。
       编码器越靠后的层越关注意思，反而会丢掉这些差别；去掉后面的层更准，也更快。
    2. 把自带的决策头换成“求平均 + 分类层”。自带的决策头是为任意问题设计的，
       我们实验时它会淹没编码器找到的写作特点，微调后准确率一直停在 50% 左右。
    """
    model.encoder.layers = model.encoder.layers[:layers]
    model.head.layers = torch.nn.ModuleList([AverageTokens(question_tokens)])
    model.scorer = OptionClassifier(model.encoder.config.hidden_size)
    torch.nn.init.zeros_(model.type_emb.weight)   # 问题类型只有一种，不需要再加类型信息


class ReviewDetector:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        self.cutoff = self.meta.get("cutoff", 0.5)   # AI 概率达到这个值，才判断为 AI 生成
        self.questions = json.loads((model_dir / "question.json").read_text(encoding="utf-8"))

        # 1. 下载（首次）并加载官方底座；revision 固定版本，避免官方更新后结果变化
        self.agent = laya.load(
            self.meta["base_model"],
            revision=self.meta["base_revision"],
            device="cpu",
            calibration=str(model_dir / "calibration.json"),
        )
        # 2. 改成训练时的结构，再用训练时保存的权重覆盖对应的层
        use_review_classifier(self.agent.model, self.meta["layers"], self.meta["question_tokens"])
        weights = load_file(str(model_dir / "finetuned_weights.safetensors"))
        unexpected = self.agent.model.load_state_dict(weights, strict=False).unexpected_keys
        if unexpected:
            raise ValueError(f"微调权重与底座不匹配：{unexpected[:3]}")
        # 3. 减少内存占用，免费云服务器的内存有限
        embeddings = self.agent.model.encoder.embeddings
        embeddings.tok_embeddings = HalfPrecisionEmbedding(embeddings.tok_embeddings)
        self.agent.model.eval()

    def predict(self, texts, batch_size=8, on_progress=None):
        """返回每条评论的 AI 生成概率（0 到 1 之间的小数），顺序与输入一致。"""
        texts = [normalize_text(t) for t in texts]
        probs = [None] * len(texts)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))   # 长度相近的一起算，速度更快
        for start in range(0, len(texts), batch_size):
            rows = order[start:start + batch_size]
            results = self.agent.predict_batch(
                [texts[i] for i in rows],
                self.questions,
                max_len=self.meta["max_len"],
                head_max_len=self.meta["head_max_len"],
            )
            for i, r in zip(rows, results):
                probs[i] = r["answers"][QUESTION_ID]["probabilities"]["ai"]
            if on_progress:
                on_progress(start + len(rows), len(texts))
        return probs
