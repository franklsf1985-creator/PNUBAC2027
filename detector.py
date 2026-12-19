"""加载“官方 Laya 多语言底座 + 我们微调过的权重”，计算评论由 AI 生成的概率。"""
import json
from pathlib import Path

import laya
import torch
from safetensors.torch import load_file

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


class ReviewDetector:
    def __init__(self, model_dir):
        model_dir = Path(model_dir)
        self.meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        self.questions = json.loads((model_dir / "question.json").read_text(encoding="utf-8"))

        # 1. 下载（首次）并加载官方底座；revision 固定版本，避免官方更新后结果变化
        self.agent = laya.load(
            self.meta["base_model"],
            revision=self.meta["base_revision"],
            device="cpu",
            calibration=str(model_dir / "calibration.json"),
        )
        # 2. 用训练时保存的权重覆盖对应的层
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
        texts = list(texts)
        probs = []
        for start in range(0, len(texts), batch_size):
            results = self.agent.predict_batch(
                texts[start:start + batch_size],
                self.questions,
                max_len=self.meta["max_len"],
                head_max_len=self.meta["head_max_len"],
            )
            probs += [r["answers"][QUESTION_ID]["probabilities"]["ai"] for r in results]
            if on_progress:
                on_progress(len(probs), len(texts))
        return probs
