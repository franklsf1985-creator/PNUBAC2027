# AI 评论检测

判断一条中文、英文或韩文商品评论由 AI 生成的概率。模型是在 [Laya 多语言版](https://huggingface.co/convaiinnovations/laya-multilingual) 上微调得到的。

- **单条检测**：输入评论，点击“确定”，显示 AI 生成概率。
- **批量检测**：上传 `.xlsx`（每行一条评论，最多 100 条），下载带检测结果的 Excel。
- **判断依据（可选）**：检测完成后，可以选择 ChatGPT、Claude、Gemini、Kimi、Qwen 或 DeepSeek，输入自己的 API Key，由大模型说明依据。批量检测时依据会写进 Excel。

单条评论上限：中文 300 字、英文 200 个单词、韩文 500 字（不计标点和空格）。

## 本地运行

需要 Python 3.12。

```
pip install -r requirements.txt
streamlit run app.py
```

打开网页后先登录，账户是 `admin`。密码不在代码里：本地运行时，把 `.streamlit/secrets.example.toml` 复制为 `.streamlit/secrets.toml` 并填写密码；部署到 Streamlit 时，把同样的内容填进 Advanced settings 的 Secrets。

`requirements.txt` 用的是 Linux 云端的 PyTorch 版本；在 Windows 或 Mac 上，把 `torch==2.16.0+cpu` 改成 `torch==2.16.0` 再安装。

## 文件

| 文件 | 作用 |
|---|---|
| `app.py` | 网页界面 |
| `login.py` | 登录页 |
| `detector.py` | 加载 Laya 和微调权重，计算概率 |
| `llm_explain.py` | 调用大模型说明依据；默认模型名在这里修改 |
| `excel_io.py` | 读写 Excel |
| `text_rules.py` | 判断语言、检查长度 |
| `model/` | 微调后的权重和设置，由训练 notebook 生成 |

## 说明

检测结果是模型的推测，不能当作评论真伪的证据。大模型给出的依据是根据概率和原文事后归纳的，不是 Laya 内部的计算过程。API Key 只在网页打开期间使用，不会保存。
