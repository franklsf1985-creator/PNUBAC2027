**English** | [한국어](README.ko.md) | [中文](README.zh.md)

# AI Review Detector

This web app estimates how likely it is that a product review in English, Chinese or Korean was written by AI. The model was fine-tuned from [Laya multilingual](https://huggingface.co/convaiinnovations/laya-multilingual).

- **Interface language**: English (default), Chinese or Korean. Switch it on the login page or at the top right. Reasons from the large language model follow the selected language, and quotes from the review stay in their original language.
- **Check one review**: enter a review and click "Check" to see the AI probability and the result. A probability of 50% or higher counts as AI-generated or AI-assisted. To change this cutoff, edit `cutoff` in `model/meta.json`. No retraining is needed.
- **Check many reviews**: fill in the Excel template from the app or use your own `.xlsx` file (one review per row, up to 100 reviews). Upload it, then download it with the results added.
- **Reasons (optional)**: after a check, choose ChatGPT, Claude, Gemini, Kimi, Qwen or DeepSeek and enter your own API key. The model then explains the result. The reasons are prepared in all three languages at once, so you can switch languages without waiting. For an Excel file, they are written into the file.
- **Start over**: the red button clears all results and returns to the first page. Download the results you need before you click it.

Limit per review: 300 words in English, 400 characters in Chinese or 600 characters in Korean. Punctuation and spaces are not counted.

## Run it on your computer

You need Python 3.12 or newer.

```
pip install -r requirements.txt
streamlit run app.py
```

When the page opens, log in with the account `admin`. The password is not in the code. On your own computer, copy `.streamlit/secrets.example.toml` to `.streamlit/secrets.toml` and enter a password there. When you deploy to Streamlit, paste the same content into Secrets under Advanced settings.

`requirements.txt` installs the right PyTorch for each system: the standard version on Windows and Mac, and a much smaller CPU version on Linux, including Streamlit's cloud. Python 3.12 to 3.14 are supported.

## Files

| File | Purpose |
|---|---|
| `app.py` | The web page |
| `style.css`, `.streamlit/config.toml` | Page style and colors |
| `login.py` | Login page and language switch |
| `i18n.py` | All interface text in English, Chinese and Korean |
| `detector.py` | Loads Laya and the fine-tuned weights, calculates the probability, and explains our changes to Laya |
| `llm_explain.py` | Asks a large language model for reasons. The default model names are set here |
| `excel_io.py` | Reads and writes Excel files |
| `text_rules.py` | Detects the language, checks the length, and decides whether a result is uncertain |
| `review_template.xlsx` | The Excel template that users can download |
| `model/` | The fine-tuned weights and settings, created by the training notebook |

## Training data

| Language | Human reviews from | AI reviews |
|---|---|---|
| English | Amazon | Human reviews rewritten by AI |
| Chinese | JD.com | Human reviews rewritten by AI |
| Korean | Coupang (about 2,000 selected) | The same reviews, rewritten one by one by Claude |

We also added 605 AI reviews that Claude wrote from scratch (385 Chinese, 160 Korean, 60 English). They were used only for training.

Reviews shorter than 20 characters (20 words in English) were not used for training, so results for such short reviews are less reliable. Reviews longer than 200 words in English or 300 characters in Chinese were not used either, and the longest Korean review has 220 characters. The review data is not included in this repository.

## Test results

The model was tested on 3,552 reviews that were not used for training. A probability of **50%** or higher (the cutoff) counted as AI-generated:

| Reviews | Number | Human-written reviews recognized | AI-generated reviews recognized | Overall accuracy |
| --- | --- | --- | --- | --- |
| **All** | 3,552 | **92.6%** | **94.0%** | **93.3%** |
| English | 1,634 | 94.4% | 94.4% | 94.4% |
| Chinese | 1,318 | 88.6% | 91.2% | 89.9% |
| Korean | 600 | 96.7% | 99.3% | 98.0% |

## Notes

- All AI reviews in this test were rewritten from human reviews. We also checked 96 reviews that AI wrote from scratch (46 by Claude, 50 by Kimi), and the model recognized 89 of them: 18 of 18 in English, 18 of 18 in Korean and 53 of 60 in Chinese. We looked at these results when choosing the cutoff, so real-world performance may be slightly lower.
- Human reviews can be misjudged too. In the test, about 7 of every 100 human reviews were taken for AI, and about 11 of every 100 for Chinese.
- The app accepts longer reviews than those used for training. We checked such reviews separately. Of 354 English reviews with 201 to 300 words, the model recognized 97.1% of the AI reviews and 97.2% of the human reviews. It was right for 21 of 24 Chinese reviews with 301 to 400 characters. Korean reviews longer than 220 characters have not been checked, because our data has none.
- Results are estimates made by a model. They do not prove whether a review is genuine.
- The large language model writes its reasons afterwards, based on the probability and the review text. They do not show how Laya calculated the result.
- API keys are used only while the page is open and are not saved.
