import numpy as np


def merge_subwords(tokens, attn_scores):
    """合并 BERT subword（## 开头），还原原始单词，并将权重按最大值归一化到 [0, 1]。"""
    merged_words = []
    merged_scores = []
    current_word = ""
    current_score = 0.0

    for token, score in zip(tokens, attn_scores):
        if token in ("[CLS]", "[SEP]"):
            continue
        score_val = float(score)
        if token.startswith("##"):
            if current_word == "":
                current_word = token[2:]
                current_score = score_val
            else:
                current_word += token[2:]
                current_score += score_val
        else:
            if current_word != "":
                merged_words.append(current_word)
                merged_scores.append(current_score)
            current_word = token
            current_score = score_val

    if current_word != "":
        merged_words.append(current_word)
        merged_scores.append(current_score)

    merged_scores = np.array(merged_scores, dtype=np.float64)
    if merged_scores.size == 0:
        return merged_words, merged_scores

    max_val = float(merged_scores.max())
    if max_val > 0.0:
        merged_scores = merged_scores / max_val
    return merged_words, merged_scores
