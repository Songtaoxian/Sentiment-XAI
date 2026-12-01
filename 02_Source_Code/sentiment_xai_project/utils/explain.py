import torch

def get_prediction_and_attn(model, tokenizer, text):
    # tokenize
    inputs = tokenizer(
        text,
        return_tensors="pt",
        add_special_tokens=True
    )
    with torch.no_grad():
        outputs = model(**inputs)

    logits = outputs.logits
    probs = torch.softmax(logits, dim=1)[0]
    pred_idx = torch.argmax(probs).item()
    label = model.config.id2label[pred_idx]
    confidence = probs[pred_idx].item()

    # 取最后一层注意力：[CLS] token 对所有token的权重
    attentions = outputs.attentions[-1]  # last layer, shape: [1, heads, seq_len, seq_len]
    avg_attn = attentions.mean(dim=1)   # 多头取平均
    cls_attn = avg_attn[0, 0, :]        # CLS token 对各个位置的attention分数

    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    return tokens, cls_attn.numpy(), label, confidence


def merge_subwords(tokens, attn_scores):
    """合并BERT subword（##开头），还原原始单词，合并权重"""
    merged_words = []
    merged_scores = []
    current_word = ""
    current_score = 0.0

    for token, score in zip(tokens, attn_scores):
        if token in ["[CLS]", "[SEP]"]:
            continue
        if token.startswith("##"):
            current_word += token[2:]
            current_score += score
        else:
            if current_word != "":
                merged_words.append(current_word)
                merged_scores.append(current_score)
            current_word = token
            current_score = score
    # add last word
    if current_word != "":
        merged_words.append(current_word)
        merged_scores.append(current_score)

    # normalize score to [0,1]
    import numpy as np
    merged_scores = np.array(merged_scores)
    if merged_scores.max() > 0:
        merged_scores = merged_scores / merged_scores.max()
    return merged_words, merged_scores
