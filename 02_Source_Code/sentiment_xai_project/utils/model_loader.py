from transformers import AutoTokenizer, AutoModelForSequenceClassification

def load_model():
    model_name = "distilbert-base-uncased-finetuned-sst-2-english"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        output_attentions=True  # 必须开启，返回注意力权重
    )
    model.eval()
    return model, tokenizer
