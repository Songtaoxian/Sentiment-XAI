from utils.model_loader import load_model
from utils.explain import get_prediction_and_attn, merge_subwords
from utils.visualizer import print_highlight_text, plot_heatmap

if __name__ == "__main__":
    print("=== Sentiment Analysis + XAI Attention Visualizer ===")
    print("Loading model...")
    model, tokenizer = load_model()
    print("Model loaded. Input 'quit' to exit.\n")

    while True:
        text = input("Please input your review: ")
        if text.strip().lower() == "quit":
            break
        if not text.strip():
            continue

        tokens, attn_scores, label, conf = get_prediction_and_attn(model, tokenizer, text)
        words, word_scores = merge_subwords(tokens, attn_scores)

        print(f"\nPrediction: {label}, Confidence: {conf:.3f}")
        print("Word importance (normalized):")
        for w, s in zip(words, word_scores):
            print(f"{w}: {s:.3f}", end="  ")
        print("\nHighlighted text (red=high importance):")
        print_highlight_text(words, word_scores)
        plot_heatmap(words, word_scores)
        print("-"*60)
