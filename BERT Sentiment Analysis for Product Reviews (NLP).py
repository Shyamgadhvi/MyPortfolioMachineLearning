from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments

class SentimentClassifier:
    def __init__(self, model_name='bert-base-uncased'):
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)

    def preprocess_data(self, texts):
        return self.tokenizer(texts, padding=True, truncation=True, return_tensors="pt")

    def fine_tune(self, train_dataset, eval_dataset):
        training_args = TrainingArguments(output_dir='./results', num_train_epochs=3)
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset
        )
        trainer.train()