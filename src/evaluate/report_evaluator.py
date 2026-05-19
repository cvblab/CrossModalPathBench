import numpy as np

import nltk
from nltk.translate import meteor_score
from nltk import word_tokenize
from torchmetrics.text import SacreBLEUScore, ROUGEScore
from torchmetrics.text.bert import BERTScore


class ReportEvaluator:
    def __init__(self, device: str):

        self.bleu = SacreBLEUScore(n_gram=2, tokenize="13a", weights=(0.5, 0.5))

        self.rogue = ROUGEScore(
            rouge_keys=("rouge1", "rouge2", "rougeL", "rougeLsum"),
            use_stemmer=True,
            accumulate="avg",
            normalizer=None,
        )

        self._prepare_nltk()
        self.bert_score_metric = BERTScore(
            model_name_or_path="yikuan8/Clinical-Longformer",
            device=device,
            batch_size=2,
            max_length=4096,
            truncation=True,
        )

        return

    def _prepare_nltk(self):

        # NLTK needs this to compute meteor
        nltk.download("wordnet", quiet=True)
        nltk.download("punkt_tab", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        return

    def compute_bleu(self, generated_reports, true_reports):
        """
        Computes BLEU Score between the true and generated reports

        :param generated_reports: List of generated reports
        :param true_reports: List of real reports
        """
        bleu_score = self.bleu(generated_reports, true_reports)
        return bleu_score.item()

    def compute_rouge(self, generated_reports, true_reports):
        """
        Computes ROGUE Score between the true and generated reports

        :param generated_reports: List of generated reports
        :param true_reports: List of real reports
        """
        rouge_score = self.rogue(generated_reports, true_reports)
        return {key: value.item() for key, value in rouge_score.items()}

    # https://huggingface.co/spaces/evaluate-metric/meteor/blob/main/meteor.py
    def compute_meteor(
        self, generated_reports, true_reports, alpha=0.9, beta=3, gamma=0.5
    ):
        """
        Computes METEOR score between generated reports and true reports.
        :param generated_reports: List of generated reports
        :param true_reports: List of real reports
        """
        multiple_refs = isinstance(true_reports[0], list)

        if multiple_refs:
            scores = [
                meteor_score.meteor_score(
                    [word_tokenize(ref) for ref in refs],
                    word_tokenize(pred),
                    alpha=alpha,
                    beta=beta,
                    gamma=gamma,
                )
                for refs, pred in zip(true_reports, generated_reports)
            ]
        else:
            scores = [
                meteor_score.single_meteor_score(
                    word_tokenize(ref),
                    word_tokenize(pred),
                    alpha=alpha,
                    beta=beta,
                    gamma=gamma,
                )
                for ref, pred in zip(true_reports, generated_reports)
            ]
        return np.mean(scores)

    def compute_bert_score(self, generated_reports, true_reports):
        """
        Computes BERT score between generated and true reports. Uses yikuan8/Clinical-Longformer

        :param generated_reports: List of generated reports
        :param true_reports: List of real reports
        """
        final_results = self.bert_score_metric(generated_reports, true_reports)

        return {
            "precision": final_results["precision"].mean().item(),
            "recall": final_results["recall"].mean().item(),
            "f1": final_results["f1"].mean().item(),
        }
