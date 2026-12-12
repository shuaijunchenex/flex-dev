import torch


class MultilabelMetrics:
    @staticmethod
    def scores(true_positive, predicted, target):
        return torch.stack((
            true_positive / predicted.clamp_min(1),
            true_positive / target.clamp_min(1),
            2 * true_positive / (predicted + target).clamp_min(1),
        ))
