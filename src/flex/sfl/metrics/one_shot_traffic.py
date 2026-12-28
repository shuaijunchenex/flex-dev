"""Training uploads are epoch-zero events. Evaluation and cache reuse stay separate."""
from flex.ml_utils.communication import ByteMeter


class OneShotTraffic:
    def __init__(self, clients, upload_type):
        self.meter = ByteMeter()
        clients = tuple(clients)
        self.sample_key = {"frozen_feature": "feature_up", "raw_image": "image_up"}[upload_type]
        self.by_split = {
            split: {client: dict(samples=0, encoded_bytes=0, payload_bytes=0, label_bytes=0,
                                 logical_upload_bytes=0, executed_upload_bytes=0, cached_samples=0)
                    for client in clients}
            for split in ("train", "val", "test")
        }

    def record(self, client, split, batch, labels, hit):
        row = self.by_split[split][client]
        size = int(batch.encoded_bytes.sum())
        label_size = labels.numel() * labels.element_size()
        row["samples"] += len(labels)
        row["encoded_bytes"] += size
        row["payload_bytes"] += int(batch.payload_bytes.sum())
        row["label_bytes"] += label_size
        row["logical_upload_bytes"] += size + label_size
        if hit:
            row["cached_samples"] += len(labels)
        else:
            row["executed_upload_bytes"] += size + label_size
        if split == "train":
            self.meter.record_round(client, 0, up={"sample": size, "label": label_size}, down={})

    def for_epoch(self, epoch):
        """Project the upload onto the first JSONL line without charging it again."""
        result = {}
        for client, row in self.by_split["train"].items():
            counts = dict(up=0, down=0, front_up=0, front_down=0, activation_up=0, cut_grad_down=0,
                          feature_up=0, image_up=0, label_up=0)
            if epoch == 1:
                counts[self.sample_key] = row["encoded_bytes"]
                counts["label_up"] = row["label_bytes"]
                counts["up"] = self.meter.total(client, direction="up")
            result[client] = counts
        return result
