from __future__ import annotations

import numpy as np


class TargetWeighting:
    """
    " Importance weights that turn the training pool (or an evaluation split) into the target.

    Targets:

    - ``source``: the training pool itself (deployment mixture of the clients);
    - ``balanced_pooled``: classes uniform over the classes the pool has, and within a class the
      groups as in the pool (``P_T(k|y) = P_S(k|y)``), i.e. a class-balanced test set drawn from the
      union of clients. Mass only goes where the pool has data, so every term stays identifiable.

    The source joint ``P_S(k, y)`` is the empirical one of the training split.
    """

    TARGETS = ("source", "balanced_pooled")

    @staticmethod
    def joints(labels, groups, split, num_classes: int, num_groups: int, target: str = "source"):
        """
        " ``(source joint, target joint)`` as ``[groups, classes]`` arrays
        """
        if target not in TargetWeighting.TARGETS:
            raise ValueError(f"Unknown target: {target}")
        labels, groups, split = np.asarray(labels), np.asarray(groups), np.asarray(split)
        train = split == "train"
        source = np.zeros((num_groups, num_classes))
        np.add.at(source, (groups[train], labels[train]), 1.0)
        source /= source.sum()
        if target == "source":
            return source, source.copy()
        class_mass = source.sum(0)
        present = class_mass > 0
        conditional = np.where(present, source / np.where(present, class_mass, 1.0), 0.0)
        return source, conditional / present.sum()

    @staticmethod
    def compute(labels, groups, split, num_classes: int, num_groups: int, target: str = "source") -> dict:
        """
        " Per-sample weights: ``pooled`` and ``within_group`` for training samples (zero elsewhere),
        " ``eval`` for validation and test samples (each split reweighted to the target separately)
        """
        labels, groups, split = np.asarray(labels), np.asarray(groups), np.asarray(split)
        source, target_joint = TargetWeighting.joints(labels, groups, split, num_classes, num_groups, target)
        ratio = np.divide(target_joint, source, out=np.zeros_like(source), where=source > 0)
        group_source, group_target = source.sum(1), target_joint.sum(1)
        within = ratio * np.divide(group_source, group_target, out=np.zeros_like(group_source),
                                   where=group_target > 0)[:, None]
        train = split == "train"
        pooled_w = np.where(train, ratio[groups, labels], 0.0)
        within_w = np.where(train, within[groups, labels], 0.0)
        eval_w = np.zeros(len(labels))
        for name in ("val", "test"):
            mask = split == name
            if not mask.any():
                continue
            empirical = np.zeros_like(source)
            np.add.at(empirical, (groups[mask], labels[mask]), 1.0)
            empirical /= empirical.sum()
            factor = np.divide(target_joint, empirical, out=np.zeros_like(source), where=empirical > 0)
            eval_w[mask] = factor[groups[mask], labels[mask]]
        return dict(pooled=pooled_w, within_group=within_w, eval=eval_w)
