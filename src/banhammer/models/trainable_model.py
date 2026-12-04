"""The two models a fold can train: the rule-conditioned cross-encoder and the flat baseline."""

from banhammer.models.baseline import FlatBaseline
from banhammer.models.classifier import RuleConditionedClassifier

type TrainableModel = RuleConditionedClassifier | FlatBaseline
