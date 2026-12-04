import os

import numpy as np

from banhammer.messages import Signal, TextBatch

QUOTED_TEXT = "the secret text of a message"


class PidSignal:
    """Scores every text with the id of the process that scored it."""

    name = Signal.SCAM

    def score(self, batch: TextBatch) -> np.ndarray:
        return np.full(len(batch.raw), os.getpid(), dtype=np.float32)


class FailingSignal:
    """Raises an error that quotes the text it was given, when it meets the secret."""

    name = Signal.PII

    def score(self, batch: TextBatch) -> np.ndarray:
        for text in batch.raw:
            if text == QUOTED_TEXT:
                raise ValueError(text)
        return np.zeros(len(batch.raw), dtype=np.float32)
