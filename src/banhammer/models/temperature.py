"""Temperature scaling of the joint verdict distribution, fitted on the validation rows (D9)."""

import logging
import math

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import Tensor

from banhammer.models.constants import BOUND_TOLERANCE
from banhammer.models.errors import CalibrationError
from banhammer.models.joint_decoder import JointDecoder
from banhammer.models.records import ModelsRecord
from banhammer.models.settings import CalibrationSettings
from banhammer.models.weighting import weighted_mean

logger = logging.getLogger(__name__)


class Calibration(ModelsRecord):
    """The fitted temperature and the negative log-likelihood of the rows before and after it.

    The likelihood is that of the verdict distribution the predictions frame writes (see
    `TemperatureScaler`), with the sample weights.

    `at_bound` is true when the fit ended on a limit of the allowed range, which means the
    likelihood wanted a temperature outside it and the temperature is the limit, not an optimum.
    """

    temperature: float = Field(gt=0)
    n_examples: int = Field(ge=1)
    nll_before: float
    nll_after: float
    at_bound: bool


class TemperatureScaler:
    """Fits one scalar T that divides the whole joint distribution, by the NLL of what is written.

    The distribution is the one the predictions frame writes, `P'(v) = softmax(logits / T + o(T))`
    with `o(T)` the `JointDecoder.verdict_offsets` of the severity log-probabilities divided by T
    and renormalised (`apply_severity`): the log-probability of the best valid severity of each
    verdict. T is chosen for what is reported and not for the verdict head alone, and it scales
    the severity head too, so a confident severity head cannot hold the written distribution at
    a sharpness no T can change (deviation from D9, amended 2026-12-04 twice,
    `docs/reviews/architecture/doc.md`). Without severity log-probabilities the fit is that of the
    verdict logits alone, which is also how a model with one score per verdict is fitted.

    The fit is L-BFGS on `log T`, clamped to `[min_temperature, max_temperature]`, on logits taken
    out of `torch.inference_mode()`: it needs autograd, which inference tensors cannot feed, so
    the inputs are cloned and calling it inside inference mode is an error. Rows may be weighted,
    as in the loss (importance weights). The decode divides the logits by T before the softmax.
    """

    def __init__(self, settings: CalibrationSettings, decoder: JointDecoder | None = None) -> None:
        """Take the optimizer budget and the allowed range of the temperature, and the decoder."""
        self._settings = settings
        self._decoder = JointDecoder() if decoder is None else decoder

    def fit(
        self,
        logits: Tensor,
        targets: Tensor,
        weights: Tensor | None = None,
        severity_log_probabilities: Tensor | None = None,
    ) -> Calibration:
        """The temperature that best explains `targets` (verdict ordinals) from the scores.

        Raises:
            CalibrationError: Called inside inference mode, there are no rows, or the severity
                log-probabilities do not have the rows of the logits.
        """
        if torch.is_inference_mode_enabled():
            message = "temperature scaling needs autograd and cannot run under inference mode"
            raise CalibrationError(message)
        if logits.shape[0] == 0:
            message = "temperature scaling has no rows to fit"
            raise CalibrationError(message)
        if (
            severity_log_probabilities is not None
            and severity_log_probabilities.shape[0] != logits.shape[0]
        ):
            message = (
                f"severity {tuple(severity_log_probabilities.shape)} and logits "
                f"{tuple(logits.shape)} differ in rows"
            )
            raise CalibrationError(message)
        rows = logits.detach().clone().double()
        severity = (
            None
            if severity_log_probabilities is None
            else severity_log_probabilities.detach().clone().double()
        )
        row_weights = (
            torch.ones(rows.shape[0], dtype=torch.double)
            if weights is None
            else weights.detach().clone().double()
        )
        log_temperature = torch.zeros((), dtype=torch.double, requires_grad=True)
        bounds = (
            math.log(self._settings.min_temperature),
            math.log(self._settings.max_temperature),
        )

        def nll() -> Tensor:
            temperature = log_temperature.clamp(*bounds).exp()
            scaled = rows / temperature
            if severity is not None:
                scaled = scaled + self._decoder.verdict_offsets(
                    self.apply_severity(severity, temperature)
                )
            return weighted_mean(F.cross_entropy(scaled, targets, reduction="none"), row_weights)

        before = float(nll().detach())
        optimizer = torch.optim.LBFGS(
            [log_temperature],
            max_iter=self._settings.max_iterations,
            line_search_fn="strong_wolfe",
        )

        def closure() -> Tensor:
            optimizer.zero_grad()
            loss = nll()
            torch.autograd.backward(loss)
            return loss

        with torch.enable_grad():
            # https://docs.pytorch.org/docs/stable/generated/torch.optim.LBFGS.html: step is untyped
            optimizer.step(closure)  # type: ignore[no-untyped-call]
        at_bound = self._ended_on_a_bound(float(log_temperature.detach()), bounds)
        calibration = Calibration(
            temperature=float(log_temperature.detach().clamp(*bounds).exp()),
            n_examples=rows.shape[0],
            nll_before=before,
            nll_after=float(nll().detach()),
            at_bound=at_bound,
        )
        if at_bound:
            logger.warning(
                "the temperature fit ended on a bound: T=%.3f, range %.3f to %.3f, %d rows",
                calibration.temperature,
                self._settings.min_temperature,
                self._settings.max_temperature,
                calibration.n_examples,
            )
        return calibration

    @staticmethod
    def _ended_on_a_bound(log_temperature: float, bounds: tuple[float, float]) -> bool:
        lower, upper = bounds
        return (
            log_temperature <= lower + BOUND_TOLERANCE or log_temperature >= upper - BOUND_TOLERANCE
        )

    @staticmethod
    def apply(logits: Tensor, temperature: float) -> Tensor:
        """The logits divided by `temperature`."""
        return logits / temperature

    @staticmethod
    def apply_severity(severity_log_probabilities: Tensor, temperature: float | Tensor) -> Tensor:
        """The severity log-probabilities divided by `temperature` and renormalised."""
        return F.log_softmax(severity_log_probabilities / temperature, dim=-1)
