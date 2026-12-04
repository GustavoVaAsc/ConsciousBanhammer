"""Temperature scaling of the verdict logits, fitted on the validation predictions (D9)."""

import logging
import math

import torch
import torch.nn.functional as F
from pydantic import Field
from torch import Tensor

from banhammer.models.constants import BOUND_TOLERANCE
from banhammer.models.errors import CalibrationError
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
    """Fits one scalar T that divides the verdict logits, by the NLL of the written distribution.

    The distribution is the one the predictions frame writes, `P'(v) = softmax(logits / T + o)`
    with `o` the `joint_offsets` (`JointDecoder.verdict_offsets`: the log-probability of the best
    valid severity of each verdict), so T is chosen for what is reported and not for the verdict
    head alone (deviation from D9, 2026-12-04, `docs/reviews/architecture/doc.md`). Without
    offsets the fit is that of the verdict head alone. Only the verdict logits are divided: the
    severity head keeps no temperature.

    The fit is L-BFGS on `log T`, clamped to `[min_temperature, max_temperature]`, on logits taken
    out of `torch.inference_mode()`: it needs autograd, which inference tensors cannot feed, so
    the inputs are cloned and calling it inside inference mode is an error. Rows may be weighted,
    as in the loss (importance weights). The decode divides the logits by T before the softmax.
    """

    def __init__(self, settings: CalibrationSettings) -> None:
        """Take the optimizer budget and the allowed range of the temperature."""
        self._settings = settings

    def fit(
        self,
        logits: Tensor,
        targets: Tensor,
        weights: Tensor | None = None,
        joint_offsets: Tensor | None = None,
    ) -> Calibration:
        """The temperature that best explains `targets` (verdict ordinals) from `logits`.

        Raises:
            CalibrationError: Called inside inference mode, there are no rows, or the offsets do
                not have the shape of the logits.
        """
        if torch.is_inference_mode_enabled():
            message = "temperature scaling needs autograd and cannot run under inference mode"
            raise CalibrationError(message)
        if logits.shape[0] == 0:
            message = "temperature scaling has no rows to fit"
            raise CalibrationError(message)
        if joint_offsets is not None and joint_offsets.shape != logits.shape:
            message = (
                f"offsets {tuple(joint_offsets.shape)} and logits {tuple(logits.shape)} differ"
            )
            raise CalibrationError(message)
        rows = logits.detach().clone().double()
        offsets = (
            torch.zeros_like(rows)
            if joint_offsets is None
            else joint_offsets.detach().clone().double()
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
            scaled = rows / log_temperature.clamp(*bounds).exp() + offsets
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
