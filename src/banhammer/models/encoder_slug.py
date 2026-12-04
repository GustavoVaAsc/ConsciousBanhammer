"""The directory name of an encoder's outputs, from its model id.

Functional module: stateless validation and formatting of identifiers.

A model id comes from `params.yaml` or the command line and becomes a directory name, so it is
checked against the shape of a Hub repository id (`org/name` or `name`, each part starting with a
letter or digit, so no `..` and no hidden name) and the slash becomes `--`, the separator the Hub
cache itself uses. Two ids can still give one slug (`a/b` and `a--b`), so the slugs of all listed
encoders are checked together.
"""

import re
from collections import defaultdict
from collections.abc import Iterable

from banhammer.core.text import clip
from banhammer.models.constants import ENCODER_ID_PATTERN, ENCODER_SLUG_SEPARATOR
from banhammer.models.errors import EncoderSlugCollisionError, InvalidEncoderIdError

_ENCODER_ID = re.compile(ENCODER_ID_PATTERN)


def encoder_slug(model_id: str) -> str:
    """The directory name of `model_id`.

    Raises:
        InvalidEncoderIdError: `model_id` is not shaped like a Hub repository id.
    """
    if _ENCODER_ID.fullmatch(model_id) is None:
        message = f"{clip(model_id)} is not a model id that can name a directory"
        raise InvalidEncoderIdError(message)
    return model_id.replace("/", ENCODER_SLUG_SEPARATOR)


def encoder_slugs(model_ids: Iterable[str]) -> dict[str, str]:
    """The slug of every id, refusing ids that share one.

    Raises:
        InvalidEncoderIdError: An id is not shaped like a Hub repository id.
        EncoderSlugCollisionError: Two different ids give the same slug.
    """
    slugs = {model_id: encoder_slug(model_id) for model_id in model_ids}
    owners: defaultdict[str, list[str]] = defaultdict(list)
    for model_id, slug in slugs.items():
        owners[slug].append(model_id)
    shared = {slug: ids for slug, ids in owners.items() if len(ids) > 1}
    if shared:
        message = f"encoders share an output directory: {clip(str(shared))}"
        raise EncoderSlugCollisionError(message)
    return slugs
