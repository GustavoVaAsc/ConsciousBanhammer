"""Choice of the server files to download: a seeded draw within a byte and a server budget."""

from collections.abc import Mapping, Sequence
from operator import attrgetter
from typing import Self

from pydantic import BaseModel, ConfigDict

from banhammer.core.seeding import Seeder
from banhammer.messages.constants import LOCALE_SEPARATOR, SELECTION_STREAM, SERVER_FILE_SUFFIX
from banhammer.messages.errors import ServerSelectionError
from banhammer.messages.server_index import ServerRecord
from banhammer.messages.settings import SelectionSettings


class SelectedServer(BaseModel):
    """A server file chosen for download, with its locale and its size on the Hub."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    file_name: str
    locale: str
    size_bytes: int


class ServerSelector:
    """Chooses which server files to download, per language, from the index and the file sizes.

    A server is a candidate when its locale is configured and the Hub has a non-empty file named
    after its id that is at most `max_file_bytes`. The `empty_<id>.json` placeholder files are
    named differently, so they are never candidates. Per language the candidates are put in a
    random order, drawn from a stream of their own so that the candidates of one language never
    change the draw of another, and taken first-fit: a file is taken when it keeps the language
    within its byte budget and its server count, and skipped otherwise, so one large file does not
    end the draw.
    Every candidate has the same chance whatever its size; the only size bias is the cap.

    The result depends only on the settings, the seed, and the set of servers and sizes, not on
    their order, and `select` gives the same result every time it is called.
    """

    def __init__(self, settings: SelectionSettings, seeder: Seeder) -> None:
        """Take the budgets and the seeder whose per-language streams the draw consumes (H12)."""
        self._settings = settings
        self._seeder = seeder

    @classmethod
    def seeded(cls, settings: SelectionSettings, seed: int) -> Self:
        """A selector drawing from the `messages.selection.<language>` streams of `Seeder(seed)`."""
        return cls(settings, Seeder(seed))

    def select(
        self, servers: Sequence[ServerRecord], file_sizes: Mapping[str, int]
    ) -> tuple[SelectedServer, ...]:
        """Choose the server files to download, sorted by file name.

        Args:
            servers: The entries of the server index.
            file_sizes: Size in bytes of each file in the repository, by file name.

        Raises:
            ServerSelectionError: A configured language has no candidate, so the pool would lack
                it (the message names the language), or the index lists one server id twice with
                different locales (the message gives the count, never an id).
        """
        by_language = self._candidates(servers, file_sizes)
        chosen = [
            server
            for language in sorted(by_language)
            for server in self._draw(language, by_language[language])
        ]
        return tuple(sorted(chosen, key=attrgetter("file_name")))

    def _candidates(
        self, servers: Sequence[ServerRecord], file_sizes: Mapping[str, int]
    ) -> dict[str, list[SelectedServer]]:
        by_language: dict[str, list[SelectedServer]] = {
            _language(locale): [] for locale in self._settings.locales
        }
        for record in _unique_by_id(servers):
            file_name = f"{record.id}{SERVER_FILE_SUFFIX}"
            size = file_sizes.get(file_name, 0)
            if record.preferred_locale in self._settings.locales and (
                0 < size <= self._settings.max_file_bytes
            ):
                by_language[_language(record.preferred_locale)].append(
                    SelectedServer(
                        file_name=file_name, locale=record.preferred_locale, size_bytes=size
                    )
                )
        return by_language

    def _draw(self, language: str, candidates: list[SelectedServer]) -> list[SelectedServer]:
        if not candidates:
            message = f"no server file is a candidate for language {language!r}"
            raise ServerSelectionError(message)
        rng = self._seeder.numpy_generator(f"{SELECTION_STREAM}.{language}")
        taken: list[SelectedServer] = []
        used = 0
        for index in rng.permutation(len(candidates)):
            candidate = candidates[index]
            if len(taken) == self._settings.max_servers_per_language:
                break
            if used + candidate.size_bytes <= self._settings.bytes_per_language:
                taken.append(candidate)
                used += candidate.size_bytes
        return taken


def _language(locale: str) -> str:
    return locale.partition(LOCALE_SEPARATOR)[0]


def _unique_by_id(servers: Sequence[ServerRecord]) -> list[ServerRecord]:
    by_id: dict[str, ServerRecord] = {}
    conflicts = 0
    for server in servers:
        if by_id.setdefault(server.id, server) != server:
            conflicts += 1
    if conflicts:
        message = f"the server index lists {conflicts} server id(s) again with another locale"
        raise ServerSelectionError(message)
    return sorted(by_id.values(), key=attrgetter("id"))
