# Research: default letter-containing command prefixes of popular Discord bots, and how a text filter should match them
Answer: Letter-containing prefixes are a real family (`m!`, `p!`, `t!`, `k!`, `e!`, and the word prefixes `pls` and `owo`). Use a hybrid: a general rule `^[A-Za-z]{1,3}!` followed immediately by a letter or digit (no space), plus a short explicit list of whole-word prefixes (`pls`, `owo`, with space). Do not extend the general rule to all nine symbols. Evidence is mostly third-party bot directories, so the prefixes are medium to low confidence.

## Findings
- **F1 [medium] Jockie Music: default prefix `m!`.** Every command on the Discord Bot List page starts with `m!` (`m!play`, `m!skip`, `m!queue`, `m!help`). The agent's search summary said the Top.gg listing states that the clones share prefixes and configuration, but that page returned 403 to me, so this is unverified. The summary also said the FAQ lists numbered clones, "Jockie Music (1/2/3)", and premium clones. The mention-as-prefix form (`@Jockie Music play`) is likewise from that summary. I found no separate `ma!` or similar prefix for clones. Servers can change the prefix.
  Sources: [Discord Bot List: Jockie Music commands](https://discordbotlist.com/bots/jockie-music/commands), [Jockie FAQ](https://www.jockiemusic.com/faq) (the fetch returned no answer text)
  Support: direct (m!), interpretation (clones)
- **F2 [medium] Letter + `!` prefixes found:** Jockie `m!`, Pokétwo `p!` (help text: `p!prefix <new prefix>`, default `p!`; also usable as `@Pokétwo`), Tatsu `t!` (a listing also notes `t@`), Lyon `k!` (Spanish-leaning bot), EpicBot v5 `e!` (inferred from `e!help` and `e!setprefix`). Every one of these is a single letter followed by `!`.
  Sources: [Pokétwo on alternative.me](https://alternative.me/discord/bots/poketwo), [Tatsu on alternative.me](https://alternative.me/discord/bots/tatsu/commands), [Lyon](https://discordbotlist.com/bots/lyon/upvote), [EpicBot v5](https://discordbotlist.com/bots/epicbot-v5/upvote)
  Support: direct (directories), interpretation for EpicBot
- **F3 [medium] Whole-word prefixes:** Dank Memer `pls` ("Default Prefix: `pls`", e.g. `pls meme`) and OwO `owo` (`owo hunt`, `owo battle`; one listing says just saying "owo" works). Both are followed by a space and are case-insensitive in practice (low confidence, from memory; not verified in a source). Dank Memer later moved to slash commands (see F6). OwO's short alias `w` is not confirmed by any source I opened.
  Sources: [Dank Memer on alternative.me](https://alternative.me/discord/bots/dank-memer), [OwO on alternative.me](https://alternative.me/discord/bots/owo/commands), [OwO guide](https://blog.communityone.io/owo-discord-bot-deepdive/)
  Support: direct
- **F4 [medium] Symbol-only defaults seen:** Dyno `?`; Carl-bot `!` and `?` (up to 15 prefixes per server, so the symbols are configurable); FredBoat `;;`; Rythm `!`; Nagatoro `!`; Auric `+`. `;;` is outside the current symbol set.
  Sources: [search-result summaries from itgeared and others](https://www.itgeared.com/how-to-change-bot-prefix-on-discord), [FredBoat on alternative.me](https://alternative.me/discord/bots/fredboat), [Rythm on alternative.me](https://alternative.me/discord/bots/rythm), [Nagatoro](https://discordbotlist.com/bots/nagatoro/upvote), [Auric](https://discordbotlist.com/bots/auric/faq)
  Support: direct, but from secondary sources (the Dyno and Carl-bot claims came from search summaries only)
- **F5 [low] Not verified by any source I opened; from background knowledge only:** Mudae `$`, Nadeko `.`, Loritta `+`, MEE6 `!`, Groovy `-`, UnbelievaBoat `!`, Hydra (prefix unknown to me; later slash-only). Candidate letter families I recall but did not verify: Karuta `k`, Sofi `s`, Ayana `a!`. Keep these as candidates for the explicit list and check them before relying on them.
  Support: inference
- **F6 [medium] Slash-command shift:** The Message Content intent became privileged for verified bots. The current Discord docs say that without it a bot still gets `MESSAGE_CREATE` but with an empty `content` field, so `!help`-style prefix commands stop working. Discord recommends slash commands. Sources disagree on the enforcement date: the original date was around April 2022, postponed per Japanese developer notes (May 1 to Aug 31, 2022), and a developer gist says Sept 1, 2022. The deadline I could not confirm at Discord's own page (the support article returned 403), so treat "enforcement around 31 Aug / 1 Sep 2022" as medium-low. Exceptions: messages that mention the bot and DMs still carry content, so some bots kept `@bot cmd`. Many large bots kept prefixes through a hybrid mode, and unverified bots in under 100 servers could still enable the intent. Newer rule (docs, June 2026): review is now based on unique users (above 10,000), with annual re-application. After 2022 the logs should contain fewer new prefix invocations, but plenty of 2017–2021 logs and self-hosted or small bots still use prefixes.
  Sources: [Discord: privileged intent review](https://docs.discord.com/developers/gateway/getting-started-with-privileged-intent-review), [Discord support: Privileged Intent Types](https://support-dev.discord.com/hc/articles/4404772028055), [Discord-community gist on the date](https://gist.github.com/advaith1/e69bcc1cdd6d0087322734451f15aa2f), [Scrapbox (JP) note on the postponement](https://scrapbox.io/discordjs-japan/Message_Content_Intent)
  Support: direct (mechanism), interpretation (dates)
- **F7 [low] Prefix shapes and length:** In what I found, letters+symbol is always 1 letter plus `!` (`m!`, `p!`, `t!`, `k!`, `e!`). Two-letter forms like `ml!` and `ma!` did not turn up in my searches, although they exist in the wild (inference). Whole-word prefixes are `pls` (3 letters) and `owo` (3 letters), both followed by a space. The maximum letter length I observed is 3, both whole-word. I observed no case-insensitive variants in sources. In practice `pls` and `owo` match case-insensitively (from memory, not verified).
  Support: interpretation

## Recommendation (inference, low-medium confidence)
1. Add a general rule for letters + `!`: `^[a-z]{1,3}!(?=[a-z0-9])`, case-insensitive. Immediate letter after `!` is the key discriminator, because chat uses "ok!" or "ya! vamos" with end or space after `!`. This catches `m!p`, `p!catch`, `t!daily`, `k!help`, `ml!play`. Residual false positives: "hi!bro", "xd!!" (excluded by the lookahead), URLs or typos. All are rare and the LLM judge handles them.
2. Allow `?`, `.`, `$`, `>`, `=`, `+`, `-` only with a single letter in front (`s?x`, `a.b`) if you want coverage. I found no source for letter + non-`!` symbols as defaults, so I would leave them out. They would collide with ordinary text ("a.m", "e-mail", "i+d", "c>a", "p.s", "u$s").
3. Whole-word prefixes need an explicit list: `pls`, `owo` followed by whitespace and a letter. `pls` collides with chat ("pls help", "pls dont") and Spanish chat too, so tag these as lower-prior candidates and rely on the judge. A command-word list (`pls meme|beg|work|...`) would cut false positives, if you collect it.
4. Explicit symbols like `;;` (FredBoat) belong in the explicit list.
5. Combine: general `x!` rule for coverage of unknown families, explicit list for word prefixes and odd symbols. Missing a family costs more than extra candidates, and a general `x!` rule is cheap.

## Contradictions
- Dank Memer: one directory gives `pls`, another listing shows `/` (slash commands, which is not a conflict about the classic prefix, just a later state). I could not open the Dank Memer wiki (HTTP 402).
- Message content intent date: sources vary (Apr 30, May 1, Aug 31, Sep 1, 2022). Postponement is the likely reason; I found no primary statement.

## Missing evidence
- Official docs for Mudae, Nadeko, Loritta, MEE6, Groovy, Hydra, Carl-bot and Dyno prefixes: not opened, so those are search-summary or memory claims.
- Jockie's FAQ and Top.gg pages did not render usable text; the clone-prefix claim is therefore unconfirmed.
- Spanish-language community bots: I found only Lyon (`k!`), Nagatoro (`!`), Auric (`+`) and EpicBot (`e!`), and no list of popular Spanish bots by usage.
- Any usage frequency data (which prefixes dominate real logs).
- Official source for the exact enforcement date of the 2022 message-content change.

## Sources
- Kept: [Discord Bot List: Jockie Music commands](https://discordbotlist.com/bots/jockie-music/commands): lists commands with `m!`.
- Kept: [alternative.me Dank Memer](https://alternative.me/discord/bots/dank-memer): states default `pls` (directory, not official).
- Kept: [alternative.me Pokétwo/Tatsu/OwO/FredBoat/Rythm pages](https://alternative.me/discord/bots/poketwo): directory data, secondary.
- Kept: [Discord docs: privileged intent review](https://docs.discord.com/developers/gateway/getting-started-with-privileged-intent-review): official mechanism, but it describes the June 2026 rules.
- Kept: [Lyon](https://discordbotlist.com/bots/lyon/upvote), [Nagatoro](https://discordbotlist.com/bots/nagatoro/upvote), [Auric](https://discordbotlist.com/bots/auric/faq), [EpicBot v5](https://discordbotlist.com/bots/epicbot-v5/upvote): Spanish-leaning or small bots (directory listings).
- Rejected: top.gg (403), Dank Memer fandom wiki (402), Discord support article 4404772028055 (403), Jockie FAQ (no answer text extracted).
- Rejected: SEO listicles (ionos, itgeared and similar) as sole support, kept only as labelled corroboration.

## Not covered
- Check against the code: how the current rule handles case, the space between prefix and word, and the `x!` lookahead. Verify against a sample of the real logs how often `^[a-z]{1,3}!` followed by a letter occurs outside bot messages.
- Bot response messages (the bots' own replies) were not examined, only user invocations.
- Self-hosted or custom bots with arbitrary prefixes are beyond a prefix survey.

## Open questions
- [unverified] Jockie Music clone prefixes (reportedly the same `m!`, only the mention differs).
- [unverified] Mudae `$`, Nadeko `.`, Loritta `+`, MEE6 `!`, Groovy `-`, Hydra, Karuta `k`, Sofi `s`: not confirmed from any source I opened.
- [unverified] Exact date Discord enforced the message content intent for existing verified bots (late Aug / Sep 2022 is likely).
- [decision] Whether to include `pls`/`owo` as bare word prefixes (high chat collision) or require a known command word after them.
