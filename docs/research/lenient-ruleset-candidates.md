# Research: one public, notably lenient community ruleset (Spanish preferred) for a rule-conditioned moderation corpus
Answer: Inconclusive on "notably lenient". I found no Spanish ruleset that is strictly limited to illegal content, doxxing, spam and harassment. The closest usable Spanish one is the Mastodon server mastodon.la (6 short rules, fetched 2026-11-28), which is lenient only relative to the other Spanish servers I checked. It still bans discrimination and "attacks" and requires age 18+. If the corpus needs a clearly permissive ruleset, the orchestrator should decide whether to accept mastodon.la or to relax the criteria (see Open questions).

## Findings
- **F1 [medium] mastodon.la (Spanish/Latin-American generalist Mastodon server) is the best Spanish candidate: the shortest and least prescriptive Spanish ruleset found.**
  Platform: Mastodon (fediverse). Language: Spanish with Rioplatense voseo ("querés", "Chequeá"). Fetched: 2026-11-28.
  Rules URL: https://mastodon.la/api/v1/instance/rules (public JSON, no login). Human page: https://mastodon.la/about (the WebFetch extract returned only the title, so I could not check the rendered page).
  Rule text as returned in the JSON `text` and `hint` fields (rules 1-6; the `hint` field is empty except for rule 6; `translations` is empty):
  1. "Mantén un tono respetuoso y evita ataques o discriminación. "
  2. "No compartas información privada ni contenidos ilegales y protege tu seguridad en la plataforma.  "
  3. "Cumple con las normas, sé mayor de 18 años, y acepta las decisiones de moderación ante violaciones al código de conducta."
  4. "Los bots denunciadores no son bienvenidos.\r\n"
  5. "Si querés abrir una cuenta para newsbots y linkbots, su contenido debe ser interesante. Si es aburrido, no lo hagas."
  6. "En mastodon.la hay moderación y está guida por las reglas existentes en https://mastodon.la/about"
     Hint for rule 6: "Chequeá https://mastodon.la/about para mas detalles"
  Caveats: (a) The WebFetch tool returns a small model's output, not raw bytes. The strings above were returned inside a JSON block and look unaltered, including the typo "guida". Re-fetch with curl before freezing the corpus. (b) Rules 1-3 are not purely "illegal/doxxing/spam/harassment". They add respectful tone, no discrimination, 18+ and acceptance of moderation. Rules 4-5 are about bots. (c) Rule 6 points to a longer code of conduct on /about that I could not read. (d) The site's terms of use for quoting are not verified. `https://mastodon.la/terms` returned only a title in the extract.
  Sources: [mastodon.la rules API](https://mastodon.la/api/v1/instance/rules)
  Support: direct (text); interpretation (relative leniency)

- **F2 [medium] masto.es is a Spanish alternate, but stricter (hate speech, sexual content, "no molestar" and misinformation clauses).**
  Fetched 2026-11-28 from https://masto.es/api/v1/instance/rules. Rule texts: "Prohibidos discursos de odio (racismo, nazismo, transfobia...)"; "Respeta la legalidad española y alemana"; "Prohibido el «SPAM» y limitaciones al «crossposting»"; "Oculta y avisa del contenido sensible"; "Cuentas no personales pidan permiso para usar la red"; "El idioma principal de la cuenta debe ser el español, pero puede usar otros también"; "No moleste ni ofenda a otros usuarios"; "Prohibido contenido sexual con visibilidad pública (salvo arte no pornográfico)"; "Evite compartir intencionadamente información falsa considerada nociva para la sociedad". Rule ids run 1-4 then 6-10, so id 5 is absent from the response. It is a moderate ruleset, not a lenient one.
  Sources: [masto.es rules API](https://masto.es/api/v1/instance/rules)
  Support: direct

- F3 [low] mastodon.uy (Spanish, Uruguay) has 6 one-line rules but is stricter (bans fascism, disinformation, discrimination) — https://mastodon.uy/api/v1/instance/rules — direct, but only paraphrase-grade extract.
- F4 [low] tkz.one (Spanish, anime/hobby server) has 13+ rules with topic restrictions and bans on Nazism and pseudoscience: not lenient and partly topic-specific — https://tkz.one/api/v1/instance/rules — extract was a summary, not verbatim.
- F5 [medium] English mastodon.social and mstdn.party use a long hate-speech, misinformation and CW rule set, so they are not lenient and are not alternates — https://mastodon.social/api/v1/instance/rules, https://mstdn.party/api/v1/instance/rules.
- F6 [low] Truly permissive text is likely at imageboards (4chan global rules; Spanish: Hispachan) but I could not fetch it. www.4chan.org and boards.4chan.org are blocked for WebFetch, hispachan.org did not resolve, and reddit.com is blocked, so Reddit rules.json was not reachable. Inference: these are the most promising places to look next, using curl or another tool.
- F7 [low] Forocoches (Spanish forum): rules are in a forum thread "INFO: Normas de uso de ForoCoches y responsabilidad de los usuarios" (last updated 2020-10-22 per search snippet). I did not find a fetchable URL, so it is unverified as lenient or as quotable.

## Contradictions
- None between sources. The brief's premise (a Spanish lenient ruleset exists on a public page) was not confirmed. The Spanish Mastodon servers checked all carry hate-speech or discrimination bans.

## Missing evidence
- The full mastodon.la code of conduct on /about and its terms (fetch extract returned titles only).
- Rule text for Hispachan, 4chan, Forocoches and Spanish subreddits (blocked or unreachable).
- Whether any site's terms permit quoting rules for research. Mastodon rules are served by an open public API, but I checked no license.
- mstdn.es returned HTTP 522 twice and mastodon.escepticos.es had an expired certificate. mastodon.cl and mas.to returned 403, so I read none of them.

## Sources
- Kept: mastodon.la rules API (https://mastodon.la/api/v1/instance/rules): primary, Spanish, public, shortest ruleset.
- Kept: masto.es rules API (https://masto.es/api/v1/instance/rules): primary, Spanish alternate.
- Kept: mastodon.uy and tkz.one rules APIs: low-confidence, stricter.
- Kept: mastodon.social and mstdn.party rules APIs: English, checked and found not lenient.
- Rejected: Meta, X and Discord policy pages and Platzi guides from the searches: platform policies or generic advice, not community rulesets.
- Rejected: the Forocoches "Manual básico" thread: a 2011 user-written guide, not the official rules.

## Not covered
- Whether the corpus schema accepts a server-level (instance) ruleset in place of a subreddit or Discord server ruleset. Check against the code.
- A lenient English ruleset, which I did not find within depth. English platform candidates to try with other tooling: 4chan global rules and a free-speech-oriented subreddit's rules.

## Open questions
- [decision] Accept mastodon.la (moderately lenient, Spanish, 6 rules) as the "lenient" Spanish ruleset, or relax the criterion and use an English permissive source (for example 4chan rules, once fetched with curl)?
- [unverified] Rule text of mastodon.la was read via a summarising fetch tool. Re-fetch the JSON with curl and diff it against F1 before freezing.
- [unverified] Terms of use or licensing of mastodon.la content for research quoting.
