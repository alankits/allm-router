# 0005 — Licence

Status: proposed

## Context

The project is open source, built by one student, and should be easy for agent users,
companies and researchers to adopt and contribute to. All runtime dependencies chosen so
far are permissive (MIT, BSD-3-Clause, Apache-2.0), so any licence below is compatible
with them. Not legal advice.

## Options

| Option | How it works | Pros | Cons | Cost | Licence | Maturity / maintenance |
|---|---|---|---|---|---|---|
| Apache-2.0 | Permissive, with an express patent grant | Patent grant protects users and contributors; widely accepted by companies | Longer text; must state changes; incompatible with GPLv2-only code (unverified) | Free | — | Standard |
| MIT | Very short permissive licence | Simplest; maximum adoption | No express patent grant | Free | — | Standard |
| MPL-2.0 | File-level copyleft | Changes to our files must be shared; patent grant | Less familiar; friction for some users | Free | — | Standard |
| GPL-3.0 / AGPL-3.0 | Strong copyleft (AGPL: network use is distribution) | Forces hosted forks of a proxy to share source | Many companies avoid it; reduces adoption and contributions | Free | — | Standard |
| No licence (don't add it) | All rights reserved by default | Nothing to decide | Not open source; nobody may legally use or contribute | Free | — | — |

## Criteria and weights

Fits free + solo (30%), simplicity / learning value (20%), correctness / robustness (20%),
ecosystem & maintenance (15%), lock-in / reversibility (15%). For a licence, "correctness"
means legal clarity for contributors, and "reversibility" means relicensing gets harder
with every outside contribution.

## Evidence (checked 2026-10-23)

https://choosealicense.com/licenses/ — Apache-2.0, MPL-2.0, GPL-3.0 and AGPL-3.0 list
"patent use" (express patent grant); MIT does not. Only AGPL-3.0 lists "network use is
distribution". GPL/AGPL require the same licence; MPL-2.0 at file level. Licence texts of
our dependencies: PyPI metadata (MIT / BSD-3-Clause / Apache-2.0).

## Recommendation

**Apache-2.0.** It is as permissive as MIT, so adoption is not hurt, but adds the express
patent grant, which matters for a tool other people will embed. It beats MIT on contributor
and user protection, MPL/GPL/AGPL on adoption (a local proxy has little to gain from
copyleft), and "no licence" because the project must be open source.

## Trade-offs we accept

Longer licence text; a NOTICE/state-changes duty for redistributors; cannot be combined
into GPLv2-only projects.

## Reversal trigger

Only before the first outside contribution is merged: a concrete need (e.g. a
partner or institution requiring another licence). After that, relicensing needs every
contributor's consent, so treat this as effectively final.
