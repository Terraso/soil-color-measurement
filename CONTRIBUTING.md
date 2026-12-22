<!--
Copyright © 2026 Terraso

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU Affero General Public License as published
by the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
GNU Affero General Public License for more details.

You should have received a copy of the GNU Affero General Public License
along with this program. If not, see https://www.gnu.org/licenses/.
-->

# Working together in this repo

Two people can work here at the same time without breaking each other's work.
The shape is simple: **`main` always works; every feature gets its own branch
and a pull request.**

## The loop

```bash
git checkout main && git pull          # always start from current main
git checkout -b feat/short-name        # one branch, one feature
# ... work, commit often ...
make selfcheck                        # the repo's own "does it work" bar
git push -u origin HEAD
gh pr create                          # ready for review, or --draft early
# review, then squash-merge and delete the branch
gh pr merge --squash --delete-branch
```

Branch names: `feat/`, `fix/`, `refactor/`, `docs/`, `chore/` + a short
description. Commits: Conventional Commits (`feat: ...`, `fix: ...`,
`docs: ...`), one intent per PR.

## Before anything merges

Run the self-checks — they are the definition of "main still works":

```bash
make selfcheck
```

It runs the stage registry against `run_eval.py` ("all N stages match") and
regenerates the pipeline diagram. If it is green, the change is safe to merge.

## Things that actually break the other person

- **`data/annotations.json` is single-writer.** It is hand-made, precious, and
  JSON merges can silently drop ROIs. Announce before editing it ("I have
  annotations.json"), and let one change land at a time. Everything else in
  `data/` merges normally.
- **Never force-push** (`git push --force`) to `main`, and never rewrite
  commits that are already pushed — the other person's branch is built on them.
- **Do not merge a red self-check.** A broken `main` is how you break someone
  else's morning.
- If your branch falls behind, merge `main` into it (`git merge main`) rather
  than rebasing once it is shared.

## What is not in git (by design)

Photos (`make sync` fetches them) and every generated artifact (`outputs/`,
rebuilt with `make report` / `make pipeline-viz`). Clashes there are impossible
because they are not shared — rebuild instead of committing.
