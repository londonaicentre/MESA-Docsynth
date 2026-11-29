# Contributing to MESA-Docsynth

Everyone is welcome to contribute suggestions to MESA-Docsynth (bug reports, feature ideas and documentation fixes), and maintainers also contribute code through the workflow under [Development](#development).

## Ways to contribute

Open an issue on [londonaicentre/MESA-Docsynth](https://github.com/londonaicentre/MESA-Docsynth/issues) to report a bug, suggest a feature or point out a documentation problem.
A suggestion describes the change in words or pseudocode, as the licence grants no right to modify the software.

## What happens to code you share

Code shared in an issue or pull request is never merged or copied, due to licensing restrictions.
A maintainer writes any change independently, crediting the suggestion.
An NHS organisation that wants to contribute code directly can agree terms for it by emailing <gstt.ai-centre@nhs.net>.

## Ideas are given freely

Suggestions, and any code shared with them, are not treated as confidential, and sharing one creates no obligation to implement it, credit it beyond what is described here, or pay for it.

## Data

Issues, pull requests and examples contain no personal or sensitive data (e.g. patient records or real clinical text, even de-identified), credentials or model weights.
Examples are synthetic instead.

## Generative AI

Contributions are led solely by their human authors, who may use generative tools but direct the work, understand every line and are accountable for it, so that each change is owned by a person who can explain and maintain it.
Commits never name an agent as a co-author (e.g. in a `Co-Authored-By` trailer) and are never made by an agent acting alone.
Leading the work means the practice [VibeCert](https://vibecert.github.io) scores: questioning generated output, applying the project's guidelines to it, amending what is wrong, requesting it in units small enough to review and running the project's checks over it.

## Reporting a bug

A bug report gives the version in use, what was done, what was expected and what happened instead.

## Suggesting a feature

A feature suggestion explains why it is needed and how it might work.

## Security

A security vulnerability is reported by email to <gstt.ai-centre@nhs.net>, never in an issue.

## Credit

A suggestion that is implemented is credited by GitHub handle in the pull request that implements it, in the release notes and in an Acknowledgements section of the README.
To be left out, say so on the issue.

## Conduct

Be respectful and constructive, as maintainers may hide or close anything that is not.

## Development

### Setup

```sh
uv sync
```

### Tests and checks

`make test` runs type checking (`ty`) and the tests (`pytest`, with at least 80% coverage), and `make prettier` fixes formatting and lint issues (`ruff`).
Every change passes both, with no lint issue left.
A test sits in `tests/`, in a file named `test_<module name>.py`.

### Workflow

Each change starts from an issue and is made on a branch named after its change (e.g. `feat/add-foo` for `feat: add foo`).
Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0-beta.4/) (`<type>(<optional scope>): <description>`), in lower case with a subject of at most 50 characters.
A pull request targets `main`, has a title in the same form, references its issue (e.g. `Closes #12`) and is squash merged with GitHub's default message.

### Versioning and releases

Versions follow [semantic versioning](https://semver.org/): a fix is bumped with `uv version --bump patch`, a feature with `uv version --bump minor` and a breaking change with `uv version --bump major` (or `minor` while the version is `0.y.z`).
A pull request that changes `src/` or `pyproject.toml` bumps the version, which a check enforces.
Merging it tags the release `v<X.Y.Z>`, publishes `londonaicentre-docsynth` to PyPI and publishes a GitHub Release with generated notes, to which a maintainer adds a line crediting any suggestion it implements.

### Review

A maintainer reviews each pull request, and each suggestion gets a response on its issue.
