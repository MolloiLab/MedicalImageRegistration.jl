# Releasing MedicalImageRegistration.jl

Releases are made by hand from `main`. Nothing in this repository chooses a version number by itself.

- `version` in `Project.toml` stays at the last registered version until a release.
- Every change that a user can notice adds a line under `## [Unreleased]` in `CHANGELOG.md`.

To release:

1. Check that CI passes on `main`, and run the tests on a GPU, because CI has none.
2. Choose the version. Below 1.0, a breaking change raises the middle number (0.1 to 0.2), and anything else the last one.
3. In one commit on `main`: set `version` in `Project.toml`, and rename `## [Unreleased]` in `CHANGELOG.md` to the version with its date.
4. Comment `@JuliaRegistrator register` on that commit on GitHub.
5. When the registry has merged it, TagBot adds the tag and the GitHub release.
