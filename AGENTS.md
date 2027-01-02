# Development environment

Develop Scalerina on GitHub. Run checks and build portable packages on GitHub-hosted Actions runners. Accessing Christoph’s computer for development requires his prior, explicit approval for that specific action, including reading files, using a local checkout, running commands or tests, and cleanup.

# Windows packaging

Build the portable Windows GUI with PyInstaller in onedir, windowed mode, following the existing build workflow. The application EXE owns the GUI window. A separate Python runtime may be used for processing or installing optional dependencies. Run the packaged EXE from a fresh extraction and verify that it opens and closes cleanly. Any change to the Windows packaging system or introduction of a separate GUI launcher requires Christoph's explicit approval before implementation. This applies to test builds and releases.

# Documentation and portable user guides

Use `README.md` for the English repository description and `README_DE.md` for the German repository description. Do not duplicate the English project description as a root `README_EN.md`. Keep both portable user guides separately under `docs/portable/`, and link to them from the corresponding repository description.

Ship `README_DE.md` and `README_EN.md` from `docs/portable/` at the top level of every Windows, Linux and macOS package, including previews. Verify both files in the extracted package.

Place the portable tools, licenses and bundled ONNX models beside the launcher in `tools/`, `licenses/` and `models/onnx/`. Verify and load the delivered ONNX files in place. Keep program code and internal runtimes under `_internal/`.

## Agreed decisions and application startup

Treat Christoph's explicit decisions as requirements for implementation, test builds and releases. Preserve their intent when choosing tools or languages. Before editing, check the relevant agreements. Before building, check the actual diff, entry point and build command against them. If a concrete technical obstacle requires a departure, explain the conflict and obtain Christoph's agreement before implementing it.

Follow the Windows packaging instructions above, including the distinction between the GUI executable and the processing runtime. Introducing an additional application starter, wrapper or bootstrap process requires Christoph's prior agreement in any language.

## GitHub Actions storage

Keep routine CI checks free of downloadable build artifacts. Start portable package builds only on explicit request (manual preview or intentional release-candidate push). Build only requested platforms and retain preview artifacts for three days. Verify all platforms before updating a release. Keep published tags unchanged, record the exact package source revision, and use checksum-verified on-demand downloads for optional runtimes and model weights. Discuss large bundled dependencies with Christoph before building them.

## Shared desktop conventions

1. Follow the target operating system's conventions for common tasks, keyboard shortcuts, focus, navigation and dialogs.
2. Before changing a control, inspect the equivalent feature in the other applications. Reuse the established implementation and interaction where they fit this project.
3. Review earlier fixes and regression tests for the same behavior. Adapt the relevant tests and add coverage for any newly fixed defect.
4. Keep equivalent controls consistent in wording, tooltips, spacing, colors and behavior. Check the rendered interface in each supported language at minimum and normal window sizes and at relevant display scaling settings. For selectors, verify that long names fit both in the menu and after selection.
5. Preserve agreed project-specific behavior. Before departing from a standard or shared behavior, explain the concrete benefit and tradeoffs to Christoph and obtain his agreement.

## Branch policy

- Keep `main` at the current published version. Use one shared `development/<version>` branch for the next version and, only when needed, at most one `maintenance/<version>` branch per older version still being maintained.
- Before starting work, identify the existing branch for the intended version and verify its source state. Reuse it even if it has an older name. If the correct branch is unclear, ask Christoph before creating another one.
- Commit individual fixes, documentation and help changes on the appropriate version branch. Run tests, package checks and releases from that same branch or its exact commit. Do not create separate branches for these tasks.
- Leave historical and completed test branches untouched. Present cleanup candidates and obtain Christoph's explicit approval before deleting any branch.

## Release notes

Compare each release with the previous public version, including maintenance updates. Describe what users can now do and which visible problems were fixed. For a first release, explain what the program does. Write the German section first and the English section second in the same file, docs/releases/<version>.md. Use this file for the public release description. Put implementation parameters and individual preset settings in the technical documentation unless Christoph explicitly asks to include them. Preserve essential installation instructions and verified download references.

Review each item in both languages before publishing or updating a release. Keep it only if it helps someone choose a package, decide whether to update, install or use the program, or understand a visible change. Describe the result in concrete terms. For example, say that interrupted model downloads can resume. Leave out descriptions of the downloader and its certificate checks.

Unless Christoph explicitly requests them, keep bundled script names, processing internals, CPU/GPU task allocation, logging, signing details, cosmetic changes and build or test reports in technical documentation. Keep practical requirements, limitations, necessary steps, required notices and warnings about changes to settings or possible data loss. Omit vague maintenance summaries and repeated explanations of the download table.

Keep download links and checksums together in the download section. Verify any package source link against the build records for the published files, including after package replacements. Correct outdated links and remove duplicate references. When editing the wording alone, leave release files, checksums and tags unchanged.

## Native package checks before release

Run the packaged application on every offered operating system and architecture. The first visible window must have its final geometry and controls. Use the existing release workflow to stage final archives, test them on native desktops and publish those same bytes only after every check succeeds. Apply this dependency to new release and package replacement workflows as well.

Read [GUI_STANDARD.md](GUI_STANDARD.md) and its pinned common standard before editing.

## Package contents

Apply section “Paketinhalt und Bereinigung” of the pinned shared standard to every test build, update and release. Run the package checks on staging and on the finished archive. Review each new dependency, model and path with its consumer. Keep development tools, comparisons and backups outside the delivery. Do not refresh the allowlist automatically, remove user data or infer permission to publish from passing tests.
