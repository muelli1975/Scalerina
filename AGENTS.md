# Windows packaging

Build the portable Windows GUI with PyInstaller in onedir, windowed mode, following the existing build workflow. The application EXE owns the GUI window. A separate Python runtime may be used for processing or installing optional dependencies. Run the packaged EXE from a fresh extraction and verify that it opens and closes cleanly. Any change to the Windows packaging system or introduction of a separate GUI launcher requires Christoph's explicit approval before implementation. This applies to test builds and releases.

# Portable user guides

Ship `README_DE.md` and `README_EN.md` from `docs/portable/` at the top level of every Windows, Linux and macOS package, including previews. Verify both files in the extracted package.

## Agreed decisions and application startup

Treat Christoph's explicit decisions as requirements for implementation, test builds and releases. Preserve their intent when choosing tools or languages. Before editing, check the relevant agreements. Before building, check the actual diff, entry point and build command against them. If a concrete technical obstacle requires a departure, explain the conflict and obtain Christoph's agreement before implementing it.

Follow the Windows packaging instructions above, including the distinction between the GUI executable and the processing runtime. Introducing an additional application starter, wrapper or bootstrap process requires Christoph's prior agreement in any language.

## GitHub Actions storage

Keep routine CI checks free of downloadable build artifacts. Start a portable preview workflow only when a downloadable test build is requested. Build the requested operating systems and use a three-day retention period for preview artifacts. Keep releases on their established workflow.

For previews, prefer the existing app-managed, checksum-verified downloads for optional runtimes and model weights that have a stable source. If a large dependency needs to be bundled for a specific test, discuss the expected archive size and reason with Christoph before building it.
