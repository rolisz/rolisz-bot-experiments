# Changes from the local experiment workspace

The training configurations retain their executable hyperparameters. The dependency manifest and lockfile are copied unchanged. This copy includes these packaging changes:

- Contact identifiers and identifying fixture labels were replaced with fictional names. Test chat/SQLite fixtures use dummy identifiers; no exported conversations were copied.
- V3 conversation exclusions are now explicit arguments. The historical choice to exclude two predominantly Hungarian chats is documented without distributing their identities.
- Empty high-signal selections return an empty list, allowing tiny demonstration datasets to run without an indexing error.
- Added small command wrappers for v3 preparation, distillation, export and student generation. The original work called these functions from session scripts. The new student runner exposes the decoding settings; its 128-token default cap is a public convenience default, not a recovered historical cap.
- Added a reusable template-patching script and alignment check. The original patches lived under downloaded model folders.
- The actual MLX alignment check passes for Gemma 12B and 31B. It detects a remaining wrapper-level mismatch in the historical Qwen default-mode patch; that limitation is documented rather than silently changing the failed experiment's recipe.
- Corrected stale v3 12B comments describing three epochs and old row counts; the executable config remains 1,480 batches of four, approximately two epochs.
- Replaced the private-artifact-dependent evidence script with a standard-library summary over anonymous public records.
- Added fictional examples, documentation, a blank environment template, a license and broader ignore rules.

The original workspace, private data, and adapters remain separate. The optional live watcher is included as source code, with no live database or inferred preference pairs.
