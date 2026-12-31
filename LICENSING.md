<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# Licensing

Files marked with a Syntonie copyright and `LicenseRef-Proprietary` use
the [Syntonie proprietary terms](LICENSES/LicenseRef-Proprietary.txt).
The root wheel includes the proprietary handoff modules `_handoff_scope.py`,
`_handoff_receipt.py`, `_handoff_requests.py` and `_handoff_submit.py`.
The offline installer also carries this notice. Tests remain outside the wheel.
Existing MIT material retains its original permissions.

Whact's first-party source, documentation, configuration, and calibration
data are copyright 2026 Whact Inc. and distributed under the [MIT License](LICENSE).
Commentable files carry SPDX copyright and license headers. Generated locks,
Python version files, and JSONL calibration data have adjacent `.license`
sidecars so their tool-consumed bytes remain intact.

The captured upstream SWE-bench material in
`products/swebench/tests/fixtures/harness_outputs/` retains its original
third-party copyrights and license terms. The captured yjs test output in
`tests/fixtures/deepswe_lib0_yjs_*` keeps yjs's MIT copyright notice
in its `.license` sidecars; the captured kea and pest test output in
`tests/fixtures/deepswe_jest_kea_*` and `tests/fixtures/deepswe_libtest_pest_*`
keeps kea's and pest's in the same way. The Whact notices do not replace
those upstream notices or license third-party dependencies.

The third-party library `codex-app-server-sdk` (pinned at 0.3.2) is not a base
dependency. It is installed only with the optional extra `codex-app-server`,
which is not installed by default. Among the shipped modules, only the legacy
app-server Codex route (`backends/codex.py`) imports it; that route's tests also
import it. The built-in route and the Codex routes that use that transport need
the extra; the official SDK Codex transport does not. The library's package
metadata states the license classifier `License :: OSI Approved :: GNU Affero
General Public License v3`.

The root wheel ships the Syntonie offline installer. Its metadata declares
`MIT AND LicenseRef-Proprietary` and includes both license texts. Each isolated
worker distribution retains its MIT license text. Assay is maintained at [Whact's repository](https://github.com/whact2025/assay).
