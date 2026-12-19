# SPDX-License-Identifier: Apache-2.0
# 2026 - Modified by mars Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
"""Self-checks that ship with the model package.

They exercise Step5 internals that the shared test tree must not depend on:

    python -m pytest vllm_mars/models/step5/tests --noconftest -q
"""
