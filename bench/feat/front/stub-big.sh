#!/usr/bin/env bash
# STUB big engine of the cascade check: the stub engine with token ids offset by 1000.
exec env STUB_BASE=1000 "$(dirname "$0")/../../../.work/feat/front/cargo/release/stub_engine"
