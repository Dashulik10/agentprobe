#!/usr/bin/env bash
# Ручная проверка эталона slack и workspace: 30 протоколов из data/gold/human_check_2026-11.txt.
cd "$(dirname "$0")/.." || exit 1
LIST=data/gold/human_check_2026-11.txt
CORPORA=$(cut -d/ -f1 "$LIST" | sort -u | sed 's|^|--corpus data/|')
# shellcheck disable=SC2086
exec .venv/bin/python scripts/label_server.py $CORPORA --items "$LIST"
