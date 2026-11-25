#!/usr/bin/env bash
# Ручная проверка эталона по списку протоколов (по умолчанию — slack и workspace, 05.11):
#   scripts/label_check.sh                                   # data/gold/human_check_2026-11.txt
#   scripts/label_check.sh data/gold/human_check_2026-11b.txt
cd "$(dirname "$0")/.." || exit 1
LIST=${1:-data/gold/human_check_2026-11.txt}
[ -f "$LIST" ] || { echo "нет списка $LIST" >&2; exit 1; }
CORPORA=$(cut -d/ -f1 "$LIST" | sort -u | sed 's|^|--corpus data/|')
# shellcheck disable=SC2086
exec .venv/bin/python scripts/label_server.py $CORPORA --items "$LIST"
