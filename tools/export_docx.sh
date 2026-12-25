#!/usr/bin/env bash
# Выгрузка статьи в .docx для сдачи (pandoc).
# Собирает единый .tex из корня репозитория, подставляя \input{...},
# затем конвертирует его pandoc'ом.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SRC="$ROOT"

PANDOC="$(command -v pandoc || true)"
[ -z "$PANDOC" ] && [ -x "$HOME/.local/bin/pandoc" ] && PANDOC="$HOME/.local/bin/pandoc"
if [ -z "$PANDOC" ]; then
    echo "Нет pandoc. Установить: brew install pandoc" >&2
    echo "Или скачать готовую сборку: https://github.com/jgm/pandoc/releases" >&2
    exit 1
fi

TMP="$(mktemp -d)"
flatten() {
    python3 - "$SRC" "$TMP/flat.tex" <<'PY'
import re, sys, pathlib
src = pathlib.Path(sys.argv[1]); out = pathlib.Path(sys.argv[2])
def expand(text: str) -> str:
    def repl(m):
        p = src / (m.group(1).strip() + ".tex")
        return expand(p.read_text(encoding="utf-8")) if p.exists() else m.group(0)
    return re.sub(r"\\input\{([^}]+)\}", repl, text)
out.write_text(expand((src / "article.tex").read_text(encoding="utf-8")), encoding="utf-8")
PY
}
flatten

OUT="$ROOT/Статья_Залялиева_ИИ.docx"
"$PANDOC" "$TMP/flat.tex" \
    --from latex --to docx \
    --resource-path="$SRC" \
    --metadata lang=ru-RU \
    -o "$OUT"

rm -f "$TMP/flat.tex"
rmdir "$TMP" 2>/dev/null || true
echo "готово: $OUT"
