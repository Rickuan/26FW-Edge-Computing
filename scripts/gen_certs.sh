#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="certs"
DAYS=365
FORCE=0

usage() {
  cat <<'EOF'
Usage: scripts/gen_certs.sh [--out-dir <dir>] [--days <days>] [--force]

Generate a local self-signed TLS key and certificate with SAN
(DNS:localhost, IP:127.0.0.1) for Edge Server HTTPS testing.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      [[ $# -ge 2 ]] || { echo "Error: --out-dir requires a value" >&2; exit 2; }
      OUT_DIR="$2"
      shift 2
      ;;
    --days)
      [[ $# -ge 2 ]] || { echo "Error: --days requires a value" >&2; exit 2; }
      DAYS="$2"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown argument '$1'" >&2
      usage >&2
      exit 2
      ;;
  esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
GITIGNORE_PATH="$REPO_ROOT/.gitignore"

if [[ -f "$GITIGNORE_PATH" ]]; then
  if ! grep -Eq '^[[:space:]]*certs/\*\.key[[:space:]]*$' "$GITIGNORE_PATH"; then
    echo "Error: 'certs/*.key' is missing from $GITIGNORE_PATH. Refusing to generate private key." >&2
    exit 1
  fi
fi

OPENSSL_BIN=""
if command -v openssl >/dev/null 2>&1; then
  OPENSSL_BIN="$(command -v openssl)"
elif [[ -x "/c/Program Files/Git/usr/bin/openssl.exe" ]]; then
  OPENSSL_BIN="/c/Program Files/Git/usr/bin/openssl.exe"
elif [[ -x "/usr/bin/openssl" ]]; then
  OPENSSL_BIN="/usr/bin/openssl"
else
  echo "Error: 'openssl' not found on PATH. Install OpenSSL or run inside Git Bash." >&2
  exit 1
fi

mkdir -p "$OUT_DIR"
KEY_FILE="$OUT_DIR/edge.key"
CERT_FILE="$OUT_DIR/edge.crt"

if [[ -f "$KEY_FILE" && -f "$CERT_FILE" && "$FORCE" -ne 1 ]]; then
  echo "Certificates already exist at '$OUT_DIR/' (use --force to overwrite)."
  exit 0
fi

# Prevent Git Bash / MSYS2 from rewriting '/CN=localhost' as a Windows path.
MSYS_NO_PATHCONV=1 "$OPENSSL_BIN" req \
  -x509 \
  -newkey rsa:2048 \
  -nodes \
  -sha256 \
  -days "$DAYS" \
  -keyout "$KEY_FILE" \
  -out "$CERT_FILE" \
  -subj "/CN=localhost" \
  -addext "subjectAltName=DNS:localhost,IP:127.0.0.1"

chmod 600 "$KEY_FILE" || true

echo "Generated TLS key and certificate:"
echo "  Key : $KEY_FILE"
echo "  Cert: $CERT_FILE"
"$OPENSSL_BIN" x509 -in "$CERT_FILE" -noout -subject -dates -ext subjectAltName
