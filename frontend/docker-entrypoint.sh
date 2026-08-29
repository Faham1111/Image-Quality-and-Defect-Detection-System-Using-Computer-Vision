#!/bin/sh
set -e

API_URL="${API_URL:-http://localhost:8000}"

cat > /usr/share/nginx/html/config.js <<EOF
// generated at container startup from the API_URL environment variable
window.API_URL = "${API_URL}";
EOF

exec nginx -g "daemon off;"
