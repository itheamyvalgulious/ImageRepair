#!/bin/bash
# ImageRepair Colab CLI wrapper.
# Network policy (2026-12-13 user rules):
#  - strips injected RPC proxy/CA vars (they break Google OAuth TLS)
#  - KB-class control-plane traffic (OAuth token refresh, sessions/status API) uses the
#    TUN default route directly: oauth2.googleapis.com POSTs are TLS-EOF'd through the
#    download node, and small traffic is explicitly allowed bare.
#  - bulk data-plane transfers (rsync/ssh file transfer) MUST go through 127.0.0.1:7892
#    — handled separately in the rsync/ssh wrappers, not here.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE
export GOOGLE_APPLICATION_CREDENTIALS="$HOME/projects/ImageRepair/.colab_auth/colab_adc_credentials.json"
exec /home/ithea/.local/bin/colab --auth=adc --config "$HOME/projects/ImageRepair/.colab_auth/sessions.json" "$@"
