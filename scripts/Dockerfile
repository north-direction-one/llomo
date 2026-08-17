# The `models` init container: downloads the GGUF weights into the shared
# volume, then exits.
#
# A build rather than a stock curl image plus a bind mount of the script,
# because Docker Desktop only bind-mounts paths inside its file-sharing
# allowlist — a checkout under ~/Desktop or ~/Documents silently fails to
# start.
FROM curlimages/curl:8.11.1

COPY download-models.sh /usr/local/bin/download-models.sh

# Writes the shared volume, and the world-readable mode it leaves behind is
# what lets the non-root llomo user read the weights.
USER root

ENTRYPOINT ["sh", "/usr/local/bin/download-models.sh"]
