#!/usr/bin/env bash
# For the user: serve the engine to other programs until Ctrl+C: OpenAI's chat-completions API on
# http://127.0.0.1:8080/v1 and Anthropic's Messages API on http://127.0.0.1:8080/v1/messages. Holds
# the rig meanwhile, as chat.sh does.
#
#   bash serve.sh [qwen|qwen-lean|qwen-exact|qwen-fixed8|qwen-q8|qwen4-35b|qwen4-35b-exact] [flags of `engine serve`: --port 8080, --ctx 4096 ...]
#
# The words are chat.sh's (`bash chat.sh models`); no word is qwen.
KEYHOLE_COMMAND=serve exec bash "$(dirname "$0")/chat.sh" "$@"
