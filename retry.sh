#!/bin/bash
# Повтор команды до N раз (GPU на llm32 периодически падает с CUDA-ошибками): bash retry.sh N cmd...
n=$1; shift
for ((i=1; i<=n; i++)); do "$@" && exit 0; echo "retry $i: $*" >&2; sleep 5; done
exit 1
