#!/usr/bin/env bash
# Shows which instance types this AWS account may use for SageMaker jobs.
# New accounts often start with a limit of zero for many of them.
#
#     bash quotas.sh            list the instance types with a limit above zero
#     bash quotas.sh request    ask AWS to raise ml.m5.large to 1 for both kinds of job
#
# Asking for a higher limit is free; you pay only for jobs that run.
set -euo pipefail

REGION="${DEPLOY_REGION:-us-west-2}"
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION" AWS_PAGER=""

if [[ "${1:-}" == "request" ]]; then
  for kind in "processing job usage" "training job usage"; do
    name="ml.m5.large for $kind"
    code="$(aws service-quotas list-service-quotas --service-code sagemaker \
      --query "Quotas[?QuotaName=='$name'].QuotaCode | [0]" --output text)"
    aws service-quotas request-service-quota-increase --service-code sagemaker \
      --quota-code "$code" --desired-value 1 \
      --query 'RequestedQuota.[QuotaName,Status]' --output text
  done
  echo "Requested. AWS usually answers small requests within minutes to a day, by email."
  exit 0
fi

echo "Instance types this account can use now (limit, name):"
# shellcheck disable=SC2016  # the backticks belong to the query language, not the shell
aws service-quotas list-service-quotas --service-code sagemaker \
  --query 'Quotas[?Value > `0` && (contains(QuotaName, `"processing job usage"`) || contains(QuotaName, `"training job usage"`))].[Value,QuotaName]' \
  --output text | sort -k2 || true
