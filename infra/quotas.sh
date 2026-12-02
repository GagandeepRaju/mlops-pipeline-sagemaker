#!/usr/bin/env bash
# Shows which instance types this AWS account may use for SageMaker processing
# jobs, the only kind of job the pipeline runs. New accounts often start with a
# limit of zero for many of them.
#
#     bash quotas.sh            list the instance types with a limit above zero
#     bash quotas.sh request    ask AWS to raise ml.t3.large to 1 for processing jobs
#
# The pipeline uses ml.t3.large unless told otherwise. If that is not in the list
# but another type is, give that type on the Pipeline workflow's form instead.
#
# Asking for a higher limit is free; you pay only for jobs that run.
set -euo pipefail

REGION="${DEPLOY_REGION:-us-west-2}"
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION" AWS_PAGER=""
# SageMaker has thousands of quotas, and AWS limits how fast they can be read.
# So: read the whole list once, slowly and with patience, and keep it for an hour.
export AWS_RETRY_MODE=adaptive AWS_MAX_ATTEMPTS=15
CACHE="${TMPDIR:-/tmp}/sagemaker-quotas-$REGION.json"

if [[ ! -s "$CACHE" || -n "$(find "$CACHE" -mmin +60 2>/dev/null)" ]]; then
  echo "Reading this account's SageMaker limits (takes up to a minute)..."
  if ! aws service-quotas list-service-quotas --service-code sagemaker \
      --page-size 100 --output json >"$CACHE.part"; then
    rm -f "$CACHE.part"
    echo "AWS is still limiting requests. Wait a minute and run this again."
    exit 1
  fi
  mv "$CACHE.part" "$CACHE"
fi

if [[ "${1:-}" == "request" ]]; then
  name="ml.t3.large for processing job usage"
  code="$(python3 - "$CACHE" "$name" <<'PY'
import json, sys
quotas = json.load(open(sys.argv[1]))["Quotas"]
print(next((q["QuotaCode"] for q in quotas if q["QuotaName"] == sys.argv[2]), ""))
PY
)"
  if [[ -z "$code" ]]; then
    echo "Couldn't find the quota \"$name\". Request it in the console: Service Quotas > Amazon SageMaker."
    exit 1
  fi
  aws service-quotas request-service-quota-increase --service-code sagemaker \
    --quota-code "$code" --desired-value 1 \
    --query 'RequestedQuota.[QuotaName,Status]' --output text \
    || echo "The request for \"$name\" was not accepted (see the message above)."
  echo "AWS usually answers small requests within minutes to a day, by email."
  exit 0
fi

echo "Instance types this account can use now (limit, name):"
python3 - "$CACHE" <<'PY'
import json, sys
quotas = json.load(open(sys.argv[1]))["Quotas"]
usable = sorted(
    (q["QuotaName"], q["Value"]) for q in quotas
    if q["Value"] > 0 and "processing job usage" in q["QuotaName"]
)
for name, value in usable:
    print(f"  {value:g}\t{name}")
if not usable:
    print("  none: every processing instance type is at zero")
PY
