#!/usr/bin/env bash
# One-time AWS setup for the pipeline. Run it in AWS CloudShell:
#
#     bash setup.sh
#
# It creates only things that cost nothing while idle:
#   - an S3 bucket for data, code, models and run outputs
#   - a role that SageMaker's jobs and the pipeline run as
#   - a model package group (the registry that holds model versions)
#   - a role that GitHub Actions can assume for this one repository, with no
#     stored keys (GitHub proves which repository is asking, through OpenID Connect)
#   - a read-only user for the status page (it can list runs and model
#     versions, read run reports, and ask the endpoint for predictions)
#
# Nothing here starts a job. Safe to run again.
#
# Later, when the status page is ready for its access key:
#
#     bash setup.sh app-key
set -euo pipefail

REGION="${DEPLOY_REGION:-us-west-2}"
PROJECT="mlops-bank"
REPO="${GITHUB_REPO:-GagandeepRaju/mlops-pipeline-sagemaker}"
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION" AWS_PAGER=""

say() { printf '\n==> %s\n' "$*"; }

ACCOUNT="$(aws sts get-caller-identity --query Account --output text)"
BUCKET="$PROJECT-$ACCOUNT-$REGION"
SAGEMAKER_ROLE="$PROJECT-sagemaker"
GITHUB_ROLE="$PROJECT-github"
GROUP="$PROJECT-models"
APP_USER="$PROJECT-app"
OIDC_HOST="token.actions.githubusercontent.com"
OIDC_ARN="arn:aws:iam::$ACCOUNT:oidc-provider/$OIDC_HOST"
SAGEMAKER_ROLE_ARN="arn:aws:iam::$ACCOUNT:role/$SAGEMAKER_ROLE"

say "S3 bucket $BUCKET"
if ! aws s3api head-bucket --bucket "$BUCKET" 2>/dev/null; then
  if [[ "$REGION" == "us-east-1" ]]; then
    aws s3api create-bucket --bucket "$BUCKET" >/dev/null
  else
    aws s3api create-bucket --bucket "$BUCKET" \
      --create-bucket-configuration "LocationConstraint=$REGION" >/dev/null
  fi
fi

say "Role for SageMaker: $SAGEMAKER_ROLE"
if ! aws iam get-role --role-name "$SAGEMAKER_ROLE" >/dev/null 2>&1; then
  aws iam create-role --role-name "$SAGEMAKER_ROLE" \
    --description "Runs the mlops-bank pipeline and its jobs" \
    --assume-role-policy-document '{
      "Version": "2012-10-17",
      "Statement": [{"Effect": "Allow", "Principal": {"Service": "sagemaker.amazonaws.com"}, "Action": "sts:AssumeRole"}]
    }' >/dev/null
fi
# AWS's managed policy covers what pipeline steps need (start and watch jobs,
# write logs, pull the container). A production setup would narrow it down.
aws iam attach-role-policy --role-name "$SAGEMAKER_ROLE" \
  --policy-arn arn:aws:iam::aws:policy/AmazonSageMakerFullAccess
# The managed policy only reaches buckets with "sagemaker" in the name, so this one is added.
aws iam put-role-policy --role-name "$SAGEMAKER_ROLE" --policy-name project-bucket --policy-document "{
  \"Version\": \"2012-10-17\",
  \"Statement\": [
    {\"Effect\": \"Allow\", \"Action\": [\"s3:GetObject\", \"s3:PutObject\", \"s3:AbortMultipartUpload\"],
     \"Resource\": \"arn:aws:s3:::$BUCKET/*\"},
    {\"Effect\": \"Allow\", \"Action\": [\"s3:ListBucket\", \"s3:GetBucketLocation\"],
     \"Resource\": \"arn:aws:s3:::$BUCKET\"}
  ]
}"

say "Model registry group $GROUP"
if ! aws sagemaker describe-model-package-group --model-package-group-name "$GROUP" >/dev/null 2>&1; then
  aws sagemaker create-model-package-group --model-package-group-name "$GROUP" \
    --model-package-group-description "Versions of the bank marketing model" >/dev/null
fi

say "Letting GitHub Actions in $REPO sign in without stored keys"
if ! aws iam get-open-id-connect-provider --open-id-connect-provider-arn "$OIDC_ARN" >/dev/null 2>&1; then
  aws iam create-open-id-connect-provider --url "https://$OIDC_HOST" \
    --client-id-list sts.amazonaws.com \
    --thumbprint-list 6938fd4d98bab03faadb97b34396831e3780aea1 >/dev/null
fi
# Only workflows of this repository, on the main branch or in its "production"
# environment, can take this role. GitHub names the repository in one of two
# ways: by name only (repositories created before July 2026), or by name plus
# permanent numeric IDs (newer ones), so that a renamed or re-created
# repository can't inherit the access. Both forms are accepted here.
OWNER="${REPO%%/*}"
NAME="${REPO##*/}"
IDS="$(curl -fsS "https://api.github.com/repos/$REPO" 2>/dev/null \
  | python3 -c 'import json, sys; d = json.load(sys.stdin); print(d["owner"]["id"], d["id"])' 2>/dev/null || true)"
if [[ -n "$IDS" ]]; then
  read -r OWNER_ID REPO_ID <<<"$IDS"
else
  echo "Couldn't look up the repository's IDs on GitHub (is it private?). Matching any ID for this name."
  OWNER_ID="*"
  REPO_ID="*"
fi
WITH_IDS="$OWNER@$OWNER_ID/$NAME@$REPO_ID"
TRUST="{
  \"Version\": \"2012-10-17\",
  \"Statement\": [{
    \"Effect\": \"Allow\",
    \"Principal\": {\"Federated\": \"$OIDC_ARN\"},
    \"Action\": \"sts:AssumeRoleWithWebIdentity\",
    \"Condition\": {
      \"StringEquals\": {\"$OIDC_HOST:aud\": \"sts.amazonaws.com\"},
      \"StringLike\": {\"$OIDC_HOST:sub\": [
        \"repo:$REPO:ref:refs/heads/main\",
        \"repo:$REPO:environment:production\",
        \"repo:$WITH_IDS:ref:refs/heads/main\",
        \"repo:$WITH_IDS:environment:production\"
      ]}
    }
  }]
}"
if aws iam get-role --role-name "$GITHUB_ROLE" >/dev/null 2>&1; then
  aws iam update-assume-role-policy --role-name "$GITHUB_ROLE" --policy-document "$TRUST"
else
  aws iam create-role --role-name "$GITHUB_ROLE" \
    --description "GitHub Actions for $REPO: run the pipeline and deploy" \
    --assume-role-policy-document "$TRUST" >/dev/null
fi
SM="arn:aws:sagemaker:$REGION:$ACCOUNT"
aws iam put-role-policy --role-name "$GITHUB_ROLE" --policy-name run-and-deploy --policy-document "{
  \"Version\": \"2012-10-17\",
  \"Statement\": [
    {\"Sid\": \"ProjectBucket\", \"Effect\": \"Allow\",
     \"Action\": [\"s3:GetObject\", \"s3:PutObject\"], \"Resource\": \"arn:aws:s3:::$BUCKET/*\"},
    {\"Sid\": \"ListBucket\", \"Effect\": \"Allow\",
     \"Action\": \"s3:ListBucket\", \"Resource\": \"arn:aws:s3:::$BUCKET\"},
    {\"Sid\": \"Pipeline\", \"Effect\": \"Allow\",
     \"Action\": [\"sagemaker:CreatePipeline\", \"sagemaker:UpdatePipeline\", \"sagemaker:DescribePipeline\",
                \"sagemaker:StartPipelineExecution\", \"sagemaker:StopPipelineExecution\",
                \"sagemaker:DescribePipelineExecution\", \"sagemaker:ListPipelineExecutionSteps\",
                \"sagemaker:ListPipelineExecutions\"],
     \"Resource\": \"$SM:pipeline/$PROJECT-pipeline*\"},
    {\"Sid\": \"Registry\", \"Effect\": \"Allow\",
     \"Action\": [\"sagemaker:DescribeModelPackage\", \"sagemaker:UpdateModelPackage\",
                \"sagemaker:DescribeModelPackageGroup\"],
     \"Resource\": [\"$SM:model-package/$GROUP/*\", \"$SM:model-package-group/$GROUP\"]},
    {\"Sid\": \"Deploy\", \"Effect\": \"Allow\",
     \"Action\": [\"sagemaker:CreateModel\", \"sagemaker:DeleteModel\", \"sagemaker:DescribeModel\",
                \"sagemaker:CreateEndpointConfig\", \"sagemaker:DeleteEndpointConfig\",
                \"sagemaker:DescribeEndpointConfig\", \"sagemaker:CreateEndpoint\", \"sagemaker:UpdateEndpoint\",
                \"sagemaker:DeleteEndpoint\",
                \"sagemaker:DescribeEndpoint\", \"sagemaker:InvokeEndpoint\"],
     \"Resource\": [\"$SM:model/$PROJECT*\", \"$SM:endpoint-config/$PROJECT*\", \"$SM:endpoint/$PROJECT\"]},
    {\"Sid\": \"Lists\", \"Effect\": \"Allow\",
     \"Action\": [\"sagemaker:ListModelPackages\", \"sagemaker:ListModels\", \"sagemaker:ListEndpointConfigs\"],
     \"Resource\": \"*\"},
    {\"Sid\": \"HandRoleToSageMaker\", \"Effect\": \"Allow\",
     \"Action\": \"iam:PassRole\", \"Resource\": \"$SAGEMAKER_ROLE_ARN\",
     \"Condition\": {\"StringEquals\": {\"iam:PassedToService\": \"sagemaker.amazonaws.com\"}}}
  ]
}"

say "Read-only user for the status page: $APP_USER"
if ! aws iam get-user --user-name "$APP_USER" >/dev/null 2>&1; then
  aws iam create-user --user-name "$APP_USER" >/dev/null
fi
aws iam put-user-policy --user-name "$APP_USER" --policy-name read-status --policy-document "{
  \"Version\": \"2012-10-17\",
  \"Statement\": [
    {\"Effect\": \"Allow\",
     \"Action\": [\"sagemaker:ListPipelineExecutions\", \"sagemaker:DescribePipelineExecution\",
                \"sagemaker:ListPipelineExecutionSteps\"],
     \"Resource\": \"$SM:pipeline/$PROJECT-pipeline*\"},
    {\"Effect\": \"Allow\", \"Action\": \"sagemaker:DescribeModelPackage\",
     \"Resource\": \"$SM:model-package/$GROUP/*\"},
    {\"Effect\": \"Allow\", \"Action\": \"sagemaker:ListModelPackages\", \"Resource\": \"*\"},
    {\"Effect\": \"Allow\", \"Action\": [\"sagemaker:DescribeEndpoint\", \"sagemaker:InvokeEndpoint\"],
     \"Resource\": \"$SM:endpoint/$PROJECT\"},
    {\"Effect\": \"Allow\", \"Action\": \"s3:GetObject\", \"Resource\": \"arn:aws:s3:::$BUCKET/runs/*\"}
  ]
}"

if [[ "${1:-}" == "app-key" ]]; then
  key_count="$(aws iam list-access-keys --user-name "$APP_USER" --query 'length(AccessKeyMetadata)' --output text)"
  if [[ "$key_count" != "0" && "${NEW_KEY:-}" != "1" ]]; then
    echo "The status page already has an access key. To make a replacement: NEW_KEY=1 bash $0 app-key"
    exit 0
  fi
  read -r key_id key_secret < <(aws iam create-access-key --user-name "$APP_USER" \
    --query 'AccessKey.[AccessKeyId,SecretAccessKey]' --output text)
  cat <<KEY

The status page signs in to AWS with the key below. It can only read this
project's runs and model versions and ask its endpoint for predictions. It is
shown once: enter it on the web server now, and don't paste it anywhere else.

    Access key ID:      $key_id
    Secret access key:  $key_secret

KEY
  exit 0
fi

cat <<DONE

Done. Nothing is running and nothing bills until the pipeline is started.

GitHub needs to know which role to use. In the repository on github.com:
  Settings > Secrets and variables > Actions > Variables > New repository variable

    Name:   AWS_ROLE_ARN
    Value:  arn:aws:iam::$ACCOUNT:role/$GITHUB_ROLE

Then start the pipeline from the repository's Actions tab: Pipeline > Run workflow.
DONE
