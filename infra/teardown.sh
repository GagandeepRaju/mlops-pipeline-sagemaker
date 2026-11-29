#!/usr/bin/env bash
# Removes everything setup.sh and the pipeline created. Run it in AWS CloudShell:
#
#     bash teardown.sh
set -uo pipefail

REGION="${DEPLOY_REGION:-us-west-2}"
PROJECT="mlops-bank"
export AWS_REGION="$REGION" AWS_DEFAULT_REGION="$REGION" AWS_PAGER=""

ACCOUNT="$(aws sts get-caller-identity --query Account --output text)" || exit 1
BUCKET="$PROJECT-$ACCOUNT-$REGION"
GROUP="$PROJECT-models"

printf 'This deletes the %s endpoint, pipeline, model versions, the S3 bucket %s\n' "$PROJECT" "$BUCKET"
printf 'the IAM roles %s-sagemaker and %s-github and the IAM user %s-app. It cannot be undone.\n' "$PROJECT" "$PROJECT" "$PROJECT"
read -r -p 'Type "delete" to go ahead: ' answer
[[ "$answer" == "delete" ]] || { echo "Nothing was deleted."; exit 0; }

quiet() { "$@" >/dev/null 2>&1 || true; }

quiet aws sagemaker delete-endpoint --endpoint-name "$PROJECT"
for config in $(aws sagemaker list-endpoint-configs --name-contains "$PROJECT-v" \
    --query 'EndpointConfigs[].EndpointConfigName' --output text 2>/dev/null); do
  quiet aws sagemaker delete-endpoint-config --endpoint-config-name "$config"
done
for model in $(aws sagemaker list-models --name-contains "$PROJECT-v" \
    --query 'Models[].ModelName' --output text 2>/dev/null); do
  quiet aws sagemaker delete-model --model-name "$model"
done
quiet aws sagemaker delete-pipeline --pipeline-name "$PROJECT-pipeline"
for package in $(aws sagemaker list-model-packages --model-package-group-name "$GROUP" \
    --query 'ModelPackageSummaryList[].ModelPackageArn' --output text 2>/dev/null); do
  quiet aws sagemaker delete-model-package --model-package-name "$package"
done
quiet aws sagemaker delete-model-package-group --model-package-group-name "$GROUP"

for key in $(aws iam list-access-keys --user-name "$PROJECT-app" \
    --query 'AccessKeyMetadata[].AccessKeyId' --output text 2>/dev/null); do
  quiet aws iam delete-access-key --user-name "$PROJECT-app" --access-key-id "$key"
done
quiet aws iam delete-user-policy --user-name "$PROJECT-app" --policy-name read-status
quiet aws iam delete-user --user-name "$PROJECT-app"

quiet aws iam delete-role-policy --role-name "$PROJECT-github" --policy-name run-and-deploy
quiet aws iam delete-role --role-name "$PROJECT-github"
quiet aws iam delete-role-policy --role-name "$PROJECT-sagemaker" --policy-name project-bucket
quiet aws iam detach-role-policy --role-name "$PROJECT-sagemaker" \
  --policy-arn arn:aws:iam::aws:policy/AmazonSageMakerFullAccess
quiet aws iam delete-role --role-name "$PROJECT-sagemaker"

quiet aws s3 rb "s3://$BUCKET" --force

echo "Removed. The GitHub sign-in provider (token.actions.githubusercontent.com) was left in place,"
echo "because other repositories in this account may use it."
